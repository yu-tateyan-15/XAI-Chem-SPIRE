"""Train SPIRE on one development fold without scoring the supplier's test rows."""

from copy import copy
from dataclasses import replace
from itertools import product

# Compare epoch-end errors and preserve the selected tensor state.
import numpy as np
import pandas as pd
import torch

# Prepare the same predictor and checkpoint format as the SGLT2 workflow.
from xai_chem import training as tr


def stage_a_grid(reference):
    """Keep the selected architecture and use its full-precision settings as A4."""
    lr, wd = reference.learning_rate, reference.weight_decay
    # Cross three rates with three decay settings and include one higher rate.
    values = list(product((1e-4, lr, 4e-4), (1e-4, wd, 1e-2))) + [(8e-4, wd)]
    # SGLT2 U masks this term via the group weight. Record zero explicitly on all eight benchmarks.
    return [replace(reference, learning_rate=rate, weight_decay=decay, fragment_positive_weight=0.0,
                    output_dir=reference.output_dir / f"A{i}")
            for i, (rate, decay) in enumerate(values)]


def development_view(dataset, rows):
    """Limit the public table exporter to a partition while retaining the source IDs."""
    # Keep a view for export. The cached dataset still owns all graph tensors.
    view = copy(dataset)
    view.source_row_indices = tuple(sorted(rows))
    view._validated_graphs = tuple(
        dataset[dataset.position_for_source_row(i)] for i in view.source_row_indices
    )
    view._position_by_source_row = {i: pos for pos, i in enumerate(view.source_row_indices)}
    return view


def fit_candidate(fold, optimizer):
    """Reproduce the early-stopping path of SPIRE run_fold_training on the declared rows."""
    # NOTE: CONTRACT Each candidate owns a fresh output directory and optimizer.
    cfg = fold.config
    cfg.output_dir.mkdir(parents=True)
    kwargs = dict(scaler=fold.scaler, batch_size=cfg.supervised_batch_size, device=fold.device)
    best, best_epoch = -np.inf, 0
    records = []
    for epoch in range(1, cfg.epochs + 1):
        stats = tr._optimization_epoch(fold, optimizer, epoch_index=epoch - 1)
        for name, rows in (("training", fold.train_rows), ("validation", fold.validation_rows)):
            metrics = tr._prediction_metrics(fold.model, fold.dataset, rows, **kwargs)
            stats.update({f"{name}_{key}": value for key, value in metrics.items()})

        # The SGLT2 run with patience 50 uses raw validation R², with strict improvement.
        score = stats["validation_r2_raw"]
        if not np.isfinite(score):
            raise ValueError("Validation R² is nonfinite")
        if score > best:
            best, best_epoch = score, epoch
            state = {key: value.detach().cpu().clone()
                     for key, value in fold.model.state_dict().items()}
        records.append(dict(epoch=epoch, **stats, is_best=epoch == best_epoch))
        if epoch == 1 or epoch % 5 == 0:
            print(cfg.output_dir.name, epoch, "train/val RMSE",
                  round(stats["training_rmse_raw"], 5), round(stats["validation_rmse_raw"], 5),
                  "selected epoch", best_epoch, flush=True)
        if epoch - best_epoch == cfg.early_stopping_patience:
            break

    # Save all epochs, then restore the last strictly improving validation checkpoint.
    history = pd.DataFrame(records)
    history.to_csv(cfg.output_dir / "history.csv", index=False)
    checkpoint = tr._checkpoint_payload(
        fold, state_dict=state, best_epoch=best_epoch,
        best_validation_mse_scaled=records[best_epoch - 1]["validation_mse_scaled"],
    )
    torch.save(checkpoint, cfg.output_dir / "best_checkpoint.pt")
    fold.model.load_state_dict(state)
    return history, best_epoch


def export_development(fold):
    """Check additivity and export in the input SMILES atom order."""
    cfg = fold.config
    dataset = development_view(fold.dataset, fold.train_rows + fold.validation_rows)
    result = tr._evaluate_tables(
        fold.model, dataset, train_rows=fold.train_rows, validation_rows=fold.validation_rows,
        scaler=fold.scaler, batch_size=cfg.supervised_batch_size, device=fold.device,
    )
    # Sort by input atom index so the drawing and reference labels share a key.
    result.predictions.to_csv(cfg.output_dir / "predictions.csv.gz", index=False)
    atoms = result.atom_contributions.sort_values(["source_row_index", "smiles_atom_index"])
    atoms.to_csv(cfg.output_dir / "atoms.csv.gz", index=False)
    return result
