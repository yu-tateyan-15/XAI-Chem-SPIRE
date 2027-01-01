"""Train on a development split and retain atom contributions in input SMILES order."""

from copy import copy
from dataclasses import replace
from time import perf_counter

# Compare epoch-end errors and preserve the selected tensor state.
import numpy as np
import pandas as pd
import torch

# Reuse the graph, fold, and loss definitions of the SGLT2 workflow.
from xai_chem import training as tr
from xai_chem.config import TrainingConfig
from xai_chem.fragment_loss import (
    FragmentOccurrence, brics_fragments_for_smiles, compute_fragment_frequency_loss,
)
from xai_chem.mmp_loss import compute_mmp_pair_loss, pair_records_from_table


# Keep existing file and study keys while using one set of labels in reports.
MODEL_LABELS = {"U": "U", "M": "R-m", "MC": "R-mc", "R": "R"}


def fold_config(data, directory, device, number, labels, pairs, counts, unregularized, reference):
    """Keep only within-training pairs. Validation pairs are for scoring R-mc after fitting."""
    train = labels.index[labels.between(0, 4) & labels.ne(number)]
    validation = labels.index[labels.eq(number)]
    train_pairs = pairs.loc[pairs.i_id.isin(train) & pairs.j_id.isin(train)]
    val_pairs = pairs.loc[pairs.i_id.isin(validation) & pairs.j_id.isin(validation)]
    expected = counts.loc[counts.fold.eq(number)].set_index("partition")
    if (len(train_pairs), len(val_pairs)) != (expected.loc["train", "pairs"],
                                              expected.loc["validation", "pairs"]):
        raise ValueError("Pair counts differ from the data notebook")
    directory.mkdir(parents=True, exist_ok=True)
    train_pairs.to_csv(directory / "train_pairs.csv.gz", index=False)
    val_pairs.to_csv(directory / "validation_pairs.csv.gz", index=False)
    ambiguity = train_pairs.core_pair_automorphism_candidate_count

    # Prepare the common network and training-only fragment population before assigning weights.
    options = {k: v for k, v in unregularized.items() if k not in ("folds", "loss_gradient_scaling")}
    for key in ("mmp_weight", "fragment_frequency_weight", "mmp_core_weight",
                "mmp_difference_weight", "fragment_consistency_weight"):
        options[key] = reference[key]
    options["fragment_positive_weight"] = 0.0
    return TrainingConfig(
        data=data, mmp_csv=directory / "train_pairs.csv.gz", output_dir=directory / "initial",
        device=device, validation_fold=number, expected_train_rows=len(train),
        expected_retained_mmp_pairs=len(train_pairs), expected_mmp_source_pairs=len(train_pairs),
        expected_mmp_symmetry_ambiguous_pairs=int((ambiguity > 1).sum()),
        expected_mmp_max_automorphism_candidates=int(ambiguity.max()), heads=4,
        mmp_pair_batch_size=128, use_edge_features=True, **options,
    )


def validation_population(fold):
    """Use training frequencies and margin, but extract validation fragments in SMILES order."""
    spec = fold.fragment_spec
    smiles = fold.dataset.frame.loc[list(fold.validation_rows), "Smiles"]
    occurrences = tuple(
        FragmentOccurrence(i, key, tuple(sorted(indices)))
        for i, s in smiles.items()
        for key, indices in brics_fragments_for_smiles(s, min_heavy_atoms=spec.min_heavy_atoms)
        if key in spec.frequencies and spec.frequencies[key] > spec.min_frequency
    )
    path = fold.config.mmp_csv.parent / "validation_pairs.csv.gz"
    pairs = pd.read_csv(path, float_precision="round_trip")
    for end in ("i", "j"):
        if not np.array_equal(pairs["smiles_" + end], smiles.loc[pairs[end + "_id"]]):
            raise ValueError("The validation pairs and atom table must use the same SMILES")
    return pair_records_from_table(pairs), replace(spec, occurrences=occurrences)


def validation_losses(fold, records, spec):
    """Average gradient-scaled core, difference and consistency without the sampled weights."""
    cfg = fold.config
    atoms = evaluate_rows(fold, fold.validation_rows).atom_contributions
    atoms = atoms.sort_values(["source_row_index", "smiles_atom_index"])
    scores = {i: torch.from_numpy(rows.atom_contribution_scaled.to_numpy(dtype=np.float32))
              for i, rows in atoms.groupby("source_row_index")}
    pair = compute_mmp_pair_loss(
        scores, records, target_alpha=fold.scaler.alpha, core_weight=cfg.mmp_core_weight,
        difference_weight=cfg.mmp_difference_weight, huber_beta=cfg.mmp_huber_beta,
    )
    fragment = compute_fragment_frequency_loss(
        scores, spec, positive_weight=0.0, consistency_weight=cfg.fragment_consistency_weight,
    )
    raw = dict(mmp_core=float(pair.core), mmp_difference=float(pair.difference),
               fragment_consistency=float(fragment.consistency))
    scaled = [value * getattr(cfg.loss_gradient_scaling, name + "_scale") for name, value in raw.items()]
    return dict(**raw, auxiliary=sum(scaled) / len(scaled))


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


def fit_candidate(fold, optimizer, label):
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
            print(label, cfg.output_dir.name, epoch, "train/val RMSE",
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


def evaluate_rows(fold, rows):
    """Score a single partition. The training exporter labels a lone partition full_training."""
    return tr._evaluate_tables(
        fold.model, development_view(fold.dataset, rows), train_rows=rows, validation_rows=(),
        scaler=fold.scaler, batch_size=fold.config.supervised_batch_size, device=fold.device,
    )


def export_selected(fold, test_rows):
    """Evaluate the selected checkpoint. Only this step accesses supplier test outcomes."""
    cfg = fold.config
    saved = torch.load(cfg.output_dir / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    if tuple(saved["train_rows"]) != fold.train_rows or tuple(saved["validation_rows"]) != fold.validation_rows:
        raise ValueError("The checkpoint and input fold have different partitions")
    fold.model.load_state_dict(saved["model_state_dict"])
    start = perf_counter()
    development = development_view(fold.dataset, fold.train_rows + fold.validation_rows)
    result = tr._evaluate_tables(
        fold.model, development, train_rows=fold.train_rows, validation_rows=fold.validation_rows,
        scaler=fold.scaler, batch_size=cfg.supervised_batch_size, device=fold.device,
    )
    predictions, atoms = result.predictions, result.atom_contributions
    if test_rows:
        external = evaluate_rows(fold, test_rows)
        predictions = pd.concat([predictions, external.predictions.assign(split="test")])
        atoms = pd.concat([atoms, external.atom_contributions.assign(split="test")])
    predictions.to_csv(cfg.output_dir / "predictions.csv.gz", index=False)
    atoms.sort_values(["source_row_index", "smiles_atom_index"]).to_csv(
        cfg.output_dir / "atoms.csv.gz", index=False,
    )
    return dict(epoch=saved["best_epoch"], export_seconds=perf_counter() - start,
                **result.metrics["validation"])
