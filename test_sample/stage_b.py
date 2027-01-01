"""Calibrate the regularized SPIRE objective on a training fold."""

from copy import deepcopy
from dataclasses import replace

# Measure loss gradients on training batches before setting their relative scales.
import numpy as np
import pandas as pd
import torch

# Use the training model and its saved loss coefficients.
from xai_chem import training as tr
from xai_chem.config import LossGradientScaling


# Reuse the SGLT2 warm-up length and five deterministic batch permutations.
WARMUP_EPOCHS = 10
BATCH_SEEDS = (42, 43, 44, 45, 46)
ACTIVE_AUXILIARIES = ("mmp_core", "mmp_difference", "fragment_consistency")


def optimizer_for(fold):
    """Create an optimizer without weight moments from the previous candidate."""
    return torch.optim.AdamW(
        fold.model.parameters(),
        lr=fold.config.learning_rate,
        weight_decay=fold.config.weight_decay,
    )


def _mean_square(loss, params, size):
    """Average squared loss gradients over all parameters, including inactive ones."""
    # An absent pair or fragment contributes zero to this mini-batch.
    if not loss.requires_grad:
        return 0.0
    gradients = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    total = loss.new_zeros(())
    for gradient in gradients:
        if gradient is not None:
            total = total + gradient.square().sum()
    return torch.sqrt(total / size).item() ** 2


def _measure(fold):
    """Balance auxiliary gradients against prediction over training batches only."""
    # Only the copy sees the warm-up. No optimizer state is shared with a trial.
    warm = replace(
        fold, model=deepcopy(fold.model),
        config=replace(fold.config, mmp_weight=0.0, fragment_frequency_weight=0.0),
    )
    optimizer = optimizer_for(warm)
    for epoch in range(WARMUP_EPOCHS):
        tr._optimization_epoch(warm, optimizer, epoch_index=epoch)

    params = tuple(p for p in warm.model.parameters() if p.requires_grad)
    size = sum(p.numel() for p in params)
    rows = []
    for seed in BATCH_SEEDS:
        batches = tr.source_row_data_loader(
            warm.dataset, warm.train_rows, batch_size=warm.config.supervised_batch_size,
            shuffle=True, seed=seed,
        )
        for index, batch in enumerate(batches):
            terms = tr._batch_loss_terms(warm, batch, include_mmp=True, include_fragment=True)
            # Measure P for the matched R ablation, without using it in MC.
            losses = {
                "prediction": terms.prediction_loss,
                "fragment_positive": terms.fragment_positive,
            }
            losses.update({key: getattr(terms, key) for key in ACTIVE_AUXILIARIES})
            rows.append(dict(
                seed=seed, batch=index, pairs=terms.mmp_pair_count,
                fragment=terms.fragment_active_occurrences > 0,
                **{key: _mean_square(loss, params, size) for key, loss in losses.items()},
            ))

    batches = pd.DataFrame(rows)
    # The calibration ratio is undefined when an active objective has no gradient.
    rms = np.sqrt(batches[list(losses)].mean(skipna=False))
    for key in ("prediction", *ACTIVE_AUXILIARIES):
        if not np.isfinite(rms[key]) or rms[key] <= 0:
            raise ValueError(f"Cannot calibrate {key}: train-only gradient RMS is {rms[key]}")
    scales = {key: rms.prediction / rms[key] for key in ACTIVE_AUXILIARIES}
    # The optional R fit uses this scale. MC ignores P even when its gradient is nonzero.
    if rms.fragment_positive > 0:
        scales["fragment_positive"] = rms.prediction / rms.fragment_positive
    calibration = LossGradientScaling(
        method="train_only_gradient_rms_v1", warmup_epochs=WARMUP_EPOCHS, batch_seeds=BATCH_SEEDS,
        training_row_count=len(warm.train_rows), trainable_parameter_count=size,
        batch_count=len(batches), mmp_active_batch_count=int(batches.pairs.gt(0).sum()),
        fragment_active_batch_count=int(batches.fragment.sum()),
        **{key + "_gradient_rms": float(value) for key, value in rms.items()},
        **{key + "_scale": float(value) for key, value in scales.items()},
    )
    return calibration, batches


def calibrate(template, optimization, validation_rows):
    """Warm up a copy at the selected Step 1 rates on the same training split."""
    if template.validation_rows != tuple(validation_rows):
        raise ValueError("Step 2 validation rows differ from Step 1")
    cfg = replace(template.config, **optimization)
    fold = replace(template, config=cfg)
    with torch.random.fork_rng(devices=[fold.device] if fold.device.type == "cuda" else []):
        return _measure(fold)


def model_config(base, group, rates, weights, reference, scaling, destination):
    """Keep the selected optimizer, MMP ratios and C coefficient fixed between MC, M and R."""
    # Only the positive term differs between R and MC. M has no active fragment term.
    positive = reference["fragment_positive_weight"] if group == "R" else 0.0
    if group == "R" and scaling.fragment_positive_gradient_rms <= 0:
        raise ValueError("A positive gradient RMS is needed to restore P in the R ablation")
    return replace(
        base, **rates, output_dir=destination,
        epochs=base.epochs if group == "U" else reference["epochs"],
        mmp_weight=0.0 if group == "U" else weights["w_mmp"],
        fragment_frequency_weight=weights["w_frag"] if group in ("MC", "R") else 0.0,
        fragment_positive_weight=positive,
        loss_gradient_scaling=scaling,
    )
