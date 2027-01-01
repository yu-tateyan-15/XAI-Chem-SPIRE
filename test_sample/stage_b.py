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


def _adamw(fold):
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
    optimizer = _adamw(warm)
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
            # Raw losses share one forward pass. Pos is measured only for comparison.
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
    # Pos has zero weight even when its reference scale is measurable.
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


def prepare_stage_b(stage_a, raw_dataset, validation_rows, sglt2_r):
    """Use Stage A's optimizer settings and the published R weight ratios.

    Pass the selected U config with this fold's train-only MMP file and a new
    output path, the development validation rows, and the sglt2_R.json mapping.
    The published fold-specific scales never enter the new benchmark.
    """
    config = replace(
        stage_a, epochs=sglt2_r["epochs"], fragment_positive_weight=0.0,
        loss_gradient_scaling=LossGradientScaling(),
        **{key: sglt2_r[key] for key in (
            "mmp_weight", "mmp_core_weight", "mmp_difference_weight",
            "fragment_frequency_weight", "fragment_consistency_weight",
        )},
    )
    tr.seed_training_runtime(config.seed, deterministic_cudnn=True)
    fold = tr._prepare_fold(config, raw_dataset=raw_dataset)
    # Calibration and model selection must use the same rows as the prediction-only model.
    if fold.validation_rows != tuple(validation_rows):
        raise ValueError("Stage B validation rows differ from the prepared fold")
    with torch.random.fork_rng(devices=[fold.device] if fold.device.type == "cuda" else []):
        scaling, batches = _measure(fold)
    calibrated = replace(config, loss_gradient_scaling=scaling)
    return replace(fold, config=calibrated), batches


def stage_b_trials(fold):
    """Yield B0, three M and six MC trials from one freshly calibrated fold."""
    cfg = fold.config
    ref_mmp, ref_frag = cfg.mmp_weight, cfg.fragment_frequency_weight
    # The original logarithmic search capped both group weights at 0.90.
    grid = [(0.0, 0.0)] + [
        (wm, wf)
        for wf in (0.0, ref_frag / 10, ref_frag)
        for wm in (ref_mmp / 10, ref_mmp, 0.90)
    ]
    # Replay the post-initialization dropout stream as well as the initial weights.
    devices = [fold.device] if fold.device.type == "cuda" else []
    for index, (w_mmp, w_frag) in enumerate(grid):
        trial = replace(
            cfg, mmp_weight=w_mmp, fragment_frequency_weight=w_frag,
            output_dir=cfg.output_dir / f"B{index}",
        )
        with torch.random.fork_rng(devices=devices):
            fresh = replace(fold, model=deepcopy(fold.model), config=trial)
            yield index, fresh, _adamw(fresh)
