"""Run candidate fits on independent processes and share only saved fold inputs."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from multiprocessing import get_context
from time import perf_counter
import json

# Each worker owns its random streams, parameters and optimizer state.
import numpy as np
import pandas as pd
import torch

from test_sample import benchmark_folds as bf, optuna_search as search, stage_b as sb
from test_sample.benchmark_time import device_name
from xai_chem import training as tr
from xai_chem.config import LossGradientScaling
from xai_chem.dataset import CacheBackedGraphDataset


# This cache belongs to one spawned process. Graph features are shared across its folds.
_folds = {}


def prepare_worker(configs, test_rows):
    """Initialize identical networks, and save the state before the first dropout draw."""
    torch.set_num_threads(2)
    raw = CacheBackedGraphDataset(configs[0].data, validate_all=True)
    if test_rows and tuple(raw.fold_indices.pop(5)) != test_rows:
        raise ValueError("The supplier test rows differ from the reserved partition")
    for config in configs:
        tr.seed_training_runtime(config.seed, deterministic_cudnn=True)
        fold = tr._prepare_fold(config, raw_dataset=raw)
        cuda = torch.cuda.get_rng_state(fold.device) if fold.device.type == "cuda" else None
        _folds[config.validation_fold] = (fold, torch.get_rng_state(), cuda, bf.validation_population(fold))


def start_workers(configs, test_rows, workers):
    """Use one process per simultaneous candidate on the specified device."""
    if workers not in (1, 2, 3):
        raise ValueError("Choose one, two or three simultaneous candidates")
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"),
        initializer=prepare_worker, initargs=(configs, test_rows),
    )


def population_counts():
    """Determine whether all three validation losses are defined in every fold."""
    return [dict(fold=i, train=len(f.train_rows), validation=len(f.validation_rows),
                 pairs=len(records), fragments=len(spec.occurrences))
            for i, (f, _, _, (records, spec)) in _folds.items()]


def reset_stream(number):
    """Make the starting random stream independent of preceding trial lengths."""
    template, cpu, cuda, _ = _folds[number]
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, template.device)
    return template


def calibrate_folds(directory, rates):
    """Estimate the component scales once per chosen optimizer and training fold."""
    directory.mkdir(parents=True, exist_ok=True)
    scales = {}
    for number in _folds:
        path = directory / f"fold_{number}.json"
        if path.exists():
            scales[number] = LossGradientScaling(**json.loads(path.read_text()))
            continue
        template = reset_stream(number)
        scale, batches = sb.calibrate(template, rates, template.validation_rows)
        batches.to_csv(directory / f"fold_{number}.csv", index=False)
        path.write_text(json.dumps(scale.as_dict(), indent=2))
        scales[number] = scale
    return scales


def fit_trial(directory, group, rates, weights, reference, scales, auxiliary):
    """Fit every fold of a single proposal, always starting from the same untrained model."""
    label = bf.MODEL_LABELS[group]
    if directory.name.startswith("trial_"):
        label += " " + directory.name
    summaries = []
    for number in _folds:
        base = reset_stream(number)
        cfg = sb.model_config(base.config, group, rates, weights, reference, scales[number],
                              directory / f"fold_{number}")
        fit = replace(base, model=deepcopy(base.model), config=cfg)
        start = perf_counter()
        history, epoch = bf.fit_candidate(fit, sb.optimizer_for(fit), label)
        training = perf_counter() - start
        best = history.iloc[epoch - 1]
        row = dict(device=device_name(base.device), fold=number, epoch=int(epoch), epochs=len(history),
                   rmse=float(best.validation_rmse_raw), mae=float(best.validation_mae_raw),
                   fit_seconds=training)
        if auxiliary:
            row.update(bf.validation_losses(fit, *_folds[number][3]))
        row["score_seconds"] = perf_counter() - start - training
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(directory / "scores.csv", index=False)
    return summaries


def export_trial(directory, test_rows):
    """Export predictions only after the two selections are final for this run."""
    rows = []
    for number, (base, _, _, _) in _folds.items():
        folder = directory / f"fold_{number}"
        fold = replace(base, model=deepcopy(base.model), config=replace(base.config, output_dir=folder))
        rows.append(dict(device=device_name(base.device), fold=number, **bf.export_selected(fold, test_rows)))
    return rows


def optimize(pool, study, target, workers, directory, reference, scales, rates=None):
    """Request an Optuna batch, wait for its five-fold results and then update the study."""
    group = study.study_name
    for wave in search.propose(study, target, workers):
        start = perf_counter()
        jobs = []
        for trial in wave:
            lr_wd, weights = (trial.params, {}) if group == "U" else (rates, trial.params)
            folder = directory / f"trial_{trial.number}"
            jobs.append(pool.submit(fit_trial, folder, group, lr_wd, weights, reference, scales,
                                    len(study.directions) == 2))
        rows = [job.result() for job in jobs]
        elapsed = perf_counter() - start
        for trial, result in zip(wave, rows):
            # Allocate a concurrent batch's wall time evenly to avoid double counting.
            trial.set_user_attr("seconds", elapsed / len(wave))
            trial.set_user_attr("workers", workers)
            trial.set_user_attr("device", result[0]["device"])
            search.record(study, trial, result)
            print(bf.MODEL_LABELS[group], "trial", trial.number, trial.params, "validation RMSE",
                  round(float(np.mean([r["rmse"] for r in result])), 5),
                  "selected epochs", [r["epoch"] for r in result], flush=True)
    return search.winner(study)
