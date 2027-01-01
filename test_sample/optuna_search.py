"""Select model settings from completed five-fold Optuna trials."""

from math import isfinite
from statistics import mean

# Persist trial state on a mounted drive without a symlink lock.
import optuna
from optuna.distributions import FloatDistribution
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState


# Both searches start with five independent draws. All ranges are logarithmic.
STARTUP_TRIALS = 5
SPACE = {
    "U": {"learning_rate": FloatDistribution(5e-5, 1e-3, log=True),
          "weight_decay": FloatDistribution(1e-5, 1e-2, log=True)},
    "MC": {"w_mmp": FloatDistribution(.01, .90, log=True),
           "w_frag": FloatDistribution(.01, .90, log=True)},
}


def open_study(directory, group, *, auxiliary=True):
    """Open one experiment. The controller is the only writer to its journal."""
    # NOTE: CONTRACT Start a second controller only after the previous one has stopped.
    directory.mkdir(parents=True, exist_ok=True)
    path = str(directory / "optuna.log")
    storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    count = 2 if group == "MC" and auxiliary else 1
    study = optuna.create_study(storage=storage, study_name=group, directions=["minimize"] * count,
                                load_if_exists=True, pruner=optuna.pruners.NopPruner())
    # A partial trial keeps its files. Repeat the same settings for all five folds under a new ID.
    for previous in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(previous.number, state=TrialState.FAIL)
        study.enqueue_trial(previous.params)
    return study


def propose(study, target, workers):
    """Yield up to three proposals at a time until the requested total has completed."""
    if target < 1 or workers not in (1, 2, 3):
        raise ValueError("Use a positive trial count and one, two or three workers.")
    finished = len(study.get_trials(states=(TrialState.COMPLETE,)))
    if target < finished:
        raise ValueError("Use another run directory to request fewer than the completed trials.")
    while finished < target:
        # The sixth proposal must see all five initial results, regardless of concurrency.
        end = min(target, finished + workers)
        if finished < STARTUP_TRIALS:
            end = min(end, STARTUP_TRIALS)
        wave = []
        for slot in range(finished, end):
            # The logical proposal number anchors the random stream across kernel restarts.
            study.sampler = optuna.samplers.TPESampler(
                seed=42 + slot, n_startup_trials=STARTUP_TRIALS,
                multivariate=study.study_name == "MC", constant_liar=workers > 1,
            )
            wave.append(study.ask(fixed_distributions=SPACE[study.study_name]))
        yield wave
        finished = end


def record(study, trial, rows):
    """Use equal fold weights, regardless of small differences in validation size."""
    if sorted(row["fold"] for row in rows) != list(range(5)):
        raise ValueError("One validation result per fold is required.")
    values = [mean(row["rmse"] for row in rows)]
    if len(study.directions) == 2:
        values.append(mean(row["auxiliary"] for row in rows))
    if not all(isfinite(value) for value in values):
        raise ValueError("The validation objective must be finite.")
    study.tell(trial, values)


def winner(study):
    """Minimize mean RMSE on the Pareto front, then auxiliary loss and trial number."""
    return min(study.best_trials, key=lambda trial: (*trial.values, trial.number))
