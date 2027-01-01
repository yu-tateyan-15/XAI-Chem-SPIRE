"""Keep elapsed time separate from mean and cumulative fit duration."""

import platform

# Report the host used for each stage, including any accelerator actually used.
import pandas as pd
import torch


def device_name(device):
    """Return a device label without local host names or user identifiers."""
    if str(device).startswith("cuda"):
        return "Colab GPU · " + torch.cuda.get_device_name(device)
    if platform.system() == "Darwin":
        return "Mac CPU · " + platform.machine()
    return platform.system() + " CPU"


def cost(device, operation, seconds, count, unit):
    """Keep the denominator and time unit explicit on every line."""
    return {"Device":device, "Stage":operation, "Count":int(count), "Unit":unit,
            "Total (s)":float(seconds), "Mean per unit (s)":float(seconds)/count}


def study_costs(study, operation):
    """Give elapsed time per completed five-fold candidate for each hardware setting."""
    import optuna

    batches = pd.DataFrame([dict(device=t.user_attrs["device"],workers=t.user_attrs["workers"],
                                 seconds=t.user_attrs["seconds"])
                            for t in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))])
    return [cost(host, f"{operation} · {workers} worker(s)", group.seconds.sum(), len(group),
                 "five-fold candidate")
            for (host,workers),group in batches.groupby(["device","workers"])]


def fit_costs(directories, names):
    """Show selected-fit times. These durations are already included in search or ablation time."""
    rows = []
    for key, directory in directories.items():
        scores = pd.read_csv(directory / "scores.csv")
        for host, group in scores.groupby("device"):
            rows.append(cost(host, names[key] + " · selected fit", group.fit_seconds.sum(),
                             len(group), "one fold"))
    return rows
