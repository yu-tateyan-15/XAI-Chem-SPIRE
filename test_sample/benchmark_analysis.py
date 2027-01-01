"""Compare molecular, matched-pair and atom-level results from the five fitted models."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

# All scores use held-out rows and retain the original target and atom scales.
import numpy as np
import pandas as pd
from sklearn import metrics

from test_sample.benchmark_folds import MODEL_LABELS
from test_sample.pair_metrics import reference_ranks, wisp_metrics
from xai_chem import mmp, wisp


BINARY = {"3mr", "amide_class", "pharmacophore", "ames"}
ANNOTATED = {"3mr", "amide_class", "pharmacophore", "N_minus_O", "crippen"}


def supplier_pairs(frame, task):
    """Construct test-only pairs after selection using the same cutoffs as the data notebook."""
    rows = frame.loc[frame.holdout].assign(pIC50=frame.target, document_chembl_ids=task)
    digits = max(3, len(str(len(frame))))
    meta = [dict(molecule_id=i, file=f"graph_{i:0{digits}d}.pt") for i in frame["index"]]
    entries, _ = mmp.build_dataset_entries(rows.to_dict("records"), [meta[i] for i in rows.index],
                                            morgan_radius=2, morgan_nbits=2048)
    for entry in entries:
        entry["row_idx"] = int(rows.index[entry["row_idx"]])
    config = mmp.MMPSubsetConfig(primary_mmp_class="single_cut,double_cut")
    pool, _, _, _ = mmp.build_mmp_pairs(
        entries, pattern=mmp.DEFAULT_RDMMPA_PATTERN, min_cuts=1, max_cuts=2,
        max_cut_bonds=20, min_core_atoms=3, prefilter=config,
    )
    selected, _, _ = mmp.select_pair_records(pool, config)
    data = frame.assign(pIC50=frame.target, document_chembl_ids=task)
    corrected, _ = mmp._correct_records(selected, dataset_rows=data.to_dict("records"), graph_meta=meta)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "test_pairs.csv"
        mmp.save_pair_table_csv(path, corrected)
        pairs = pd.read_csv(path).rename(columns={"pIC50_i":"target_i", "pIC50_j":"target_j"})
    if not (set(pairs.i_id) | set(pairs.j_id)) <= set(rows.index):
        raise ValueError("Both test MMP endpoints must be supplier test molecules")
    return pairs


def molecular_scores(pred, task):
    """Report raw errors and either regression R² or binary ranking performance."""
    y, yhat = pred.target_raw, pred.prediction_raw
    scores = dict(molecules=len(y), MAE=metrics.mean_absolute_error(y, yhat),
                  RMSE=np.sqrt(metrics.mean_squared_error(y, yhat)))
    if task in BINARY:
        scores.update(AUROC=metrics.roc_auc_score(y, yhat), AP=metrics.average_precision_score(y, yhat))
    else:
        scores["R²"] = metrics.r2_score(y, yhat)
    return scores


def reference_scores(ac, pred, reference, task, pairs):
    """Match labels by compound and SMILES atom index, excluding missing references only."""
    masks = pred.set_index("source_row_index").cid.map(reference)
    truth = masks.explode().rename("reference").to_frame()
    truth["smiles_atom_index"] = truth.groupby(level=0).cumcount()
    keys = ["source_row_index", "smiles_atom_index"]
    ranked = ac.set_index(keys).join(truth.set_index("smiles_atom_index", append=True))
    ranked["reference"] = ranked.reference.astype(float)
    ranked = ranked.reset_index("smiles_atom_index")
    scores = {"Annotated molecules": ranked.dropna(subset=["reference"]).index.nunique()}
    if task in ("crippen", "N_minus_O"):
        diff = ranked.atom_contribution_raw - ranked.reference
        # The affine intercept belongs to the molecule, so even a perfect fit can have atom error.
        scores["Atom MAE lower bound"] = diff.groupby(level=0).sum().abs().sum() / diff.count()
        truth_by_id = {i:g.set_index("smiles_atom_index").reference for i, g in ranked.groupby(level=0)}
        errors = []
        for pair in pairs.itertuples():
            a = truth_by_id[pair.i_id].loc[json.loads(pair.diff_i_json)].sum()
            b = truth_by_id[pair.j_id].loc[json.loads(pair.diff_j_json)].sum()
            errors.append(abs(pair.variable_attribution_gap_raw - (a - b)))
        if errors:
            scores["Substituent gap MAE"] = float(np.mean(errors))
        scores.update({"Atom MAE":diff.abs().mean(), "Atom RMSE":np.sqrt((diff ** 2).mean()),
                       "Atom r":ranked.atom_contribution_raw.corr(ranked.reference)})
    if task != "crippen":
        for sign in ([1, -1] if task == "N_minus_O" else [1]):
            rank = reference_ranks(ranked, "atom_contribution_raw", sign)
            tail = "Top" if sign == 1 else "Bottom"
            scores[tail + "-n"] = rank["hit_fraction"]
            scores[tail + " atom AUC"] = rank["mean_auc"]
    return scores


def pair_results(pairs, predictions, atoms, split):
    """Keep the fold-wide development atom SD as the WISP unit even for test pairs."""
    table, sd = wisp.build_wisp_pair_table(pairs, predictions, atoms, split=split)
    if split == "test":
        sd = float(atoms.loc[atoms.split != "test", "atom_contribution_raw"].std(ddof=0))
        for region in ("whole", "variable", "constant", "variable_plus_neighbor"):
            key = region + "_attribution_gap"
            table[key] = table[key + "_raw"] / sd
    return table, sd


def score_folds(work, task, locations, pairs, split):
    """Score each model separately. A repeated test molecule is never counted as five examples."""
    rows, predictions = [], []
    frame = pd.read_csv(work / "dataset.csv")
    if task in ANNOTATED:
        reference = pd.read_csv(work / "reference.csv").set_index("cid").ref.map(json.loads)
    for group, directory in locations.items():
        for i in range(5):
            folder = directory / f"fold_{i}"
            full = pd.read_csv(folder / "predictions.csv.gz")
            atoms = pd.read_csv(folder / "atoms.csv.gz")
            pred = full.loc[full.split == split].copy()
            pred["cid"] = frame.cid.loc[pred.source_row_index].to_numpy()
            part = atoms.loc[atoms.split == split]
            pair_table, _ = pair_results(pairs, full, atoms, split)
            values = wisp_metrics(pair_table) if len(pair_table) >= 2 else dict(n_pairs_evaluated=len(pair_table))
            truth = {}
            if task in ANNOTATED:
                changed = pair_table.merge(pairs[["pair_id","diff_i_json","diff_j_json"]], on="pair_id")
                truth = reference_scores(part, pred, reference, task, changed)
            rows.append(dict(model=MODEL_LABELS[group], fold=i, **molecular_scores(pred, task),
                             **values, **truth))
            predictions.append(pred.assign(model=MODEL_LABELS[group], fold=i))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def aggregate_molecules(predictions, task, split):
    """Pool one OOF prediction per molecule, or average the five predictions per test molecule."""
    counts = predictions.groupby(["model", "source_row_index"]).size()
    if not counts.eq(5 if split == "test" else 1).all():
        raise ValueError("Incorrect number of held-out predictions per molecule")
    pooled = predictions.groupby(["model", "source_row_index"], as_index=False).agg(
        target_raw=("target_raw", "first"), prediction_raw=("prediction_raw", "mean"),
    )
    return pd.DataFrame([dict(Model=name, **molecular_scores(part, task))
                         for name, part in pooled.groupby("model", sort=False)]).set_index("Model")


SCORE_NAMES = {
    "molecules":"Molecules", "n_pairs_evaluated":"MMPs",
    "whole_to_prediction_pearson_r_squared":"Molecule vs prediction r²",
    "variable_to_prediction_pearson_r_squared":"Substituent vs prediction r²",
    "constant_attribution_gap_std":"Core gap SD",
    "variable_to_prediction_direction_accuracy":"Substituent direction accuracy",
    "whole_to_observed_pearson_r_squared":"Molecule vs observation r²",
}


def summary_table(scores):
    """Show mean and sample SD across five separately scored models, including all molecules."""
    values = scores.drop(columns="fold").rename(columns=SCORE_NAMES).groupby("model", sort=False)
    mean, sd = values.mean().T, values.std().T
    return pd.concat({key:pd.DataFrame({"Mean":mean[key], "SD":sd[key]}) for key in mean}, axis=1)


def test_rank_stability(directory):
    """Summarize the ten pairwise fold correlations of atom ranks per supplier test molecule."""
    columns = []
    for fold in range(5):
        ac = pd.read_csv(directory / f"fold_{fold}/atoms.csv.gz")
        test = ac.loc[ac.split == "test"].set_index(["source_row_index", "smiles_atom_index"])
        columns.append(test.atom_contribution_raw.rename(fold))
    scores = pd.concat(columns, axis=1)
    rows = []
    for idx, group in scores.groupby(level=0):
        corr = group.corr(method="spearman").to_numpy()[np.triu_indices(5, k=1)]
        finite = corr[np.isfinite(corr)]
        rows.append(dict(molecule=idx, comparisons=len(finite),
                         mean_rho=finite.mean() if len(finite) else np.nan))
    return pd.DataFrame(rows)
