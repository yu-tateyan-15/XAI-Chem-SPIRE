"""Summaries of already exported validation predictions and atom contributions."""

# Pool atom ranks and distinguish undefined correlations from zero.
import numpy as np

# Use the same prediction-gap definitions across datasets.
from xai_chem.wisp import summarize_official_wisp_metrics as wisp_metrics


def reference_ranks(atoms, score, sign):
    """Pool top-n hits with boundary ties, and average within-molecule AUCs."""
    # Missing reference annotations are excluded only from these atom-level metrics.
    ranked = atoms.dropna(subset=["reference"])
    groups = ranked.groupby(level="source_row_index")[score]
    positive = sign * ranked.reference > 0
    total = groups.size()
    n = positive.groupby(level="source_row_index").sum()
    # Average ranks yield the per-molecule Mann–Whitney estimate of ROC AUC.
    rank = groups.rank(method="average", ascending=sign > 0)
    rank_sum = rank.where(positive, 0).groupby(level="source_row_index").sum()
    auc = (rank_sum - n * (n + 1) / 2) / (n * (total - n)).replace(0, np.nan)
    # The benchmark counts every tie at the n-th position in the denominator.
    chosen = groups.rank(method="min", ascending=sign < 0) <= ranked.index.map(n)
    return dict(model=score, tail="top" if sign > 0 else "bottom", n_labeled=len(total),
                n_auc=auc.count(), mean_auc=auc.mean(), n_reference=n.sum(),
                n_chosen=chosen.sum(), hits=(chosen & positive).sum(),
                hit_fraction=(chosen & positive).sum() / chosen.sum())
