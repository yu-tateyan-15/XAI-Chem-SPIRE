"""Summaries of already exported validation predictions and atom contributions."""

import numpy as np
import pandas as pd
from xai_chem import wisp


def wisp_metrics(pairs):
    """Keep the defined WISP metrics when, for instance, every target gap is +1."""
    # NOTE: CONTRACT Only finite validation pairs with nonconstant predicted gaps enter.
    observed = pairs.observed_gap
    if observed.nunique() > 1:
        return wisp.summarize_official_wisp_metrics(pairs)
    # The official wrapper raises on a constant target. The remaining four
    # definitions do not depend on target values and use the original i-j order.
    pred = pairs.prediction_gap
    var = pairs.variable_attribution_gap
    return {
        "n_pairs_evaluated": len(pairs),
        "whole_to_prediction_pearson_r_squared": pred.corr(pairs.whole_attribution_gap)**2,
        "variable_to_prediction_pearson_r_squared": pred.corr(var)**2,
        "whole_to_observed_pearson_r_squared": np.nan,
        "constant_attribution_gap_std": pairs.constant_attribution_gap.std(ddof=0),
        "variable_to_prediction_direction_accuracy": ((var > 0) == (pred > 0)).mean(),
    }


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
