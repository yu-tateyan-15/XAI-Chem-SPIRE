"""Report MMP records, unique molecule pairs and distinct covered molecules per split."""

# Count endpoint rows on compact arrays rather than retaining every rejected mapping.
import numpy as np
import pandas as pd


def pair_counts(indices, members):
    """Use the same molecule denominator for both cut classes and their union."""
    # NOTE: CONTRACT Each record has two ordered zero-based row IDs (i < j) and one cut count.
    n = int(members.sum())
    if not n:
        raise ValueError("A coverage fraction needs at least one eligible molecule")
    i, j, cuts = indices.T
    keep = members[i] & members[j]
    left, right = i[keep], j[keep]
    single = int(np.count_nonzero(cuts[keep] == 1))

    # Several cores may connect the same endpoints. Count the endpoints only once for coverage.
    distinct_pairs = np.unique(left.astype(np.int64) * members.size + right).size
    present = np.zeros_like(members, dtype=bool)
    present[left] = present[right] = True
    covered = int(present.sum())
    return dict(molecules=n, total=len(left), single_cut=single, double_cut=len(left)-single,
                distinct_pairs=distinct_pairs, covered=covered, coverage=covered/n)


def coverage_by_split(raw_indices, selected, fold_ids, folds):
    """Count all candidates and the final representatives on each identical population."""
    # A negative assignment marks a supplier holdout. Never include cross-boundary pairs.
    rows = []
    dev = fold_ids >= 0
    partitions = [("development", "all", dev)]
    for k in folds:
        partitions.extend([("train", k, dev & (fold_ids != k)), ("validation", k, fold_ids == k)])
    for partition, fold, members in partitions:
        for stage, pairs in [("all", raw_indices), ("filtered", selected)]:
            stats = pair_counts(pairs, members)
            rows.append(dict(partition=partition, fold=fold, stage=stage, **stats))
    return pd.DataFrame(rows)
