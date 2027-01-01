"""Compute frequency-weighted positivity and consistency penalties on training fragments."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Mapping, Sequence

# Use RDKit cuts and differentiable tensor means for fragment scores.
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import BRICS
from torch import Tensor


BRICS_CACHE_SCHEMA_VERSION = "brics_positive_consistency_v5"


@dataclass(frozen=True)
class FragmentOccurrence:
    """One BRICS fragment occurrence in graph atom order."""

    source_row_index: int
    fragment_smiles: str
    graph_atom_indices: tuple[int, ...]


@dataclass(frozen=True)
class FragmentFrequencySpec:
    """Train-fold fragment population and positive-reference scale."""

    occurrences: tuple[FragmentOccurrence, ...]
    frequencies: Mapping[str, float]
    positive_margin: float
    train_graph_count: int
    min_heavy_atoms: int
    min_count: int
    min_frequency: float


@dataclass(frozen=True)
class FragmentFrequencyLoss:
    """Differentiable fragment objective and its named components."""

    total: Tensor
    positive: Tensor
    consistency: Tensor
    inconsistency: Tensor
    active_fragment_count: int
    active_occurrence_count: int


def brics_fragments_for_smiles(
    smiles: str,
    *,
    min_heavy_atoms: int,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """Return frozen-definition BRICS fragments in heavy-atom SMILES order."""

    if isinstance(min_heavy_atoms, bool) or not isinstance(
        min_heavy_atoms, int
    ):
        raise TypeError("min_heavy_atoms must be an integer")
    if min_heavy_atoms < 1:
        raise ValueError("min_heavy_atoms must be positive")
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    heavy_atom_indices = {
        int(atom.GetIdx()): heavy_index
        for heavy_index, atom in enumerate(
            atom
            for atom in molecule.GetAtoms()
            if int(atom.GetAtomicNum()) > 1
        )
    }
    molecule_with_hydrogen = Chem.AddHs(molecule)
    broken = BRICS.BreakBRICSBonds(molecule_with_hydrogen)
    atom_mappings: list[tuple[int, ...]] = []
    fragments = Chem.GetMolFrags(
        broken,
        asMols=True,
        fragsMolAtomMapping=atom_mappings,
    )
    results: list[tuple[str, tuple[int, ...]]] = []
    for fragment, raw_atom_indices in zip(
        fragments,
        atom_mappings,
        strict=True,
    ):
        heavy_indices = tuple(
            sorted(
                {
                    heavy_atom_indices[int(atom_index)]
                    for atom_index in raw_atom_indices
                    if int(atom_index) in heavy_atom_indices
                }
            )
        )
        if len(heavy_indices) < min_heavy_atoms:
            continue
        results.append((Chem.MolToSmiles(fragment), heavy_indices))
    return tuple(results)


def _fragment_inputs(
    train_source_rows: Sequence[int], min_count: int, min_frequency: float,
) -> tuple[tuple[int, ...], float]:
    """Check fold identity and frequency cutoffs once at the input boundary."""

    if isinstance(min_count, bool) or not isinstance(min_count, int):
        raise TypeError("min_count must be an integer")
    if min_count < 1:
        raise ValueError("min_count must be positive")
    frequency_threshold = float(min_frequency)
    if not np.isfinite(frequency_threshold) or not (
        0.0 <= frequency_threshold < 1.0
    ):
        raise ValueError("min_frequency must satisfy 0 <= value < 1")
    rows = tuple(int(row) for row in train_source_rows)
    if not rows or len(set(rows)) != len(rows):
        raise ValueError("train_source_rows must contain unique rows")
    return rows, frequency_threshold


def _training_fragment_summary(
    raw_occurrences: list[FragmentOccurrence],
    molecule_fragments: list[set[str]],
    scaled_activity_per_atom: list[float],
    *,
    min_heavy_atoms: int,
    min_count: int,
    frequency_threshold: float,
) -> FragmentFrequencySpec:
    """Count each motif once per training molecule but keep every atom occurrence."""

    document_counts = Counter(
        fragment
        for fragments in molecule_fragments
        for fragment in fragments
    )
    graph_count = len(molecule_fragments)
    retained = {
        fragment
        for fragment, count in document_counts.items()
        if count >= min_count
    }
    frequencies = {
        fragment: document_counts[fragment] / float(graph_count)
        for fragment in sorted(retained)
    }
    occurrences = tuple(
        occurrence
        for occurrence in raw_occurrences
        if occurrence.fragment_smiles in retained
    )
    # The median absolute target per atom sets both the hinge and variance scales.
    positive_margin = float(np.median(scaled_activity_per_atom))
    if not np.isfinite(positive_margin) or positive_margin <= 0.0:
        raise ValueError(
            "Train-fold fragment positive margin must be finite and positive"
        )
    if not any(
        frequency > frequency_threshold
        for frequency in frequencies.values()
    ):
        raise ValueError(
            "No retained train-fold fragment exceeds min_frequency"
        )
    return FragmentFrequencySpec(
        occurrences=occurrences,
        frequencies=frequencies,
        positive_margin=positive_margin,
        train_graph_count=graph_count,
        min_heavy_atoms=min_heavy_atoms,
        min_count=min_count,
        min_frequency=frequency_threshold,
    )


def build_fragment_frequency_spec(
    dataset,
    train_source_rows: Sequence[int],
    *,
    min_heavy_atoms: int = 1,
    min_count: int = 3,
    min_frequency: float = 0.1,
) -> FragmentFrequencySpec:
    """Build the frozen train-fold fragment population without disk fallback."""

    rows, frequency_threshold = _fragment_inputs(train_source_rows, min_count, min_frequency)

    raw_occurrences: list[FragmentOccurrence] = []
    molecule_fragments: list[set[str]] = []
    scaled_activity_per_atom: list[float] = []
    for source_row in rows:
        graph = dataset[dataset.position_for_source_row(source_row)]
        if int(graph.graph_idx) != source_row:
            raise ValueError("Dataset/source-row identity mismatch")
        mapping = graph.smiles_to_graph_atom_index.detach().cpu().numpy()
        if not np.array_equal(
            np.sort(mapping),
            np.arange(int(graph.num_nodes)),
        ):
            raise ValueError("SMILES-to-graph atom mapping is not bijective")
        fragments = brics_fragments_for_smiles(
            str(graph.smiles),
            min_heavy_atoms=min_heavy_atoms,
        )
        molecule_fragments.append(
            {fragment_smiles for fragment_smiles, _ in fragments}
        )
        for fragment_smiles, smiles_atom_indices in fragments:
            graph_atom_indices = tuple(
                sorted(int(mapping[index]) for index in smiles_atom_indices)
            )
            if not graph_atom_indices:
                raise ValueError("BRICS occurrence has no graph atoms")
            raw_occurrences.append(
                FragmentOccurrence(
                    source_row_index=source_row,
                    fragment_smiles=fragment_smiles,
                    graph_atom_indices=graph_atom_indices,
                )
            )
        scaled_target = float(graph.y.detach().cpu().reshape(-1)[0])
        if not np.isfinite(scaled_target):
            raise ValueError("Scaled training target is non-finite")
        scaled_activity_per_atom.append(
            abs(scaled_target) / float(graph.num_nodes)
        )

    return _training_fragment_summary(
        raw_occurrences, molecule_fragments, scaled_activity_per_atom,
        min_heavy_atoms=min_heavy_atoms, min_count=min_count, frequency_threshold=frequency_threshold,
    )


def load_fragment_frequency_spec(
    cache_path: Path | str,
    dataset,
    train_source_rows: Sequence[int],
    *,
    min_heavy_atoms: int = 1,
    min_count: int = 3,
    min_frequency: float = 0.1,
) -> FragmentFrequencySpec:
    """Load cached BRICS occurrences and refit fold-local statistics.

    The Input_dataset cache may include molecules later excluded by the
    atom-representation eligibility contract. Fragment occurrence generation
    is reused, while document frequencies and the standardized positive
    margin are recomputed on the exact active training rows.
    """

    # Read trusted local occurrences only. Recompute frequencies on training rows.
    with Path(cache_path).open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict):
        raise TypeError("BRICS cache payload must be a dictionary")
    required = {
        "schema_version",
        "global_frag_freqs",
        "positive_margin",
        "frag_cache",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise KeyError(f"BRICS cache is missing fields: {missing}")
    if payload["schema_version"] != BRICS_CACHE_SCHEMA_VERSION:
        raise ValueError(
            "BRICS cache schema differs from the active fragment contract"
        )
    cached_occurrences = payload["frag_cache"]
    if not isinstance(cached_occurrences, dict):
        raise TypeError("BRICS frag_cache must be a dictionary")

    rows, frequency_threshold = _fragment_inputs(train_source_rows, min_count, min_frequency)

    raw_occurrences: list[FragmentOccurrence] = []
    molecule_fragments: list[set[str]] = []
    scaled_activity_per_atom: list[float] = []
    for source_row in rows:
        graph = dataset[dataset.position_for_source_row(source_row)]
        if int(graph.graph_idx) != source_row:
            raise ValueError("Dataset/source-row identity mismatch")
        fragments, atom_sets = cached_occurrences[source_row]
        molecule_fragments.append(set(str(item) for item in fragments))
        for fragment_smiles, atom_indices in zip(
            fragments,
            atom_sets,
            strict=True,
        ):
            graph_atom_indices = tuple(
                sorted(int(index) for index in atom_indices)
            )
            if not graph_atom_indices:
                raise ValueError("BRICS occurrence has no graph atoms")
            if (
                graph_atom_indices[0] < 0
                or graph_atom_indices[-1] >= int(graph.num_nodes)
            ):
                raise ValueError(
                    "BRICS cache atom index is outside the graph"
                )
            raw_occurrences.append(
                FragmentOccurrence(
                    source_row_index=source_row,
                    fragment_smiles=str(fragment_smiles),
                    graph_atom_indices=graph_atom_indices,
                )
            )
        scaled_target = float(graph.y.detach().cpu().reshape(-1)[0])
        if not np.isfinite(scaled_target):
            raise ValueError("Scaled training target is non-finite")
        scaled_activity_per_atom.append(
            abs(scaled_target) / float(graph.num_nodes)
        )

    return _training_fragment_summary(
        raw_occurrences, molecule_fragments, scaled_activity_per_atom,
        min_heavy_atoms=min_heavy_atoms, min_count=min_count, frequency_threshold=frequency_threshold,
    )


def compute_fragment_frequency_loss(
    contributions: Mapping[int, Tensor],
    spec: FragmentFrequencySpec,
    *,
    positive_weight: float = 1.0,
    consistency_weight: float = 1.0,
    eps: float = 1.0e-12,
) -> FragmentFrequencyLoss:
    """Compute the frozen positive/consistency fragment objective exactly."""

    # NOTE: CONTRACT The fold builder supplies nonempty graph indices and same-device atom vectors.
    positive_coefficient = float(positive_weight)
    consistency_coefficient = float(consistency_weight)
    epsilon = float(eps)
    for name, value in {
        "positive_weight": positive_coefficient,
        "consistency_weight": consistency_coefficient,
        "eps": epsilon,
    }.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if positive_coefficient < 0.0 or consistency_coefficient < 0.0:
        raise ValueError("Fragment component weights cannot be negative")
    if positive_coefficient + consistency_coefficient <= 0.0:
        raise ValueError(
            "At least one fragment component weight must be positive"
        )
    if not np.isfinite(spec.positive_margin) or spec.positive_margin <= 0:
        raise ValueError("Fragment margin must be finite and positive")
    if epsilon <= 0.0:
        raise ValueError("eps must be positive")

    scores: dict[str, list[Tensor]] = defaultdict(list)
    for occurrence in spec.occurrences:
        frequency = spec.frequencies[occurrence.fragment_smiles]
        if frequency <= spec.min_frequency:
            continue
        # Collate the heavy atoms of a single occurrence before pooling across molecules.
        values = contributions[occurrence.source_row_index]
        index = torch.as_tensor(occurrence.graph_atom_indices, dtype=torch.long, device=values.device)
        scores[occurrence.fragment_smiles].append(values.index_select(0, index).mean())
    if not scores:
        raise ValueError("No active fragment occurrences are available")

    reference = next(iter(scores.values()))[0]
    margin = reference.new_tensor(spec.positive_margin)
    positive_sum = reference.new_zeros(())
    positive_frequency_sum = 0.0
    consistency_sum = reference.new_zeros(())
    repeated_occurrences = 0
    active_occurrences = 0
    # The hinge uses molecular frequency. Variance needs at least two occurrences.
    for fragment, fragment_scores in scores.items():
        values = torch.stack(fragment_scores)
        frequency = float(spec.frequencies[fragment])
        positive_sum = positive_sum + frequency * torch.relu(
            1.0 - values / margin
        ).square().mean()
        positive_frequency_sum += frequency
        active_occurrences += int(values.numel())
        if values.numel() >= 2:
            count = int(values.numel())
            consistency_sum = (
                consistency_sum
                + count * torch.var(values, unbiased=False)
            )
            repeated_occurrences += count

    positive = positive_sum / (positive_frequency_sum + epsilon)
    if repeated_occurrences:
        inconsistency = consistency_sum / float(repeated_occurrences)
        consistency = consistency_sum / (
            margin.square() * float(repeated_occurrences) + epsilon
        )
    else:
        inconsistency = reference.new_zeros(())
        consistency = reference.new_zeros(())
    total = (
        positive_coefficient * positive
        + consistency_coefficient * consistency
    )
    # Check the reduced loss once, avoiding a device synchronization per occurrence.
    if not torch.isfinite(total):
        raise ValueError("Non-finite fragment loss")
    return FragmentFrequencyLoss(
        total=total,
        positive=positive,
        consistency=consistency,
        inconsistency=inconsistency,
        active_fragment_count=len(scores),
        active_occurrence_count=active_occurrences,
    )
