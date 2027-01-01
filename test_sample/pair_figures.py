"""Select validation examples and align coordinates for the SGLT2 atom grid."""

import json

# Align each matched core and keep atom scores in the original SMILES order.
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point3D


def choose_pairs(pairs, count, seed):
    """Alternate cut counts and prefer new cores and endpoints without viewing predictions."""
    shuffled = pairs.sort_values("pair_id").sample(frac=1, random_state=seed)
    # Larger shared regions make comparisons readable. The seeded order breaks exact ties.
    shuffled = shuffled.sort_values("core_fraction_min", ascending=False, kind="stable")
    ranked = shuffled.assign(rank=shuffled.groupby("cut_count").cumcount()).sort_values(
        ["rank", "cut_count"]
    )
    selected, used, cores = [], set(), set()
    # Prefer independent examples, allowing reuse only if distinct pairs are scarce.
    for distinct_core, distinct_molecules in [(True, True), (False, True), (False, False)]:
        for pair in ranked.itertuples():
            if len(selected) == count:
                break
            if pair.pair_id in selected or (distinct_core and pair.core_smiles in cores):
                continue
            if distinct_molecules and (pair.i_id in used or pair.j_id in used):
                continue
            selected.append(pair.pair_id)
            cores.add(pair.core_smiles)
            used.update((pair.i_id, pair.j_id))
    return pairs.set_index("pair_id", drop=False).loc[selected].reset_index(drop=True)


def aligned_pair(row):
    """Constrain B to the largest connected piece of the recorded common core of A."""
    a, b = Chem.MolFromSmiles(row.smiles_i), Chem.MolFromSmiles(row.smiles_j)
    mapping = dict(json.loads(row.core_pairs_json))
    cut = Chem.FragmentOnBonds(a, json.loads(row.cut_bond_indices_i_json), addDummies=False)
    pieces = [part for part in Chem.GetMolFrags(cut) if set(part) <= mapping.keys()]
    # Constraining both ends of a double cut can distort the new linker.
    anchor = max(pieces, key=len)
    atom_map = [(i, mapping[i]) for i in anchor]
    rdDepictor.Compute2DCoords(a, forceRDKit=True)
    rdDepictor.GenerateDepictionMatching2DStructure(b, a, atom_map, -1, True)
    xy_a = a.GetConformer().GetPositions()[list(anchor), :2]
    xy_b = b.GetConformer().GetPositions()[[mapping[i] for i in anchor], :2]
    # RDKit may rotate or translate the completed drawing after constraining the core.
    rotation, _ = orthogonal_procrustes(xy_b - xy_b.mean(0), xy_a - xy_a.mean(0))
    coords = (b.GetConformer().GetPositions()[:, :2] - xy_b.mean(0)) @ rotation + xy_a.mean(0)
    for idx, (x, y) in enumerate(coords):
        b.GetConformer().SetAtomPosition(idx, Point3D(x, y, 0))
    delta = xy_a - coords[[mapping[i] for i in anchor]]
    return (a, b), atom_map, float(np.linalg.norm(delta, axis=1).max())


def drawing_smiles(smiles, molecule):
    """Supply only 2D coordinates to the standard renderer, in the original atom order."""
    # NOTE: CONTRACT The input SMILES and the aligned molecule share one atom order.
    points = molecule.GetConformer().GetPositions()
    xy = ";".join(f"{x:.10f},{y:.10f}," for x, y, _ in points)
    return f"{smiles} |({xy})|"



def atom_table(row, atoms):
    """Keep the original indices and show the declared core correspondence."""
    mapping = dict(json.loads(row.core_pairs_json))
    pieces = []
    for name, idx, side, matched in [
        ("A", row.i_id, "i", mapping), ("B", row.j_id, "j", {v: k for k, v in mapping.items()}),
    ]:
        table = atoms.loc[[idx]].sort_values("atom").copy()
        table["side"] = name
        table["partner_atom"] = table.atom.map(matched).astype("Int64")
        changed = json.loads(getattr(row, f"diff_{side}_json"))
        table["region"] = np.where(table.atom.isin(changed), "changed", "core")
        pieces.append(table)
    return pd.concat(pieces, ignore_index=True)
