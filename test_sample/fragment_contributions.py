"""Aggregate out-of-fold raw atom sums by disjoint BRICS parts or selected SMARTS sites."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# The sum is calculated for each occurrence before taking the average over occurrences.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS

# Retain all measured fits in the CSV. Only U and the complete regularizer appear in the plots.
ALL_CONDS = ("U", "M", "MC", "R")
PLOT_CONDS: tuple[str, ...] = ("U", "R")
COND_LABELS: dict[str, str] = {
    "U": "U (unregularized)",
    "R": "R (MMP + P + C)",
}
# Two-color palette matching the leading hues of the SPCI reference figure.
COND_COLORS: dict[str, str] = {
    "U": "#F8766D",
    "R": "#00BFC4",
}

# Pure substituent SMARTS (recursive query excludes the attachment carbon).
ESOL_FRAGMENTS: list[tuple[str, str]] = [
    ("CONH2", "[CX3](=O)[NX3H2]"),
    ("CONH (acyclic)", "[CX3;R0](=O)[NX3H1;R0]"),
    ("CONH (cyclic)", "[CX3;R](=O)[NX3H1;R]"),
    ("NHCONH", "[NX3H1][CX3](=O)[NX3H1]"),
    ("SO2NH2", "[SX4](=O)(=O)[NX3H2]"),
    ("OH (aliphatic)", "[$([OX2H1][CX4])]"),
    ("OH (aromatic)", "[$([OX2H1][a])]"),
    ("NH2 (aromatic)", "[$([NX3H2;R0][a])]"),
    ("OCH3 (aromatic)", "[$([OX2]([CH3])[a])][CH3]"),
    ("N(CH3)2", "[NX3]([CH3])([CH3])"),
    ("CO (ketone)", "[$([CX3](=O)([#6])[#6])]=O"),
    ("COO (ester)", "[$([CX3](=O)([#6])[OX2][#6])](=O)[$([OX2][#6])]"),
    ("C#N (nitrile)", "[CX2]#[NX1]"),
    ("pyridine", "n1ccccc1"),
    ("NO2 (aromatic)", "[$([NX3](=O)(=O)[a]),$([NX3+](=O)([O-])[a])](=O)[O,O-]"),
    ("CH3 (aromatic)", "[$([CH3][a])]"),
    ("Et (ethyl)", "[CH3][$([CH2;!$(C=O);!$(C[N,O,S])])]"),
    ("tBu (tert-butyl)", "[CX4]([CH3])([CH3])[CH3]"),
    ("F (aliphatic)", "[$([FX1][CX4])]"),
    ("F (aromatic)", "[$([FX1][a])]"),
    ("CF3", "[CX4](F)(F)F"),
    ("Cl (aliphatic)", "[$([ClX1][CX4])]"),
    ("Cl (aromatic)", "[$([ClX1][a])]"),
    ("Br (aliphatic)", "[$([BrX1][CX4])]"),
    ("Br (aromatic)", "[$([BrX1][a])]"),
    ("I", "[IX1]"),
    ("phenyl (unsubst)", "[cH1]1[cH1][cH1][cH1][cH1][c]1"),
    ("naphthyl", "c1ccc2ccccc2c1"),
]

# Classic Ames toxicophores (Kazius et al., 2005), detoxifying groups
# (Polishchuk et al., 2013), and common reference substituents.
AMES_FRAGMENTS: list[tuple[str, str]] = [
    ("NO2 (aromatic)", "[$([NX3](=O)(=O)[a]),$([NX3+](=O)([O-])[a])](=O)[O,O-]"),
    ("NO2 (aliphatic)", "[$([NX3](=O)(=O)[CX4]),$([NX3+](=O)([O-])[CX4])](=O)[O,O-]"),
    ("NH2 (aromatic)", "[$([NX3H2;R0][a])]"),
    ("NH-OH (aromatic)", "[$([NX3H1]([OX2H1])[a])][OX2H1]"),
    ("N=O (nitroso)", "[$([NX2](=O)[#6])]=O"),
    ("N-N=O (nitrosamine)", "[NX3][NX2]=O"),
    ("N=N (aromatic azo)", "[$([NX2]([a])=[NX2][a])]=[$([NX2]([a])=[NX2][a])]"),
    ("N-N (hydrazine)", "[NX3][NX3]"),
    ("epoxide", "[OX2r3]1[CX4r3][CX4r3]1"),
    ("aziridine", "[NX3r3]1[CX4r3][CX4r3]1"),
    ("Cl/Br/I (aliphatic)", "[$([Cl,Br,I][CX4;!$(C(F)(F)F)])]"),
    ("CO-Hal", "[CX3](=O)[F,Cl,Br,I]"),
    ("Michael (C=C-C=O)", "[CX3]=[CX3][CX3](=O)"),
    ("SO3H / SO3-", "[SX4](=O)(=O)[OX2H1,OX1-]"),
    ("COOH", "[CX3](=O)[OX2H1,OX1-]"),
    ("CF3", "[CX4](F)(F)F"),
    ("OH (aromatic)", "[$([OX2H1][a])]"),
    ("OH (aliphatic)", "[$([OX2H1][CX4])]"),
    ("OCH3 (aromatic)", "[$([OX2]([CH3])[a])][CH3]"),
    ("CONH2", "[CX3](=O)[NX3H2]"),
    ("C#N (nitrile)", "[CX2]#[NX1]"),
    ("F (aromatic)", "[$([FX1][a])]"),
    ("Cl (aromatic)", "[$([ClX1][a])]"),
    ("Br (aromatic)", "[$([BrX1][a])]"),
    ("CH3 (aromatic)", "[$([CH3][a])]"),
    ("phenyl (unsubst)", "[cH1]1[cH1][cH1][cH1][cH1][c]1"),
    ("pyridine", "n1ccccc1"),
    ("quinoline", "c1ccc2ncccc2c1"),
    ("biphenyl", "c1ccc(-c2ccccc2)cc1"),
    ("phenanthrene core", "c1ccc2c(c1)ccc3ccccc23"),
]


def load_oof_data(locations):
    """Pair each training-pool molecule with the one model that withheld it during fitting."""
    mols, atom_map, target_map = {}, {}, {}
    keys = ["source_row_index", "smiles_atom_index"]
    for fold in range(5):
        columns = []
        for model in ALL_CONDS:
            folder = locations[model] / f"fold_{fold}"
            ac = pd.read_csv(folder / "atoms.csv.gz")
            ac = ac.loc[ac.split == "validation"].set_index(keys).sort_index()
            if model == "U":
                order = ac[["atomic_number", "smiles"]]
                pred = pd.read_csv(folder / "predictions.csv.gz")
                for row in pred.loc[pred.split == "validation"].itertuples():
                    i = row.source_row_index
                    if i in mols:
                        raise ValueError("A molecule was assigned to two validation folds")
                    mols[i] = Chem.MolFromSmiles(row.smiles)
                    target_map[i] = row.target_raw
            else:
                pd.testing.assert_frame_equal(order, ac[["atomic_number", "smiles"]])
            columns.append(ac.atom_contribution_raw.rename(model))
        for i, table in pd.concat(columns, axis=1).groupby(level=0):
            indices = table.index.get_level_values("smiles_atom_index")
            if not np.array_equal(indices, np.arange(mols[i].GetNumAtoms())):
                raise ValueError("Expected exactly one contribution per SMILES atom")
            atom_map[i] = table.to_numpy()
    return mols, atom_map, target_map


BRICS_CHEMICAL_NAMES: dict[str, str] = {
    "[16*]c1ccc(Cl)c(Cl)c1": "3,4-dichlorophenyl",
    "[16*]c1ccc(Cl)cc1": "4-chlorophenyl",
    "[16*]c1ccc([16*])cc1": "1,4-phenylene",
    "[16*]c1cccc([16*])c1": "1,3-phenylene",
    "[16*]c1ccccc1[16*]": "1,2-phenylene",
    "[16*]c1ccccc1": "phenyl",
    "[16*]c1ccc([N+](=O)[O-])cc1": "4-nitrophenyl",
    "[4*]CCCC": "n-butyl",
    "[4*]CCC": "n-propyl",
    "[4*]C(C)C": "isopropyl (heteroatom)",
    "[8*]C(C)C": "isopropyl (Ar/ring)",
    "[8*]C(F)(F)F": "trifluoromethyl",
    "[4*]CC": "ethyl (heteroatom)",
    "[8*]CC": "ethyl (Ar/ring)",
    "[4*]CC[4*]": "ethylene (-CH2CH2-)",
    "[4*]CCO": "2-hydroxyethyl",
    "[4*]CCCl": "2-chloroethyl",
    "[8*]CCl": "chloromethyl (Ar-CH2Cl)",
    "[4*]C[8*]": "methylene (Ar-CH2-X)",
    "[8*]C[8*]": "methylene (Ar-CH2-Ar)",
    "[8*]CO": "hydroxymethyl (-CH2OH)",
    "[7*]=CC": "ethylidene (=CHCH3)",
    "[3*]O[3*]": "ether -O- linker",
    "[3*]OC": "methoxy (-OCH3)",
    "[5*]N[5*]": "NH linker",
    "[5*]N([5*])[5*]": "tert-N linker",
    "[5*]NC": "methylamino (-NHMe)",
    "[5*]N(C)C": "dimethylamino (-NMe2)",
    "[11*]S[11*]": "thioether -S- linker",
    "[1*]C([6*])=O": "C=O (Ar/C-linked)",
    "[1*]C([1*])=O": "C=O (urea/carbamate)",
    "[1*]C(C)=O": "acetyl (O/N-linked)",
    "[6*]C(C)=O": "acetyl (Ar/C-linked)",
    "[6*]C(=O)O": "carboxyl (-COOH)",
    "[6*]C(=O)CO": "2-hydroxyacetyl",
    "[13*]C1CO1": "epoxide (oxirane)",
    "[15*]C1([15*])C(=O)NC(=O)NC1=O": "barbiturate ring",
}


@dataclass
class _FragmentBucket:
    mols: set[int] = field(default_factory=set)
    sums: list[np.ndarray] = field(default_factory=list)
    means: list[np.ndarray] = field(default_factory=list)
    targets: list[float] = field(default_factory=list)
    n_atoms: int = 0


def decompose_brics(mol: Chem.Mol) -> list[tuple[str, tuple[int, ...]]]:
    """Return canonical BRICS fragment SMILES and original heavy-atom index tuples."""
    # NOTE: CONTRACT uses single-pass BreakBRICSBonds (not recursive BRICSDecompose)
    #       so every original heavy atom appears in exactly one fragment.
    work = Chem.Mol(mol)
    for atom in work.GetAtoms():
        atom.SetIntProp("orig_idx", atom.GetIdx())
    broken = BRICS.BreakBRICSBonds(work)
    frag_mols = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=False)

    parts: list[tuple[str, tuple[int, ...]]] = []
    seen_atoms: list[int] = []
    for fm in frag_mols:
        orig_atoms = tuple(
            sorted(a.GetIntProp("orig_idx") for a in fm.GetAtoms() if a.GetAtomicNum() > 0)
        )
        seen_atoms.extend(orig_atoms)
        parts.append((Chem.MolToSmiles(fm, canonical=True), orig_atoms))

    if sorted(seen_atoms) != list(range(mol.GetNumAtoms())):
        raise ValueError("BRICS fragmentation did not produce a complete disjoint atom partition.")
    return parts


def aggregate_brics_fragments(
    mols: dict[int, Chem.Mol],
    atom_map: dict[int, np.ndarray],
    target_map: dict[int, float],
) -> tuple[pd.DataFrame, int, int]:
    """Aggregate raw atom contributions over all cut-molecule BRICS fragments."""
    # NOTE: CONTRACT in=mols, atom_map [n_atoms, len(ALL_CONDS)], target_map keyed identically
    #       out=(DataFrame sorted ascending by sum_U, n_cut, n_uncut)
    buckets: dict[str, _FragmentBucket] = defaultdict(_FragmentBucket)
    n_cut = 0
    n_uncut = 0

    for idx, mol in mols.items():
        parts = decompose_brics(mol)
        if len(parts) <= 1:
            n_uncut += 1
            continue
        n_cut += 1
        arr = atom_map[idx]
        target = target_map[idx]
        for smi, orig_atoms in parts:
            sub = arr[list(orig_atoms)]
            bucket = buckets[smi]
            bucket.mols.add(idx)
            bucket.sums.append(sub.sum(axis=0))
            bucket.means.append(sub.mean(axis=0))
            bucket.targets.append(target)
            bucket.n_atoms = len(orig_atoms)

    records = []
    for smi, bucket in buckets.items():
        sum_arr = np.vstack(bucket.sums)
        mean_arr = np.vstack(bucket.means)
        n_occ = sum_arr.shape[0]
        rec: dict[str, object] = {
            "fragment": smi,
            "chemical_name": BRICS_CHEMICAL_NAMES.get(smi, ""),
            "n_atoms": bucket.n_atoms,
            "n_mol": len(bucket.mols),
            "n_occ": n_occ,
            "y_mean": float(np.mean(bucket.targets)),
        }
        for j, c in enumerate(ALL_CONDS):
            rec[f"sum_{c}"] = float(sum_arr[:, j].mean())
            rec[f"sum_sd_{c}"] = float(sum_arr[:, j].std(ddof=1)) if n_occ > 1 else 0.0
            rec[f"mean_{c}"] = float(mean_arr[:, j].mean())
        records.append(rec)

    if not records:
        raise ValueError("No BRICS-cut molecules were found.")
    return pd.DataFrame(records).sort_values("sum_U").reset_index(drop=True), n_cut, n_uncut


def aggregate_fragments(
    fragments: list[tuple[str, str]],
    mols: dict[int, Chem.Mol],
    atom_map: dict[int, np.ndarray],
    target_map: dict[int, float],
    min_molecules: int,
) -> pd.DataFrame:
    """Compute per-occurrence sum and per-atom mean across matched SMARTS sites."""
    # NOTE: CONTRACT in=mols, atom_map [n_atoms, len(ALL_CONDS)], target_map keyed identically
    #       out=DataFrame sorted ascending by sum_U (rows with n_mol >= min_molecules)
    records = []
    for name, smarts in fragments:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            raise ValueError(f"Invalid SMARTS for {name}: {smarts}")
        mol_ids: set[int] = set()
        occ_sums: list[np.ndarray] = []
        occ_means: list[np.ndarray] = []
        occ_targets: list[float] = []
        n_atoms = 0

        for idx, mol in mols.items():
            matches = mol.GetSubstructMatches(pattern)
            if not matches:
                continue
            mol_ids.add(idx)
            arr = atom_map[idx]
            for match in matches:
                n_atoms = len(match)
                sub = arr[list(match)]
                occ_sums.append(sub.sum(axis=0))
                occ_means.append(sub.mean(axis=0))
                occ_targets.append(target_map[idx])

        n_mol = len(mol_ids)
        n_occ = len(occ_sums)
        if n_mol < min_molecules:
            continue

        sum_arr = np.vstack(occ_sums)
        mean_arr = np.vstack(occ_means)
        rec: dict[str, object] = {
            "fragment": name,
            "smarts": smarts,
            "n_atoms": n_atoms,
            "n_mol": n_mol,
            "n_occ": n_occ,
            "y_mean": float(np.mean(occ_targets)),
        }
        for j, c in enumerate(ALL_CONDS):
            rec[f"sum_{c}"] = float(sum_arr[:, j].mean())
            rec[f"sum_sd_{c}"] = float(sum_arr[:, j].std(ddof=1)) if n_occ > 1 else 0.0
            rec[f"mean_{c}"] = float(mean_arr[:, j].mean())
        records.append(rec)

    if not records:
        raise ValueError("No fragments met the minimum molecule threshold.")
    return pd.DataFrame(records).sort_values("sum_U").reset_index(drop=True)


def plot_spci_bars(
    df: pd.DataFrame,
    out_path: Path,
    ylabel: str,
    title: str,
    exclude_fragments: tuple[str, ...] = (),
) -> None:
    """Render an SPCI-style grouped vertical bar chart sorted by condition U."""
    # NOTE: CONTRACT in=df containing columns fragment, n_mol, n_occ, sum_{c} for c in PLOT_CONDS
    plot_df = df[~df["fragment"].isin(exclude_fragments)].reset_index(drop=True)
    n_frag = len(plot_df)
    n_cond = len(PLOT_CONDS)
    x = np.arange(n_frag, dtype=float)
    bar_width = (0.72) / n_cond

    # Scale canvas width with fragment count so rotated labels do not overlap.
    fig_w = max(12.5, n_frag * 0.48 + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, 6.2), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i in range(n_frag - 1):
        ax.axvline(i + 0.5, color="#c0c0c0", linewidth=0.9, zorder=1)
    ax.axhline(0.0, color="#666666", linewidth=0.9, zorder=2)

    for j, c in enumerate(PLOT_CONDS):
        x_offset = (j - (n_cond - 1) / 2.0) * bar_width
        ax.bar(
            x + x_offset,
            plot_df[f"sum_{c}"].to_numpy(),
            width=bar_width * 0.96,
            color=COND_COLORS[c],
            edgecolor="none",
            label=COND_LABELS[c],
            zorder=3,
        )

    labels = [f"{r.fragment} (M = {r.n_mol}, N = {r.n_occ})" for r in plot_df.itertuples()]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=52, ha="right", rotation_mode="anchor", fontsize=8.8)
    ax.set_xlim(-0.55, n_frag - 0.45)
    ax.set_ylabel(ylabel, fontsize=11.5, fontweight="medium")
    ax.set_xlabel("Fragments / Substituents", fontsize=11.5, fontweight="medium", labelpad=6)
    ax.yaxis.grid(True, linestyle=":", color="#cfcfcf", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Thick black L-shaped left and bottom spines matching the reference figure.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.tick_params(axis="x", length=3)

    ax.legend(
        title="Model condition:",
        title_fontsize=9.5,
        fontsize=9.2,
        ncol=n_cond,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        handlelength=1.1,
        handletextpad=0.45,
        columnspacing=1.2,
    )
    fig.suptitle(title, fontsize=12.0, fontweight="semibold", y=0.985)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)
