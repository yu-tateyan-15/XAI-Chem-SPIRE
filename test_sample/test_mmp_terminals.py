"""Exercise double cuts through the public builder and training validator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

# Construct small molecules with known attachment orders.
import pandas as pd
from rdkit import Chem

# Check generated mappings independently of the selection code.
from xai_chem import mmp, mmp_loss


class TerminalMappingTest(TestCase):
    def check_mapping(self, smiles, core):
        rows = [
            dict(index=i, cid=f"mol{i}", Smiles=s, pIC50=float(i), document_chembl_ids="set")
            for i, s in enumerate(smiles, start=1)
        ]
        meta = [dict(molecule_id=i, file=f"graph_{i:03d}.pt") for i in (1, 2)]
        entries, _ = mmp.build_dataset_entries(rows, meta, morgan_radius=2, morgan_nbits=2048)
        pairs, *_ = mmp.build_mmp_pairs(entries, pattern=mmp.DEFAULT_RDMMPA_PATTERN,
                                       min_cuts=1, max_cuts=2, max_cut_bonds=20, min_core_atoms=3)
        selected, *_ = mmp.select_pair_records(
            pairs, mmp.MMPSubsetConfig(primary_mmp_class="single_cut,double_cut")
        )
        self.assertEqual([p["core_smiles"] for p in selected], [core])
        row = selected[0]
        fixed, _ = mmp._correct_records([row], dataset_rows=rows, graph_meta=meta)
        repeated, _ = mmp._correct_records(fixed, dataset_rows=rows, graph_meta=meta)
        self.assertEqual(fixed, repeated)
        for field in ("pair_id", "core_i", "core_j", "diff_i", "diff_j", "dy", "fp_similarity"):
            self.assertEqual(row[field], fixed[0][field])
        for side in ("i", "j"):
            key = f"cut_bond_indices_{side}"
            self.assertCountEqual(row[key], fixed[0][key])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "mapped.csv"
            mmp.save_pair_table_csv(path, fixed)
            records = mmp_loss.load_mmp_pair_records(path)
            # The in-memory training path and explicit file reader must agree atom by atom.
            table = pd.read_csv(path)
            self.assertEqual(mmp_loss.pair_records_from_table(table), records)
            sources = mmp_loss.load_mmp_atom_mapping_sources(
                table, records, expected_mapping_method=mmp.CORE_MAPPING_METHOD
            )
            report = mmp_loss.validate_mmp_source_chemistry(records, sources)
        self.assertEqual(report["validated_source_pair_count"], 1)

    def test_fragment_traversal_matches_rdkit_atom_order(self):
        # Check canonical order including attachment dummies and a stereocentre.
        for smiles, cuts in (("c1ccccc1OCC", [5]), ("CCO[C@@H](F)CCCl", [1, 5])):
            fragments = Chem.FragmentOnBonds(Chem.MolFromSmiles(smiles), cuts)
            for atoms in Chem.GetMolFrags(fragments):
                _, order = mmp._component_smiles_and_atom_order(fragments, atoms)
                self.assertEqual(order, json.loads(fragments.GetProp("_smilesAtomOutputOrder")))
                self.assertCountEqual(order, atoms)

    def test_graph_identity_is_not_inferred_from_a_filename(self):
        row = dict(index=7, cid="one", Smiles="CO", pIC50=1., document_chembl_ids="series")
        filename = "graph_007.pt"
        options = dict(morgan_radius=2, morgan_nbits=2048)
        a, _ = mmp.build_dataset_entries([row], [dict(molecule_id=7, file=filename)], **options)
        b, _ = mmp.build_dataset_entries([row], [dict(molecule_id=7, filename=filename)], **options)
        self.assertEqual(a[0]["graph_file"], b[0]["graph_file"])
        with self.assertRaisesRegex(KeyError, "molecule_id"):
            mmp.build_dataset_entries([row], [dict(file=filename)], **options)
        with self.assertRaisesRegex(ValueError, "graph filename"):
            mmp.build_dataset_entries(
                [row], [dict(molecule_id=7, file=filename, filename="graph_008.pt")], **options
            )

    def test_single_cut(self):
        self.check_mapping(("Cc1ccccc1", "Oc1ccccc1"), "[1*]c1ccccc1")

    def test_two_different_terminals(self):
        self.check_mapping(("c1ccccc1CCc1ccncc1", "c1ccccc1CNc1ccncc1"),
                           "[1*]c1ccccc1.[2*]c1ccncc1")

    def test_reverse_endpoints(self):
        self.check_mapping(("c1ccccc1CNc1ccccc1", "c1ccccc1CCc1ccccc1"),
                           "[1*]c1ccccc1.[2*]c1ccccc1")

    def test_two_phenyl_groups(self):
        self.check_mapping(("c1ccc(COCC2OOC(COCc3ccccc3)C3OC23)cc1",
                            "N=c1c2cnn(-c3ccccc3)c2[nH]c(=O)n1-c1ccccc1"),
                           "[1*]c1ccccc1.[2*]c1ccccc1")

    def test_two_nitro_groups(self):
        self.check_mapping(("Cc1c([N+](=O)[O-])cc([N+](=O)[O-])cc1[N+](=O)[O-]",
                            "O=[N+]([O-])c1ccc([N+](=O)[O-])cc1"),
                           "[1*][N+](=O)[O-].[2*][N+](=O)[O-]")

    def test_stereospecific_ring(self):
        self.check_mapping(("Oc1ccc([C@H]2CC[C@H](CC(=O)O)CC2)cc1",
                            "O=C(O)C[C@H]1CC[C@H](CCC)CC1"),
                           "[1*][C@H]1CC[C@H](CC(=O)O)CC1")

    def test_match_limit_counts_only_the_declared_partition(self):
        # Many positions match the query, but only one corresponds to this cut.
        molecule = Chem.MolFromSmiles("CCCCCCCC")
        _, query, core, dummy = mmp_loss._common_core_queries("[1*]CCC", pair_id=1)
        self.assertGreater(len(molecule.GetSubstructMatches(query, uniquify=False)), 3)
        with patch.object(mmp_loss, "_MAX_SUBSTRUCTURE_MATCHES", 3):
            match, count = mmp_loss._canonical_valid_match(
                molecule, query, core_query_indices=core, dummy_indices=dummy,
                declared_core=frozenset({0, 1, 2}), declared_attachment=frozenset({3}),
                pair_id=1, endpoint="i",
            )
        self.assertEqual((match, count), ((3, 2, 1, 0), 1))

    def test_two_attachment_orders_share_one_labelled_mapping(self):
        # Swapping the ends doubles the wildcard hits but leaves one labelled core orbit.
        molecule = Chem.MolFromSmiles("CCCCCC")
        labelled, query, core, dummy = mmp_loss._common_core_queries("[1*]CC.[2*]CC", pair_id=1)
        self.assertEqual(len(labelled.GetSubstructMatches(labelled, uniquify=False)), 1)
        with patch.object(mmp_loss, "_MAX_SUBSTRUCTURE_MATCHES", 2):
            match, count = mmp_loss._canonical_valid_match(
                molecule, query, core_query_indices=core, dummy_indices=dummy,
                declared_core=frozenset({0, 1, 4, 5}), declared_attachment=frozenset({2, 3}),
                pair_id=1, endpoint="i",
            )
        self.assertEqual(count, 2)
        self.assertCountEqual((match[j] for j in dummy), [2, 3])

    def test_limit_still_rejects_a_truncated_orbit(self):
        # Exchanging the three methyl groups gives six valid mappings at a single site.
        molecule = Chem.MolFromSmiles("OC(C)(C)C")
        _, query, core, dummy = mmp_loss._common_core_queries("[1*]C(C)(C)C", pair_id=1)
        with patch.object(mmp_loss, "_MAX_SUBSTRUCTURE_MATCHES", 3):
            with self.assertRaisesRegex(ValueError, "cap"):
                mmp_loss._canonical_valid_match(
                    molecule, query, core_query_indices=core, dummy_indices=dummy,
                    declared_core=frozenset({1, 2, 3, 4}), declared_attachment=frozenset({0}),
                    pair_id=1, endpoint="i",
                )
