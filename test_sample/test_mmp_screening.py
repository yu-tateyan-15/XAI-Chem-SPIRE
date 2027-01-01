"""Early screening must preserve every selected record, including the pair ID."""

from array import array
from unittest import TestCase

# Compare all candidate endpoint records with both coverage denominators.
import numpy as np

# Exercise selection before and after early screening.
from test_sample.mmp_coverage import coverage_by_split
from xai_chem import mmp


class ScreenedPairsTest(TestCase):
    def test_identical_selected_records(self):
        # Include ties and both cut types. Early filtering must preserve the final representative.
        smiles = [
            "Cc1ccccc1", "Fc1ccccc1", "Clc1ccccc1", "Oc1ccccc1",
            "c1ccccc1CCc1ccccc1", "c1ccccc1CNc1ccccc1", "c1ccccc1CCOc1ccccc1",
            "C[C@H](O)Cc1ccccc1", "C[C@@H](O)Cc1ccccc1",
        ]
        targets = [0., .1, .09, .5, 0., 1., .1, 0., 1.]
        rows = [dict(index=i, cid=f"mol{i}", Smiles=s, pIC50=y, document_chembl_ids="set")
                for i, (s, y) in enumerate(zip(smiles, targets), start=1)]
        meta = [dict(molecule_id=i, file=f"graph_{i:03d}.pt") for i in range(1, len(rows)+1)]
        entries, _ = mmp.build_dataset_entries(rows, meta, morgan_radius=2, morgan_nbits=2048)
        options = dict(pattern=mmp.DEFAULT_RDMMPA_PATTERN, min_cuts=1, max_cuts=2,
                       max_cut_bonds=20, min_core_atoms=3)
        raw, *_ = mmp.build_mmp_pairs(entries, **options)
        for settings in ({}, {"min_abs_delta_pic50": .5}, {"min_double_cut_core_fraction": .9},
                         {"min_fingerprint_similarity": .55}, {"max_double_cut_diff_total_count": 4}):
            cfg = mmp.MMPSubsetConfig(primary_mmp_class="single_cut,double_cut", **settings)
            buffer = array("I")
            screened, _, _, stats = mmp.build_mmp_pairs(
                entries, prefilter=cfg, raw_indices=buffer, **options
            )
            # All records precede the early screen, including discarded two-cut matches.
            indices = np.frombuffer(buffer, dtype=np.uint32).reshape(-1, 3)
            np.testing.assert_array_equal(indices, [[r["i_id"], r["j_id"], r["cut_count"]] for r in raw])
            self.assertEqual(stats["pairs_before_screening"], len(raw))
            self.assertLess(len(screened), len(raw))
            expected, *_ = mmp.select_pair_records(raw, cfg)
            selected, *_ = mmp.select_pair_records(screened, cfg)
            self.assertEqual(expected, selected)
            if not settings:
                self.assertEqual({r["cut_count"] for r in selected}, {1, 2})
                self.assertIn((0, 1), [(r["i_id"], r["j_id"]) for r in selected])

    def test_shared_documents_do_not_duplicate_a_candidate(self):
        # Both structures were reported together in two documents.
        rows = [dict(index=i, cid=f"mol{i}", Smiles=s, pIC50=y, document_chembl_ids="a|b")
                for i, (s, y) in enumerate([("Cc1ccccc1", 0.), ("Fc1ccccc1", 1.)], start=1)]
        meta = [dict(molecule_id=i, file=f"graph_{i:03d}.pt") for i in (1, 2)]
        entries, _ = mmp.build_dataset_entries(rows, meta, morgan_radius=2, morgan_nbits=2048)
        raw = array("I")
        selected, _, _, stats = mmp.build_mmp_pairs(
            entries, pattern=mmp.DEFAULT_RDMMPA_PATTERN, min_cuts=1, max_cuts=1,
            max_cut_bonds=20, min_core_atoms=3, prefilter=mmp.MMPSubsetConfig(), raw_indices=raw,
        )
        self.assertEqual(list(raw), [0,1,1])
        self.assertEqual(stats["drop_duplicate_pair_record"], 1)
        self.assertEqual(len(selected), 1)

    def test_coverage_counts_distinct_molecules_within_split(self):
        # Two different cuts describe the first pair. The last record touches a test row.
        raw = np.array([[0,1,1],[0,1,2],[1,2,2],[0,3,1],[3,4,1],[0,5,2]],dtype=np.uint32)
        selected = raw[[0,3,4]]
        folds = np.array([1,2,3,0,0,-1])
        counts = coverage_by_split(raw, selected, folds, [0]).set_index(["partition","stage"])
        dev = counts.loc[("development","all"), :]
        self.assertEqual((dev.total,dev.single_cut,dev.double_cut,dev.distinct_pairs), (5,3,2,4))
        self.assertEqual((dev.covered,dev.molecules,dev.coverage), (5,5,1.))
        train = counts.loc[("train","filtered"), :]
        self.assertEqual((train.total,train.covered,train.molecules,train.coverage), (1,2,3,2/3))
        self.assertEqual(counts.loc[("validation","filtered"),"total"], 1)

    def test_empty_fold_pair_set_has_zero_coverage(self):
        # Both molecules have partners outside the validation subset only.
        pairs = np.array([[0,2,2],[1,3,1]])
        report = coverage_by_split(pairs, pairs, np.array([0,0,1,1]), [0])
        self.assertTrue(report.loc[report.partition.eq("validation"),"coverage"].eq(0).all())
