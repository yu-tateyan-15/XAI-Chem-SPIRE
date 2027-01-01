"""Early screening must preserve every selected record, including the pair ID."""

from unittest import TestCase

# Exercise selection before and after early screening.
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
            screened, _, _, stats = mmp.build_mmp_pairs(entries, prefilter=cfg, **options)
            self.assertEqual(stats["pairs_before_screening"], len(raw))
            self.assertLess(len(screened), len(raw))
            expected, *_ = mmp.select_pair_records(raw, cfg)
            selected, *_ = mmp.select_pair_records(screened, cfg)
            self.assertEqual(expected, selected)
            if not settings:
                self.assertEqual({r["cut_count"] for r in selected}, {1, 2})
                self.assertIn((0, 1), [(r["i_id"], r["j_id"]) for r in selected])
