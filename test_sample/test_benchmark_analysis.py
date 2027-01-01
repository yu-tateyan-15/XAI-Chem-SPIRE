"""Keep the statistical unit explicit for each benchmark result."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

# Use tiny held-out tables with known additive reference values.
import pandas as pd

from test_sample import benchmark_analysis as analysis
from test_sample.benchmark_time import cost, fit_costs


class BenchmarkResults(TestCase):
    def test_oof_and_repeated_test_molecules(self):
        pred = pd.DataFrame(dict(model=["U", "U"], source_row_index=[8, 9],
                                 target_raw=[0., 1.], prediction_raw=[0., .5]))
        values = analysis.aggregate_molecules(pred, "esol", "validation").loc["U"]
        self.assertEqual(values["molecules"], 2)
        self.assertEqual(values["MAE"], .25)
        self.assertEqual(values["R²"], .5)
        repeated = pd.concat([pred.assign(prediction_raw=[0., .5 * k]) for k in range(5)])
        scores = analysis.aggregate_molecules(repeated, "ames", "test").loc["U"]
        self.assertEqual(scores["molecules"], 2)
        self.assertEqual(scores["MAE"], 0)
        self.assertEqual(scores["AUROC"], 1)
        with self.assertRaises(ValueError):
            analysis.aggregate_molecules(repeated, "ames", "validation")

    def test_signed_atom_reference_and_substituent_direction(self):
        pred = pd.DataFrame(dict(source_row_index=[1, 3], cid=["A", "B"]))
        atoms = pd.DataFrame(dict(source_row_index=[3, 3, 1, 1], smiles_atom_index=[1, 0, 0, 1],
                                  atom_contribution_raw=[-.8, -.1, .1, .8]))
        reference = pd.Series({"A": [0, 1], "B": [0, -1]})
        pairs = pd.DataFrame([dict(i_id=1, j_id=3, diff_i_json="[1]", diff_j_json="[1]",
                                   variable_attribution_gap_raw=1.6)])
        scores = analysis.reference_scores(atoms, pred, reference, "N_minus_O", pairs)
        self.assertEqual(scores["Top-n"], 1.)
        self.assertEqual(scores["Bottom-n"], 1.)
        self.assertAlmostEqual(scores["Atom MAE"], .15)
        self.assertAlmostEqual(scores["Atom MAE lower bound"], .05)
        self.assertAlmostEqual(scores["Substituent gap MAE"], .4)

    def test_wisp_test_scale_does_not_include_test_atoms(self):
        pred = pd.DataFrame(dict(source_row_index=[1, 3], split="test", target_raw=[2., -2.],
                                 prediction_raw=[4., -4.]))
        atoms = pd.DataFrame(dict(source_row_index=[1, 1, 3, 3, 4, 5],
                                  smiles_atom_index=[0, 1, 0, 1, 0, 0],
                                  split=["test"] * 4 + ["train", "validation"],
                                  atom_contribution_raw=[1., 3., -1., -3., 2., -2.]))
        pairs = pd.DataFrame([dict(pair_id=1, i_id=1, j_id=3, dy=4., diff_i_json="[1]",
                                   diff_j_json="[1]", core_i_json="[0]", core_j_json="[0]",
                                   attachment_i_json="[0]", attachment_j_json="[0]")])
        table, sd = analysis.pair_results(pairs, pred, atoms, "test")
        self.assertEqual(sd, 2.)
        self.assertEqual(table.variable_attribution_gap.iat[0], 3.)
        self.assertEqual(table.whole_attribution_gap.iat[0], 4.)
        self.assertEqual(table.additivity_gap_raw.iat[0], 0.)

    def test_total_and_mean_are_device_specific(self):
        self.assertEqual(cost("Mac CPU", "Descriptors", 3200, 20, "molecule")["Mean per unit (s)"], 160)
        with TemporaryDirectory() as name:
            study = Path(name)
            pd.DataFrame(dict(device=["Mac CPU"] * 3 + ["Colab GPU"] * 2,
                              fit_seconds=[1, 2, 3, 2, 6])).to_csv(study / "scores.csv", index=False)
            rows = pd.DataFrame(fit_costs({"U": study}, analysis.MODEL_LABELS)).set_index("Device")
        self.assertEqual(rows.loc["Mac CPU", "Total (s)"], 6.)
        self.assertEqual(rows.loc["Colab GPU", "Mean per unit (s)"], 4.)

    def test_constant_atom_vector_has_no_rank_correlation(self):
        with TemporaryDirectory() as name:
            study = Path(name)
            for fold in range(5):
                folder = study / f"fold_{fold}"
                folder.mkdir()
                pd.DataFrame(dict(source_row_index=[1, 1, 1], smiles_atom_index=[0, 1, 2],
                                  split="test", atom_contribution_raw=[0, 1, 2] if fold else [0, 0, 0])).to_csv(folder / "atoms.csv.gz", index=False)
            ranks = analysis.test_rank_stability(study)
        self.assertEqual(ranks.comparisons.iat[0], 6)
        self.assertAlmostEqual(ranks.mean_rho.iat[0], 1.)
