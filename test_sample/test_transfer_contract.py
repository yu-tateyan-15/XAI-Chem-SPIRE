"""Regression tests for graph identity, training-only scaling and fragment gradients."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

# Test figures, records and gradients with small deterministic inputs.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdDepictor

# Exercise the public training, mapping and reconstruction interfaces together.
from test_sample.benchmark_folds import stage_a_grid
from test_sample import stage_b
from test_sample.pair_metrics import wisp_metrics
from xai_chem.depiction import compute_white_crop_box, plot_molecule_grid
from xai_chem.plotting import plot_prediction_loss_curves
from xai_chem.reconstruction import fit_pair, load_teacher_atom_contributions
from xai_chem import brics, chemistry, graphs, mmp, results, training
from xai_chem.config import TrainingConfig
from xai_chem.dataset import DataConfig
from xai_chem.representations import load_molecule_inputs_with_provenance
from xai_chem.fragment_loss import FragmentFrequencySpec, FragmentOccurrence, compute_fragment_frequency_loss
from xai_chem.io import load_pyg_data
from xai_chem.scaling import fit_label_scaler


class AtomContributionTest(TestCase):
    def test_graph_round_trip(self):
        # Dropping only one directed edge must invalidate an otherwise matching molecule.
        with TemporaryDirectory() as folder:
            dataset = Path(folder) / "dataset.csv"
            frame = pd.DataFrame({"index": [1], "cid": ["one"], "Smiles": ["CCO"], "pIC50": [5.0]})
            frame.to_csv(dataset, index=False)
            root = Path(folder) / "graphs"
            graphs.build_graphs(dataset, root)
            items = brics.load_graph_fragment_inputs(dataset, root)
            self.assertEqual(items[0].smiles_to_graph_atom_index, (0, 1, 2))
            graph = load_pyg_data(root / "graph_001.pt")
            args = dict(graph_idx=0, sample_id="1", smiles="CCO", graph=graph,
                        smiles_to_graph_atom_index=graph.smiles_to_graph_atom_index)
            mol = chemistry.molecule_input_from_graph(**args)
            self.assertEqual(mol.atomic_numbers.tolist(), [6, 6, 8])
            graph.edge_index = graph.edge_index[:, :-1]
            graph.edge_attr = graph.edge_attr[:-1]
            with self.assertRaisesRegex(ValueError, "connectivity"):
                chemistry.molecule_input_from_graph(**args)

    def test_training_only_target_scale(self):
        # The third response is held out. Neither coefficient may depend on it.
        scaler = fit_label_scaler([1., 5., 1000.], [0, 1], mode="standard")
        self.assertEqual((scaler.beta, scaler.alpha), (3., 2.))
        self.assertEqual(scaler.inverse_transform([-1., 1.]).tolist(), [1., 5.])
        with self.assertRaises(ValueError):
            fit_label_scaler([2., 2., 1000.], [0, 1], mode="standard")

    def test_benchmark_grid_removes_the_positive_term(self):
        # The SGLT2 U file retains an inactive internal weight of one.
        root = Path(".")
        data = DataConfig(root, root, root, root)
        u = TrainingConfig(data, root, root, "cpu", mmp_weight=0., fragment_frequency_weight=0.)
        candidates = stage_a_grid(u)
        self.assertEqual(len(candidates), 10)
        self.assertEqual({c.fragment_positive_weight for c in candidates}, {0.})
        self.assertEqual(u.fragment_positive_weight, 1.)

    def test_stage_b_cannot_replace_validation_rows(self):
        # Stage B must reject a proposed validation molecule from the training split.
        root = Path(".")
        cfg = TrainingConfig(DataConfig(root, root, root, root), root, root, "cpu")
        reference = dict(epochs=150, mmp_weight=.47, mmp_core_weight=.59,
                         mmp_difference_weight=.41, fragment_frequency_weight=.214,
                         fragment_consistency_weight=.026)

        @dataclass
        class Split:
            config: TrainingConfig
            validation_rows: tuple = (2,)
            device: torch.device = torch.device("cpu")

        with patch.object(training, "_prepare_fold", return_value=Split(cfg)), \
                patch.object(stage_b, "_measure", return_value=(cfg.loss_gradient_scaling, None)) as measure:
            with self.assertRaisesRegex(ValueError, "validation rows"):
                stage_b.prepare_stage_b(cfg, None, (1,), reference)
            measure.assert_not_called()

    def test_ridge_joins_teacher_in_smiles_order(self):
        # Graph order O-C-C and SMILES order C-C-O give different atom keys.
        teacher = pd.DataFrame({
            "source_row_index": [0, 0, 0], "molecule_id": ["mol"] * 3,
            "smiles": ["CCO"] * 3, "split": ["validation"] * 3,
            "graph_atom_index": [0, 1, 2], "smiles_atom_index": [2, 1, 0],
            "atom_contribution_raw": [-0.7, 0.1, 0.3],
        })
        with TemporaryDirectory() as folder:
            path = Path(folder) / "atoms.csv"
            teacher.to_csv(path, index=False)
            scores = load_teacher_atom_contributions(path).sort_values("atom_idx")
            self.assertEqual(scores.atom_contribution.tolist(), [0.3, 0.1, -0.7])
            teacher["graph_atom_index"] = [0, 0, 2]
            teacher.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "graph_atom_index"):
                load_teacher_atom_contributions(path)

    def test_disabled_positive_term_has_no_gradient(self):
        # A nonzero recorded diagnostic must not influence the benchmark objective.
        root = Path(".")
        data = DataConfig(root, root, root, root)
        cfg = TrainingConfig(data, root, root, "cpu", fragment_positive_weight=0.,
                             fragment_consistency_weight=.026, fragment_frequency_weight=.214)
        p, c = torch.tensor(7., requires_grad=True), torch.tensor(.25, requires_grad=True)
        loss = cfg.fragment_frequency_weight * training._scaled_fragment_objective(cfg, p, c)
        dp, dc = torch.autograd.grad(loss, (p, c))
        self.assertEqual(dp.item(), 0.)
        self.assertAlmostEqual(dc.item(), .214 * .026)

    def test_consistency_with_positivity_disabled(self):
        # A repeated motif contributes the population variance of its two occurrence means.
        spec = FragmentFrequencySpec(
            occurrences=(FragmentOccurrence(0, "C", (0, 1)), FragmentOccurrence(1, "C", (1,))),
            frequencies={"C": 1.}, positive_margin=.5, train_graph_count=2,
            min_heavy_atoms=1, min_count=2, min_frequency=.1,
        )
        a = torch.tensor([-.3, .1, .9], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([.4, .2], dtype=torch.float64, requires_grad=True)
        loss = compute_fragment_frequency_loss({0:a, 1:b}, spec, positive_weight=0.)
        means = torch.stack([a[:2].mean(), b[1]])
        expected = 2 * means.var(unbiased=False) / (2 * .5**2 + 1e-12)
        torch.testing.assert_close(loss.total, expected)
        torch.testing.assert_close(torch.autograd.grad(loss.total, (a,b)), torch.autograd.grad(expected, (a,b)))
        with self.assertRaises(KeyError):
            compute_fragment_frequency_loss({0:a}, spec)

    def test_missing_graph_filename_template(self):
        # A missing manifest must not silently redirect reads to three-digit filenames.
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "manifest.json").write_text('{"graphs":[]}')
            with self.assertRaisesRegex(KeyError, "graph_file_template"):
                load_molecule_inputs_with_provenance(path / "dataset.csv", path)

    def test_stereochemistry_and_atom_identity(self):
        # The stereoisomers have identical connectivity but different isomeric SMILES.
        pair = {"smiles_i": "C[C@H](O)F", "smiles_j": "C[C@@H](O)F"}
        annotated = mmp.annotate_connectivity(pair)
        self.assertTrue(annotated["stereo_only_pair"])
        reverse = mmp.annotate_connectivity({"smiles_i": pair["smiles_j"], "smiles_j": pair["smiles_i"]})
        self.assertEqual(mmp.molecule_pair_key(annotated), mmp.molecule_pair_key(reverse))
        with self.assertRaisesRegex(ValueError, "does not match"):
            mmp.annotate_connectivity(dict(pair, canonical_isomeric_smiles_i="CO"))

    def test_incomplete_training_record(self):
        # Missing settings cannot be treated as explicit false or null values.
        path = Path("example")
        settings = TrainingConfig(data=DataConfig(path, path, path, path), mmp_csv=path,
                                  output_dir=path, device="cpu")
        record = results.CompletedFoldResults(path, {}, settings.as_dict(), {}, pd.DataFrame(),
                                              pd.DataFrame(), pd.DataFrame(), path)
        results.assert_completed_result_matches_config(record, settings)
        del record.training_config["backbone_residual"]
        with self.assertRaisesRegex(ValueError, "backbone_residual"):
            results.assert_completed_result_matches_config(record, settings)

    def test_reuse_rejects_other_inputs(self):
        # A valid result must still belong to the requested dataset and preprocessing.
        root = Path("study")
        data = DataConfig(root, root, root, root)
        cfg = TrainingConfig(data, root, root, "cpu")
        result = results.CompletedFoldResults(root, {}, cfg.as_dict(), {}, pd.DataFrame(),
                                              pd.DataFrame(), pd.DataFrame(), root)
        other = Path("elsewhere")
        for change in ({"data": replace(data, target_column="logS")},
                       {"data": replace(data, fold_csv=other)},
                       {"data": replace(data, representation_cache=other)},
                       {"mmp_csv": other}, {"fragment_cache": other}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, next(iter(change))):
                results.assert_completed_result_matches_config(result, replace(cfg, **change))
        results.assert_completed_result_matches_config(result, replace(cfg, output_dir=other))

    def test_unknown_selection_cannot_choose_final_epoch(self):
        root = Path(".")
        with self.assertRaisesRegex(ValueError, "checkpoint_selection"):
            TrainingConfig(DataConfig(root, root, root, root), root, root, "cpu",
                           checkpoint_selection="best_validaton")

    def test_architecture_name_cannot_mislabel_a_fit(self):
        root = Path(".")
        with self.assertRaisesRegex(ValueError, "architecture_contract"):
            TrainingConfig(DataConfig(root, root, root, root), root, root, "cpu",
                           architecture_contract="unknown")

    def test_ridge_retains_the_complete_changed_region(self):
        pair = pd.Series(dict(pair_id=1, context_id="K", molecule_a="A", molecule_b="B"))
        data = pd.DataFrame(dict(context_id="K", molecule_id=["A","A","B","B"],
                                 atom_symbol="C", atom_idx=[0,1,0,1], fixed=1.,
                                 varying=[1.,2.,3.,2.], atom_contribution=[1.,-3.,-.5,-.2]))
        features = ("fixed", "varying")
        fit = fit_pair(pair, data, features=features)
        self.assertAlmostEqual(fit.metrics.iloc[-1].observed_delta, 1.3)
        # Dropping A's second atom would reverse the sign of B minus A.
        for column in ("varying", "atom_contribution"):
            damaged = data.copy()
            damaged.loc[1, column] = float("nan")
            with self.assertRaisesRegex(ValueError, "finite"):
                fit_pair(pair, damaged, features=features)
        self.assertEqual(fit.scaling.set_index("descriptor").at["fixed", "pair_sd"], 0.)
        constant = fit_pair(pair, data.assign(atom_contribution=0.25), features=features)
        self.assertTrue(constant.scaling.target_pair_sd.eq(0.).all())
        self.assertTrue(constant.atoms.prediction.eq(.25).all())

    def test_grid_crops_each_structure_before_placing_captions(self):
        # A long neighbour or caption must not change the size of the benzene drawing.
        ring = Chem.MolFromSmiles("c1ccccc1")
        chain = Chem.MolFromSmiles("C" * 24)
        figure = plot_molecule_grid([ring, ring, ring, chain], ["A", "B", "Longer label", "D"], columns=2)
        self.addCleanup(plt.close, figure)
        first, _, last, _ = figure.axes
        image = first.images[0].get_array()
        np.testing.assert_array_equal(image, last.images[0].get_array())
        self.assertEqual(compute_white_crop_box(image, white_threshold=0.996, pad_px=0),
                         (4, image.shape[0] - 4, 4, image.shape[1] - 4))
        self.assertEqual(len(figure.texts), 4)

    def test_pair_rotation_preserves_atom_coordinates(self):
        molecules = [Chem.MolFromSmiles(s) for s in ("CCO", "CCCCCCCC")]
        for mol in molecules:
            rdDepictor.Compute2DCoords(mol)
            conf = mol.GetConformer()
            for i, (x, y, z) in enumerate(conf.GetPositions()):
                conf.SetAtomPosition(i, (y, -x, z))
        positions = [mol.GetConformer().GetPositions() for mol in molecules]
        figure = plot_molecule_grid(molecules, ["A", "B"], columns=2, highlights=[[2], [6, 7]])
        self.addCleanup(plt.close, figure)
        for mol, original in zip(molecules, positions):
            np.testing.assert_array_equal(mol.GetConformer().GetPositions(), original)
        height, width = figure.axes[1].images[0].get_array().shape[:2]
        self.assertGreater(width, height)

    def test_learning_curve_uses_comparable_epoch_end_predictions(self):
        # The optimization pass uses dropout and changing weights, unlike the epoch-end scores.
        table = pd.DataFrame(dict(epoch=[1, 2], is_best=[True, False],
                                  training_rmse_raw=[.7, .5], validation_rmse_raw=[.6, .8],
                                  optimization_prediction_mse_scaled=[3., 4.], validation_mse_scaled=[.2, .4]))
        result = results.CompletedFoldResults(Path("."), {}, {"validation_fold": 0}, {},
                                              table, pd.DataFrame(), pd.DataFrame(), Path("."))
        figure = plot_prediction_loss_curves(result)
        axis = figure.axes[0]
        self.assertIn("Fold 0", axis.get_title())
        self.assertIn("RMSE", axis.get_ylabel())
        self.assertEqual(axis.lines[0].get_ydata().tolist(), [.7, .5])
        self.assertEqual(axis.lines[2].get_ydata().tolist(), [.6, .8])
        self.assertEqual(list(axis.lines[-1].get_xdata()), [1, 1])
        plt.close(figure)

    def test_constant_class_gap_has_no_observed_correlation(self):
        # All pairs differ by one class. Predicted directions and core spread remain defined.
        pairs = pd.DataFrame(dict(prediction_gap=[-1., 0., 1.], observed_gap=[1., 1., 1.],
                                  variable_attribution_gap=[-2., 0., 2.], whole_attribution_gap=[-1., 0., 1.],
                                  constant_attribution_gap=[1., 0., -1.]))
        summary = wisp_metrics(pairs)
        self.assertTrue(pd.isna(summary["whole_to_observed_pearson_r_squared"]))
        self.assertEqual(summary["variable_to_prediction_direction_accuracy"], 1.)
        self.assertAlmostEqual(summary["variable_to_prediction_pearson_r_squared"], 1.)
        self.assertAlmostEqual(summary["constant_attribution_gap_std"], (2 / 3)**.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            wisp_metrics(pairs.assign(prediction_gap=[float("nan"), 0., 1.]))

    def test_constant_wisp_columns_do_not_hide_other_metrics(self):
        # Repeated decimals can have a tiny nonzero sample SD from rounding.
        table = pd.DataFrame(dict(
            observed_gap=[-1., 0., 1.], prediction_gap=[-2., 0., 2.],
            whole_attribution_gap=[-3., 0., 3.], variable_attribution_gap=[-1., 0., 1.],
            constant_attribution_gap=[1., 0., -1.],
        ))
        dependencies = {
            "whole_to_prediction_pearson_r_squared": {"whole_attribution_gap", "prediction_gap"},
            "variable_to_prediction_pearson_r_squared": {"variable_attribution_gap", "prediction_gap"},
            "whole_to_observed_pearson_r_squared": {"whole_attribution_gap", "observed_gap"},
        }
        for column in table:
            for constant in (0.1, 1.):
                with self.subTest(column=column, constant=constant):
                    metrics = wisp_metrics(table.assign(**{column: constant}))
                    self.assertEqual(metrics["n_pairs_evaluated"], 3)
                    for metric, inputs in dependencies.items():
                        if column in inputs:
                            self.assertTrue(pd.isna(metrics[metric]))
                        else:
                            self.assertAlmostEqual(metrics[metric], 1.)
                    expected_sd = 0. if column == "constant_attribution_gap" else (2 / 3)**.5
                    self.assertAlmostEqual(metrics["constant_attribution_gap_std"], expected_sd)
                    self.assertFalse(pd.isna(metrics["variable_to_prediction_direction_accuracy"]))

    def test_ambiguous_or_nonfinite_result(self):
        # A duplicate weight or an overflow must be caught at the JSON boundary.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            for text in ('{"weight": 0, "weight": 1}', '{"a": [1e999]}', '{"a": NaN}'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    results._load_strict_json_object(path, label="result")
