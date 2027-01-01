"""Regression tests for graph identity, training-only scaling and fragment gradients."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd
import torch
from test_sample.benchmark_folds import stage_a_grid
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

    def test_ambiguous_or_nonfinite_result(self):
        # A duplicate weight or an overflow must be caught at the JSON boundary.
        with TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            for text in ('{"weight": 0, "weight": 1}', '{"a": [1e999]}', '{"a": NaN}'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    results._load_strict_json_object(path, label="result")
