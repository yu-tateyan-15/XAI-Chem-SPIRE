"""Small five-fold objectives for checking Optuna selection and continuation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

# No test labels or atom-level reference scores are passed to either objective.
import optuna
from optuna.trial import TrialState

from test_sample import optuna_search as search


def fold_scores(params):
    # The second objective is deliberately opposed to prediction quality.
    value = next(iter(params.values()))
    return [dict(fold=i, rmse=value + i, auxiliary=1.0 - value) for i in range(5)]


class SearchTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def evaluate(self, study, target, width=1):
        batches = []
        for wave in search.propose(study, target, width):
            batches.append(len(wave))
            for trial in wave:
                search.record(study, trial, fold_scores(trial.params))
        return batches

    def test_step_one_and_extension(self):
        first = search.open_study(self.path / "A", "U")
        self.assertEqual(self.evaluate(first, 5, 2), [2, 2, 1])
        initial = [t.params for t in first.trials]
        more = search.open_study(self.path / "A", "U")
        self.assertEqual(self.evaluate(more, 8, 2), [2, 1])
        self.assertEqual(self.evaluate(more, 8), [])
        self.assertEqual([t.params for t in more.trials[:5]], initial)
        self.assertEqual(len({tuple(t.params.values()) for t in more.trials[:5]}), 5)
        for t in more.trials:
            self.assertEqual(set(t.params), {"learning_rate", "weight_decay"})
            self.assertTrue(5e-5 <= t.params["learning_rate"] <= 1e-3)
            self.assertTrue(1e-5 <= t.params["weight_decay"] <= 1e-2)
            self.assertAlmostEqual(t.value, 2.0 + t.params["learning_rate"])

    def test_three_workers_wait_for_five_initial_results(self):
        study = search.open_study(self.path / "B", "MC")
        self.assertEqual(self.evaluate(study, 20, 3), [3, 2, 3, 3, 3, 3, 3])
        self.assertEqual(len(study.trials), 20)

    def test_two_mc_weights_and_separate_parents(self):
        first = search.open_study(self.path / "B_from_A1", "MC")
        self.evaluate(first, 20)
        self.assertEqual(len(first.trials), 20)
        for t in first.trials:
            self.assertEqual(set(t.params), {"w_mmp", "w_frag"})
            self.assertTrue(all(.01 <= v <= .90 for v in t.params.values()))
            self.assertEqual(len(t.values), 2)
        selected = search.winner(first)
        self.assertAlmostEqual(selected.params["w_mmp"], min(t.params["w_mmp"] for t in first.trials))
        second = search.open_study(self.path / "B_from_A2", "MC")
        self.assertEqual(len(second.trials), 0)

    def test_split_run_matches_uninterrupted_serial_sampling(self):
        study = search.open_study(self.path / "resume", "MC")
        self.evaluate(study, 3)
        study = search.open_study(self.path / "resume", "MC")
        self.evaluate(study, 9)
        other = search.open_study(self.path / "continuous", "MC")
        self.evaluate(other, 9)
        self.assertEqual([t.params for t in study.trials], [t.params for t in other.trials])

    def test_incomplete_trial_is_repeated_in_a_new_directory(self):
        study = search.open_study(self.path / "A", "U")
        interrupted = next(search.propose(study, 1, 1))[0]
        restarted = search.open_study(self.path / "A", "U")
        self.evaluate(restarted, 1)
        self.assertEqual([t.state for t in restarted.trials], [TrialState.FAIL, TrialState.COMPLETE])
        self.assertEqual(interrupted.params, search.winner(restarted).params)

    def test_five_distinct_validation_sets_are_required(self):
        study = search.open_study(self.path / "A", "U")
        first = next(search.propose(study, 1, 1))[0]
        rows = fold_scores(first.params)
        for invalid in [rows[:4], rows[:4] + rows[:1], rows[:4] + [dict(rows[4], rmse=float("nan"))]]:
            with self.assertRaises(ValueError):
                search.record(study, first, invalid)
        self.assertEqual(study.trials[0].state, optuna.trial.TrialState.RUNNING)
