"""Regression tests for the HMM traffic forecast and its alert protocol."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from configs.DualBranchConfig import WindowConfig
from data_provider.DS_multivariate_level import build_datasets
from data_provider.hmm_features import build_state_data
from data_provider.series_source import SeriesData
from exp.hmm_alerts import calibrate_alerts, window_metrics
from modules.HMMResidualForecast import HMMResidualForecast, state_loss, state_paths
from run_train import main as train_main
from script.predict_hmm import predict


def make_splits(values):
    series = SeriesData("test", values, np.isfinite(values), ("a", "b", "c"), None, None, None)
    return build_datasets(series, WindowConfig(history=8, horizon=3),
                          hmm_iterations=4, ewma_alpha=0.2)


class StateFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(19).lognormal(size=(100, 3))
        self.x[10:15, 1] = np.nan
        self.x[:, 2] = 0

    def test_future_invariance_and_resets(self):
        before = make_splits(self.x)
        self.x[82:] *= 10000
        after = make_splits(self.x)
        one = before.windows["test"].state
        two = after.windows["test"].state
        for key in one.parameters:
            np.testing.assert_array_equal(one.parameters[key], two.parameters[key])
        np.testing.assert_array_equal(one.features[:82], two.features[:82])
        self.assertFalse(np.array_equal(one.features[82:], two.features[82:]))
        self.assertTrue(np.isfinite(one.features).all())
        np.testing.assert_array_equal(one.features[:, 2, 2], 0)
        np.testing.assert_array_equal(one.features[10:15, 1, 3:], 0)
        self.assertEqual(one.features[15, 1, 4], 0)
        self.assertTrue((one.parameters["high"] >= one.parameters["low"]).all())
        np.testing.assert_allclose(one.transitions[1:].sum(-1), 1, atol=1e-6)
        np.testing.assert_allclose(one.transitions[..., 1::2].sum(-1)[1:],
                                   one.features[1:70, :, 2], atol=1e-6)

    def test_ewma_uses_previous_value_and_resets_at_gap(self):
        u = np.array([[0.1], [0.9], [1.2], [1.6]])
        state = build_state_data(np.expm1(u), np.ones_like(u, bool), np.array([0, 0, 1, 1]),
                                 4, np.ones(1), 3, 0.2)
        np.testing.assert_allclose(state.features[:, 0, 3], [0, 0.8, 0, 0.4], atol=1e-6)
        np.testing.assert_array_equal(state.transitions[2], 0)

    def test_chronological_split_and_external_threshold(self):
        splits = make_splits(self.x)
        for name, ds in splits.windows.items():
            lo, hi = splits.bounds[name]
            self.assertTrue(np.all(ds.origins + 1 >= lo))
            self.assertTrue(np.all(ds.origins + ds.horizon < hi))
            self.assertEqual(ds[0]["x"].shape, (8, 3, 5))
            self.assertEqual("pairs" in ds[0], name == "train")
            self.assertNotIn("threshold", ds[0])
        self.assertEqual(splits.windows["test"].origins[0], 79)
        np.testing.assert_allclose(splits.statistics.scale[:2], np.nanmedian(self.x[:70, :2], 0))
        np.testing.assert_allclose(splits.statistics.threshold, np.nanquantile(self.x[:70], .95, 0))


class NetworkTest(unittest.TestCase):
    def test_first_entry_vs_occupancy(self):
        a = torch.full((1, 2, 1), 0.2)
        p, first, survive = state_paths(torch.zeros(1, 1), a, 1 - a)
        np.testing.assert_allclose(first.flatten(), [0.2, 0.16], atol=1e-6)
        np.testing.assert_allclose(p.flatten(), [0.2, 0.32], atol=1e-6)
        np.testing.assert_allclose(survive + first.sum(1), 1, atol=1e-6)
        self.assertAlmostEqual(float((80 * (1 - p) + 130 * p)[0, 1, 0]), 96, places=4)

    def test_masked_attention_and_backward(self):
        for ablation in ("none", "no_bias", "no_residual", "no_soft"):
            model = HMMResidualForecast(3, 8, ablation)
            x = torch.rand(2, 7, 4, 5)
            x[..., 1] = 1
            x[:, :, 0, 1] = 0
            x[:, -2:, 1, 1] = 0
            out = model(x)
            self.assertEqual(out["prediction"].shape, (2, 3, 4))
            self.assertTrue(torch.isfinite(out["prediction"]).all())
            self.assertTrue((out["prediction"] >= 0).all())
            self.assertTrue((out["attention"][:, 0] == 0).all())
            self.assertTrue((out["attention"][:, 1, -2:] == 0).all())
            torch.testing.assert_close(out["attention"][:, 1:].sum(-1), torch.ones(2, 3))
            torch.testing.assert_close(out["no_entry"] + out["first_entry"].sum(1),
                                       torch.ones(2, 4))
            if ablation == "no_residual":
                x2 = x.clone()
                x2[..., 3] += 100
                torch.testing.assert_close(out["prediction"], model(x2)["prediction"])
            y = torch.rand(2, 3, 4)
            valid = torch.ones_like(y, dtype=torch.bool)
            valid[:, :, 0] = False
            pairs = torch.full((2, 3, 4, 4), 0.25)
            for loss_name in ("mse", "huber"):
                model.zero_grad()
                loss = state_loss(model(x), y, valid, y, pairs, loss_name, ablation != "no_soft")
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for layer in (model.high_encoder, model.regular_encoder, model.transition_head):
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in layer.parameters()))

    def test_width_independent(self):
        model = HMMResidualForecast(6, 8)
        for m in (144, 529):
            x = torch.rand(1, 36, m, 5)
            self.assertEqual(model(x)["prediction"].shape, (1, 6, m))


class AlertsTest(unittest.TestCase):
    @staticmethod
    def data():
        n = 20
        x = np.arange(n, dtype=float)[:, None, None] / n
        prediction = np.broadcast_to(x, (n, 2, 1)).copy()
        return dict(prediction=prediction, truth=prediction * 2, scale=np.ones(1),
                    valid=np.ones_like(prediction, bool), threshold=np.ones((n, 1)),
                    origin_observed=np.ones((n, 1), bool), origin_idx=np.arange(n),
                    origin_value=x[:, 0], origin_gamma=x[:, 0], state_probability=prediction,
                    first_entry=prediction / 2, no_entry=1 - x[:, 0])

    def test_calibration_does_not_read_test_labels(self):
        test = self.data()
        fit1, gate1 = calibrate_alerts(self.data(), test)
        scores = test["probability"].copy()
        test["truth"][:] = 1e6
        fit2, gate2 = calibrate_alerts(self.data(), test)
        np.testing.assert_array_equal(fit1["weights"], fit2["weights"])
        np.testing.assert_array_equal(gate1, gate2)
        np.testing.assert_array_equal(scores, test["probability"])

    def test_two_overlapping_alerts_same_onset(self):
        data = self.data()
        data["truth"][:] = 0
        data["truth"][-2, 1] = data["truth"][-1, 0] = 2
        row = window_metrics(data, data, budget=0.1)[1]
        self.assertEqual(row["positive_windows"], 2)
        self.assertEqual(row["reachable_episodes"], 1)
        self.assertEqual(row["hit_episodes"], 1)
        self.assertEqual(row["duplicates"], 1)
        self.assertEqual(row["mean_lead"], 2)


class EndToEndTest(unittest.TestCase):
    def test_train_restore_and_evaluate(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            csv_path = Path(work) / "toy.csv"
            x = np.random.default_rng(32).lognormal(size=(150, 4))
            x[30:33, 0] = np.nan
            x[:, 3] = 0
            np.savetxt(csv_path, x, delimiter=",")
            common = ["--mode", "train", "--data-path", str(csv_path), "--history", "7",
                      "--horizon", "2", "--epochs", "1", "--device", "cpu",
                      "--hmm-iterations", "2", "--output-dir", work, "--progress", "off"]
            result = train_main(common + ["--variant", "hmm_residual", "--flow-loss", "mse"])
            directory = Path(result["directory"])
            saved_path = directory / "predictions.npz"
            with np.load(saved_path) as data:
                restored = predict(directory, int(data["origin_idx"][0]))
                self.assertEqual(restored["matrix"].shape, (1, 2, 2, 2))
                np.testing.assert_allclose(restored["prediction"][0], data["prediction"][0],
                                           rtol=1e-5, atol=1e-6)
            evaluated = train_main(["--mode", "evaluate", "--predictions", str(saved_path)])
            self.assertAlmostEqual(evaluated[-1]["mae"], result["metrics"]["mae"])
            old = train_main(common + ["--variant", "dual_full_attention"])
            compared = train_main(["--mode", "compare", "--predictions", str(saved_path),
                                   "--reference-predictions", str(Path(old["directory"]) / "predictions.npz")])
            self.assertAlmostEqual(compared[-1]["reference_mae"], old["metrics"]["mae"])
            self.assertAlmostEqual(compared[-1]["candidate_mae"], result["metrics"]["mae"])


if __name__ == "__main__":
    unittest.main()
