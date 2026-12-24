"""Integration and numerical invariants for the V4 path in run_train.py."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from configs.DualBranchConfig import V4_ABLATIONS, WindowConfig
from data_provider.DS_multivariate_level import build_datasets
from data_provider.series_source import SeriesData
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast
from run_train import main as train_main
from script.predict_v4 import predict


class SingleFlowV4Test(unittest.TestCase):
    def test_default_single_od_and_explicit_column(self):
        # Use the same input for the two built-in presets so no real dataset is required.
        from unittest.mock import patch

        values = np.arange(1, 300 * 13 + 1, dtype=float).reshape(300, 13)
        series = SeriesData("toy", values, np.isfinite(values), tuple(map(str, range(13))),
                            None, None, None)
        args = ["--variant", "adaptive_v4", "--history", "96", "--horizon", "20"]
        with patch("run_train.load_series", return_value=series), \
                patch("run_train.run_experiments") as train, contextlib.redirect_stdout(io.StringIO()):
            for dataset, extra, column in (("abilene", [], 12), ("abilene_raw", [], 12),
                                           ("geant", [], 1), ("geant", ["--target-cols", "3"], 3)):
                train_main(args + ["--dataset", dataset, "--mode", "train"] + extra)
                config, _, window, splits, summary = train.call_args.args
                self.assertEqual(config.target_cols, (column,))
                self.assertEqual(window.target_cols, (column,))
                self.assertEqual(summary["selected_variables"], 1)
                self.assertEqual(splits.windows["test"][0]["x"].shape, (96, 1, 6))
                np.testing.assert_array_equal(splits.columns, [column])

    @torch.no_grad()
    def test_two_modules_and_flat_checkpoint(self):
        torch.manual_seed(17)
        model = AdaptiveTrafficForecast(20, 32).eval()
        model.spectral.coef.normal_(std=0.06)
        x = torch.rand(4, 96, 1, 6)
        x[..., 4] = 1
        flow, seen = x[:, :, 0, 0], x[:, :, 0, 4]
        q = torch.arange(1, 21, dtype=flow.dtype)
        base, hidden = model.temporal(flow, seen, q)
        delta, tau, _ = model.spectral(flow, seen, hidden, base, q)
        out = model(x)
        torch.testing.assert_close(out["baseline"][..., 0], base)
        torch.testing.assert_close(out["correction"][..., 0], delta)
        torch.testing.assert_close(out["prediction"][..., 0], (base + delta).relu())
        torch.testing.assert_close(out["tau"][:, 0], tau)
        self.assertEqual(torch.count_nonzero(delta[:, 0]).item(), 0)
        self.assertGreater(torch.count_nonzero(delta[:, 1:]).item(), 0)
        self.assertTrue((delta.abs() <= 0.15 * (base + 0.1)).all())
        # The original V4 saved these keys directly at the model root.
        flat = {key.split(".", 1)[1]: value for key, value in model.state_dict().items()}
        restored = AdaptiveTrafficForecast(20, 32).eval()
        restored.load_state_dict(flat, strict=True)
        torch.testing.assert_close(restored(x)["prediction"], out["prediction"], rtol=0, atol=0)
        torch.testing.assert_close(restored(x, leads=[5])["prediction"], out["prediction"][:, 4:5])
        time_only = AdaptiveTrafficForecast(20, 32, "time").eval()
        time_only.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(time_only(x)["prediction"], out["baseline"])


class V4Test(unittest.TestCase):
    def test_training_mean_fill_and_future_invariance(self):
        values = np.arange(200, dtype=float).reshape(100, 2)
        values[:, 1] = 0
        values[[0, 4], 0] = np.nan

        def splits():
            data = SeriesData("toy", values.copy(), np.isfinite(values), ("a", "b"), None, None, None)
            return build_datasets(data, WindowConfig(history=8, horizon=3), mean_scale=True)

        first = splits()
        np.testing.assert_allclose(first.statistics.scale, [np.nanmean(values[:70, 0]), 1])
        w = first.windows["test"]
        self.assertEqual(w.origins[0], 79)
        v = first.windows["train"][0]["x"]
        self.assertEqual(v[0, 0, 0], 0)
        self.assertEqual(v[4, 0, 0], v[3, 0, 0])
        self.assertEqual(v[4, 0, 4], 0)
        values[80:] += 1e6
        second = splits()
        np.testing.assert_array_equal(w[0]["x"], second.windows["test"][0]["x"])
        np.testing.assert_array_equal(first.statistics.scale, second.statistics.scale)

    def test_queries_reordering_calibration_and_permutation(self):
        torch.manual_seed(26)
        net = AdaptiveTrafficForecast(20, 32).eval()
        with torch.no_grad():
            net.coef.normal_(std=0.08)
        x = torch.rand(2, 96, 3, 6)
        x[..., 4] = 1
        x[:, :, 1, 4] = 0
        x[:, :, 1, 0] = 0
        out = net(x)
        self.assertEqual(out["prediction"].shape, (2, 20, 3))
        self.assertTrue((out["effective_samples"][:, 1] == 0).all())
        self.assertTrue((out["prediction"] >= 0).all())
        self.assertTrue((out["correction"].abs() <= 0.15 * (out["baseline"] + 0.1)).all())
        torch.testing.assert_close(out["prediction"][:, 0], out["baseline"][:, 0])
        torch.testing.assert_close(out["prediction"], (out["baseline"] + out["correction"]).relu())
        y = x[:, :, [2, 0, 1]].clone()
        y[..., [1, 2, 3, 5]] = 999
        custom = net(y, torch.ones(2, 3), leads=[13, 1, 7, 1])
        torch.testing.assert_close(custom["prediction"], out["prediction"][:, [12, 0, 6, 0]][:, :, [2, 0, 1]])
        self.assertTrue((out["tau"].std(dim=0) > 0).any())

    def test_ablation_gradients_and_intervals(self):
        torch.manual_seed(17)
        x = torch.rand(2, 12, 4, 6)
        x[..., 4] = 1
        for mode in ("none", *V4_ABLATIONS):
            model = AdaptiveTrafficForecast(5, 16, mode)
            with torch.no_grad():
                model.coef.fill_(0.01)
            out = model(x, interval=2)
            out["prediction"].sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters() if p.requires_grad))
            if mode == "fixed":
                torch.testing.assert_close(out["tau"], model.centers.expand_as(out["tau"]))
            if mode == "none":
                self.assertGreater(model.window.weight.grad.abs().sum().item(), 0)
                self.assertGreater(model.band.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            model(x, interval=0)
        with self.assertRaises(ValueError):
            model(x, leads=[0, 2])

    def test_main_train_evaluate_compare_and_restore(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            source = Path(work) / "toy.csv"
            data = np.random.default_rng(2026).lognormal(size=(180, 4))
            data[120:123, 0] = np.nan
            np.savetxt(source, data, delimiter=",")
            args = ["--data-path", str(source), "--variant", "adaptive_v4", "--history", "12",
                    "--horizon", "4", "--epochs", "2", "--batch-size", "16", "--device", "cpu",
                    "--output-dir", work, "--hidden-size", "12", "--progress", "off"]
            audit = train_main(args)
            self.assertEqual(audit["selected_variables"], 4)
            result = train_main(args + ["--mode", "train"])
            folder = Path(result["directory"])
            with (folder / "config.json").open() as f:
                self.assertEqual(json.load(f)["run"]["variant"], "adaptive_v4")
            archive = folder / "predictions.npz"
            with np.load(archive) as p:
                origin = int(p["origin_idx"][0])
                replay = predict(folder, origin, leads=[4, 2, 1, 9])
                np.testing.assert_allclose(replay["prediction"][0, :3], p["prediction"][0, [3, 1, 0]],
                                           atol=1e-5, rtol=1e-5)
                np.testing.assert_array_equal(replay["extrapolated"], [False, False, False, True])
                self.assertEqual(replay["matrix"].shape, (1, 4, 2, 2))
                self.assertEqual(p["tau"].shape, (len(p["truth"]), 4, 3))
                np.testing.assert_allclose(p["prediction"], np.maximum(p["baseline"] + p["correction"], 0),
                                           atol=1e-5, rtol=1e-5)
            down = predict(folder, origin, interval_ratio=2, horizon=2)
            reduced = Path(work) / "reduced.csv"
            np.savetxt(reduced, data[origin % 2:origin+1:2], delimiter=",")
            external = predict(folder, data_path=reduced, interval_ratio=2, horizon=2)
            np.testing.assert_allclose(down["prediction"], external["prediction"])
            rows = train_main(["--mode", "evaluate", "--predictions", str(archive)])
            self.assertAlmostEqual(rows[-1]["mae"], result["metrics"]["mae"])
            ref = train_main(args + ["--mode", "train", "--ablation", "fixed"])
            rows = train_main(["--mode", "compare", "--predictions", str(archive),
                               "--reference-predictions", str(Path(ref["directory"]) / "predictions.npz")])
            self.assertAlmostEqual(rows[-1]["candidate_mae"], result["metrics"]["mae"])


if __name__ == "__main__":
    unittest.main()
