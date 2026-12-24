"""Invariants and end-to-end on/off comparison for continuous, single-flow LASC."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from configs.DualBranchConfig import WindowConfig
from data_provider.DS_multivariate_level import build_datasets
from data_provider.series_source import SeriesData
from exp.exp_continuous_lasc import fit_continuous
from layers.ContinuousLASC import ContinuousLASC
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast
from run_train import main
from script.predict_v4 import predict


class ContinuousLASCTest(unittest.TestCase):
    def test_weight_is_squared_correlation_on_even_extension(self):
        torch.manual_seed(6)
        x = torch.rand(7, 96).double()
        x[0] = 1.
        q = torch.tensor([1., 5., 8., 20.])
        layer = ContinuousLASC(20)
        _, weights = layer.response(x, torch.ones(7, 4), q)
        v = torch.cat((x, x.flip(1)), 1)
        v = v - v.mean(1, keepdim=True)
        for i, h in enumerate([1, 5, 8, 20]):
            rho = (v * v.roll(h, 1)).sum(1) / v.square().sum(1).clamp_min(1.e-20)
            torch.testing.assert_close(weights[:, i], rho.square(), atol=1.e-10, rtol=1.e-10)

    @torch.no_grad()
    def test_query_order_empty_constant_and_no_state(self):
        torch.manual_seed(25)
        net = AdaptiveTrafficForecast(20, 16, continuous=True).eval()
        net.spectral.fitted.fill_(True)
        net.spectral.coef.normal_()
        self.assertEqual(net.spectral.coef.numel(), 12)
        x = torch.rand(4, 96, 1, 6)
        x[..., 4] = 1
        x[0, :, :, 0] = .25
        x[1, :, :, 4] = 0
        x[2, -1, :, 4] = 0
        r = net(x)
        self.assertFalse({"gate", "state", "time_gate"}.intersection(r))
        torch.testing.assert_close(r["baseline"][:3], r["prediction"][:3])
        w = r["spectral_weight"]
        self.assertTrue(((w >= 0) & (w <= 1)).all())
        self.assertTrue((r["correction"].abs() <= .15 * (r["baseline"]+.1) + 1.e-7).all())
        torch.testing.assert_close(r["correction"], (1-w)*r["point_adjustment"] + w*r["aligned_adjustment"])
        for key, item in net(x, leads=[8, 3, 8, 20]).items():
            torch.testing.assert_close(item, r[key][:, [7, 2, 7, 19]])
        with self.assertRaises(ValueError):
            net(x.expand(-1, -1, 2, -1))

    def test_no_post_train_targets_used(self):
        a = np.random.default_rng(21).lognormal(size=(480, 1))
        net = AdaptiveTrafficForecast(12, 24, continuous=True).eval()

        def fit(work):
            series = SeriesData("toy", a.copy(), a > 0, ("one",), None, None, None)
            data = build_datasets(series, WindowConfig(history=48, horizon=12), mean_scale=True)
            fit_continuous(net, data, torch.device("cpu"), Path(work))
            return net.spectral.coef.clone()

        with tempfile.TemporaryDirectory() as work:
            before = fit(work)
            a[336:] *= 1.e6
            torch.testing.assert_close(before, fit(work), atol=0, rtol=0)

    def test_train_and_restore_matches_pure_time(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            csv = Path(work) / "single.csv"
            np.savetxt(csv, np.random.default_rng(26).lognormal(size=460), delimiter=",")
            args = ["--data-path", str(csv), "--mode", "train", "--history", "36", "--horizon", "12",
                    "--seed", "26", "--device", "cpu", "--output-dir", work, "--hidden-size", "24",
                    "--epochs", "2", "--progress", "off"]
            old = Path(main(args+["--variant", "adaptive_v4", "--ablation", "time"])["directory"])
            for extra in ([], ["--time-checkpoint", str(old / "best.pt")]):
                new = Path(main(args+["--variant", "continuous_lasc"]+extra)["directory"])
                self.assertTrue((new / "spectral.json").is_file())
                self.assertFalse((new / "gate.json").exists())
                with np.load(old / "predictions.npz") as a, np.load(new / "predictions.npz") as b:
                    np.testing.assert_array_equal(a["prediction"], b["baseline"])
                    z = predict(new, int(b["origin_idx"][0]), leads=[12, 1, 4])
                    np.testing.assert_allclose(z["prediction"][0], b["prediction"][0, [11, 0, 3]],
                                               atol=2.e-6, rtol=2.e-6)


if __name__ == "__main__":
    unittest.main()
