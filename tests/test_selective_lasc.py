"""Single-flow regression tests for selective LASC."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from configs.DualBranchConfig import WindowConfig
from data_provider.DS_multivariate_level import build_datasets
from data_provider.series_source import SeriesData
from exp.exp_selective_lasc import fit_selective, paired_gains
from layers.SelectiveLASC import SelectiveLASC
from modules.AdaptiveTrafficForecast import AdaptiveTrafficForecast
from run_train import main
from script.predict_v4 import predict


class SelectiveLASCTest(unittest.TestCase):
    def test_equal_detail_energy(self):
        torch.manual_seed(204)
        flow = torch.rand(7, 96)
        flow[0] = .42
        q = torch.tensor([1., 3., 5., 12., 20.])
        z, w, flat, _ = SelectiveLASC.bands(flow, q, 1.)
        filtered = z[:, None, None] * w
        placebo = z[:, None, None] * flat[..., None]
        torch.testing.assert_close(filtered.square().sum(-1), placebo.square().sum(-1))
        self.assertTrue(torch.isfinite(flat).all())
        self.assertGreater((filtered-placebo).abs().max().item(), 0.)

    def test_eligibility_and_query_order(self):
        torch.manual_seed(36)
        net = AdaptiveTrafficForecast(20, 32, selective=True).eval()
        net.spectral.readout.normal_()
        net.spectral.gain.fill_(1.)
        net.spectral.gain[1] = -1.
        net.spectral.fitted.fill_(True)
        x = torch.rand(4, 96, 1, 6)
        x[..., 4] = 1
        x[1, -1, :, 4] = 0
        x[2, :, :, 4] = 0
        x[3, :, :, 0] = 1
        r = net(x)
        torch.testing.assert_close(r["prediction"], r["baseline"], atol=0., rtol=0.)
        net.spectral.rule = "gain"
        r = net(x)
        self.assertTrue(r["gate"][0, 1:].all())
        self.assertFalse(r["gate"][:, 0].any())
        self.assertFalse(r["gate"][1:].any())
        self.assertTrue((r["correction"].abs() <= .15 * (r["baseline"]+.1) + 1e-7).all())
        out = net(x, leads=[18, 5, 18, 1])
        for k in ("prediction", "gate"):
            torch.testing.assert_close(out[k], r[k][:, [17, 4, 17, 0]])
        with self.assertRaises(ValueError):
            net(x.expand(-1, -1, 2, -1))

    def test_alignment_uses_all_origins_as_denominator(self):
        # Only the first prediction for target 1 is corrected. Both forecasts count.
        m = np.ones((2, 2), dtype=bool)
        r = np.array([[0., 3.], [1., 0.]])
        d = np.array([[0., 2.], [0., 0.]])
        g, n = paired_gains(r, d, np.zeros_like(d), np.array([[0, 1], [0, 0]]), m, [2])
        np.testing.assert_allclose(g[:, 1], [1., 1.])
        self.assertEqual(n[1], 1)

    def test_fitted_gate_cannot_see_post_training_targets(self):
        rng = np.random.default_rng(89)
        values = rng.lognormal(size=(600, 1))
        net = AdaptiveTrafficForecast(12, 12, selective=True).eval()

        def fit(folder):
            a = SeriesData("toy", values.copy(), values > 0, ("od",), None, None, None)
            splits = build_datasets(a, WindowConfig(history=36, horizon=12), mean_scale=True)
            fit_selective(net, splits, torch.device("cpu"), folder)
            return (folder / "gate.json").read_text()

        with tempfile.TemporaryDirectory() as work:
            a = fit(Path(work))
            values[420:] *= 1.e5
            self.assertEqual(a, fit(Path(work)))

    def test_train_restore_and_switch_rule(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            src = Path(work) / "od.csv"
            np.savetxt(src, np.random.default_rng(8).lognormal(size=480), delimiter=",")
            args = ["--mode", "train", "--data-path", str(src), "--history", "32", "--horizon", "12",
                    "--hidden-size", "16", "--epochs", "1", "--output-dir", work, "--device", "cpu",
                    "--progress", "off", "--variant", "selective_lasc"]
            for rule in ("dual", "aligned"):
                result = main(args+["--gate-rule", rule])
                folder = Path(result["directory"])
                with np.load(folder / "predictions.npz") as a:
                    self.assertEqual(a["prediction"].shape[-1], 1)
                    origin = int(a["origin_idx"][0])
                    check = predict(folder, origin)
                    np.testing.assert_allclose(check["prediction"][0], a["prediction"][0], atol=2e-6)
                    if rule == "dual":
                        gain = predict(folder, origin, gate_rule="gain")
                        np.testing.assert_array_equal(gain["gate"][0], a["time_gate"][0])
                    else:
                        with self.assertRaises(ValueError):
                            predict(folder, origin, gate_rule="dual")
                self.assertEqual(json.loads((folder / "gate.json").read_text())["rule"], rule)


if __name__ == "__main__":
    unittest.main()
