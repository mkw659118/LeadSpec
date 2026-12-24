import unittest
import numpy as np
import torch

from exp.exp_lasc_fusion import fit_phase, pick_fixed
from layers.LASCFusion import LASCFusion


class FusionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(762)
        self.train = np.exp(rng.normal(size=220))
        self.layer = LASCFusion(24).fit(self.train, np.ones_like(self.train))
        self.x = torch.tensor(rng.random((6, 96)))
        self.b = torch.tensor(rng.random((6, 20)))
        self.seen = torch.ones_like(self.x)
        self.t = torch.arange(220, 226)
        self.h = torch.arange(1, 21)

    def call(self, **kwargs):
        return self.layer(self.x, self.seen, self.b, self.t, self.h, **kwargs)

    def test_matches_known_phase_and_first_target(self):
        # Even with missing training points the phase clock does not compress.
        ts = np.arange(240)
        y = np.expm1(1 + .3 * np.sin(2 * np.pi * ts / 24))
        seen = np.ones(220)
        seen[11:15] = 0
        layer = LASCFusion(24).fit(y[:220], seen)
        x = torch.tensor(y[124:220])[None]
        v = layer(x, self.seen[:1], self.b[:1], self.t[:1], self.h)
        np.testing.assert_allclose(v["spectral_prediction"][0].numpy(), y[220:], atol=1.e-11)

    def test_training_cut_and_causal_input(self):
        from types import SimpleNamespace
        w = SimpleNamespace(values=self.train[:, None].copy(), observed=np.ones((220, 1)),
                            statistics=SimpleNamespace(scale=[1.]))
        first = fit_phase(w, "geant", 180)
        w.values[180:] = 1.e6
        second = fit_phase(w, "geant", 180)
        torch.testing.assert_close(first.coef, second.coef)
        a = self.call()
        self.x[3:] += 50
        torch.testing.assert_close(a["prediction"][:3], self.call()["prediction"][:3])

    def test_lead_order_and_repeated_queries(self):
        order = torch.tensor([19, 3, 7, 0, 3])
        full = self.call()
        small = self.layer(self.x, self.seen, self.b[:, order], self.t, self.h[order])
        for key in ("prediction", "spectral_prediction", "spectral_weight", "fast_share"):
            torch.testing.assert_close(small[key], full[key][:, order])

    def test_bounded_mixing_and_independent_branch(self):
        b = self.b.clone()
        out = self.call()
        torch.testing.assert_close(self.b, b)
        t, f, w = out["baseline"], out["spectral_prediction"], out["spectral_weight"]
        self.assertTrue(((w >= 0) & (w <= 1)).all())
        self.assertTrue((out["fast_share"].diff(dim=1) >= -1.e-12).all())
        self.assertTrue((f >= 0).all())
        torch.testing.assert_close(out["prediction"], (1 - w) * t + w * f)
        self.b = 7 * self.b
        torch.testing.assert_close(f, self.call()["spectral_prediction"])

    def test_missing_and_zero_energy_fall_back_to_tqd(self):
        self.seen[0, -1] = 0
        self.seen[1, :-1] = 0
        self.x[2] = 1.
        out = self.call(use_phase=False)
        torch.testing.assert_close(out["prediction"][:3], self.b[:3])
        self.assertTrue(torch.isfinite(out["prediction"]).all())
        self.t += 5
        torch.testing.assert_close(self.call(use_phase=False)["prediction"], out["prediction"])

    def test_constant_choice_and_invalid_input(self):
        self.assertEqual(pick_fixed([[1., 1.], [.7, 1.2], [.9, .9]]), 2)
        with self.assertRaises(ValueError):
            self.layer(self.x, self.seen, self.b, self.t, self.h - 1)
        with self.assertRaises(ValueError):
            LASCFusion(24).fit(self.train, np.zeros_like(self.train))

    def test_frozen_control_excludes_incomplete_origins_and_invalid_last_value(self):
        from exp.exp_lasc_fusion_check import frozen_weights
        out = dict(valid=np.array([[True], [False], [True], [True]]),
                   spectral_weight=np.array([[.1, .3], [0., 0.], [.5, .7], [.9, .9]]))
        alpha, schedule = frozen_weights(out)
        self.assertAlmostEqual(alpha, .4)
        np.testing.assert_allclose(schedule, [.3, .5])


if __name__ == "__main__":
    unittest.main()
