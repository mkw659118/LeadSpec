import unittest

import numpy as np
import torch

from exp.exp_lasc_gate import observations
from layers.LASCGate import LASCGate


class TestLASCGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.net = LASCGate()
        self.t = torch.rand(6, 20)
        self.f = torch.rand_like(self.t)
        self.r = torch.rand_like(self.t)
        self.h = torch.arange(1, 21)

    def predict(self):
        return self.net(self.t, self.f, self.r, self.h)

    def test_two_gains_are_not_complements(self):
        with torch.no_grad():
            self.net.net[-1].weight.zero_()
            self.net.net[-1].bias.fill_(1.)
        a = self.predict()
        with torch.no_grad():
            self.net.net[-1].bias[0].add_(1.)
        b = self.predict()
        torch.testing.assert_close(a["spectral_gate"], b["spectral_gate"])
        self.assertTrue((b["temporal_gate"] > a["temporal_gate"]).all())
        self.assertTrue(((a["temporal_gate"] + a["spectral_gate"]) > 1.).all())
        torch.testing.assert_close(b["prediction"], self.t*b["temporal_gate"] + self.f*b["spectral_gate"])

    def test_initial_control_and_fallback(self):
        self.assertEqual(sum(x.numel() for x in self.net.parameters()), 26)
        control = LASCGate(softmax_control=True)
        control.load_state_dict(self.net.state_dict())
        ref = control(self.t, self.f, self.r, self.h)
        torch.testing.assert_close(ref["prediction"], self.predict()["prediction"])
        valid = torch.tensor([False, True, True, True, True, True])[:, None]
        out = self.net(self.t, self.f, self.r, self.h, valid)
        torch.testing.assert_close(out["prediction"][0], self.t[0])
        torch.testing.assert_close(out["spectral_gate"][0], torch.zeros(20))

    def test_order_and_no_batch_coupling(self):
        idx = [19, 2, 4, 1, 2]
        ref = self.predict()
        small = self.net(self.t[:1, idx], self.f[:1, idx], self.r[:1, idx], self.h[idx])
        for key, value in small.items():
            torch.testing.assert_close(value, ref[key][:1, idx])
        with self.assertRaises(ValueError):
            self.net(self.t, self.f, self.r, self.h - 1)

    def test_training_frees_both_outputs(self):
        pred = self.predict()["prediction"]
        loss = pred.square().mean()
        loss.backward()
        self.assertTrue((self.net.net[-1].bias.grad > 0).all())
        torch.optim.SGD(self.net.parameters(), lr=.1).step()
        d = self.predict()
        self.assertTrue(((d["temporal_gate"] + d["spectral_gate"] - 1).abs() > 1.e-5).any())

    def test_mask_and_complete_windows(self):
        mask = np.ones((30, 20), dtype=bool)
        mask[2, 2] = False
        w = observations(mask)
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertEqual(w[2, 2], 0.)
        self.assertFalse(w[11:, 5:].any())
        self.assertFalse(w[26:].any())
        self.assertGreater(w[25, 4], 0.)
        self.assertGreater(w[10, 19], 0.)


if __name__ == "__main__":
    unittest.main()
