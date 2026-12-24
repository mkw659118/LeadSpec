import unittest

import torch

from layers.LASCGate import LASCGate
from layers.LASCSingleGate import LASCSingleGate
from exp.exp_lasc_single_gate import restore


class SingleGateTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.model = LASCSingleGate()
        self.t = torch.rand(6, 20)
        self.f = torch.rand_like(self.t)
        self.r = torch.rand_like(self.t)
        self.h = torch.arange(1, 21)
        self.args = (self.t, self.f, self.r, self.h)

    def test_one_output_and_matched_initial_forecast(self):
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 23)
        self.assertEqual(self.model.net[-1].out_features, 1)
        torch.manual_seed(2026)
        old = LASCGate()(*self.args)
        new = self.model(*self.args)
        torch.testing.assert_close(old["prediction"], new["prediction"])
        self.assertTrue(((new["gate"] > 0) & (new["gate"] < 1)).all())

    def test_mask_and_zero_correction_recover_temporal(self):
        valid = torch.tensor([False, True, True, True, True, True])[:, None]
        out = self.model(*self.args, valid)
        self.assertTrue(torch.equal(out["prediction"][0], self.t[0]))
        self.assertTrue(torch.equal(out["gate"][0], torch.zeros(20)))
        with torch.no_grad():
            self.model.projection.zero_()
        self.assertTrue(torch.equal(self.model(*self.args)["prediction"], self.t))

    def test_upward_downward_and_no_forced_complement(self):
        x = torch.ones_like(self.t)
        with torch.no_grad():
            self.model.net[-1].weight.zero_()
            self.model.net[-1].bias.zero_()
            self.model.projection.copy_(torch.tensor([-.8, 1.]))
        out = self.model(x, x, self.r, self.h)
        torch.testing.assert_close(out["prediction"], 1.1*x)
        out = self.model(x, .2*x, self.r, self.h)
        torch.testing.assert_close(out["prediction"], .7*x)
        with torch.no_grad():
            self.model.projection[0] = -5.
        self.assertTrue((self.model(*self.args)["prediction"] >= 0).all())

    def test_gradients_and_checkpoint_roundtrip(self):
        self.model(*self.args)["prediction"].square().mean().backward()
        self.assertTrue((self.model.projection.grad != 0).all())
        self.assertTrue((self.model.net[-1].weight.grad != 0).any())
        torch.optim.Adam(self.model.parameters(), lr=.01).step()
        clone = restore({"state": self.model.state_dict()})
        torch.testing.assert_close(self.model(*self.args)["prediction"], clone(*self.args)["prediction"])

    def test_sparse_leads_invalid_mask_and_batch_isolation(self):
        idx = [3, 19, 0, 3]
        full = self.model(*self.args)
        part = self.model(self.t[:1,idx], self.f[:1,idx], self.r[:1,idx], self.h[idx])
        for name in full:
            torch.testing.assert_close(part[name], full[name][:1,idx])
        with self.assertRaises(ValueError):
            self.model(*self.args, torch.ones(6))
