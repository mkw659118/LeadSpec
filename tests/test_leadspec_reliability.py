"""The experimental reliability term must preserve the original filter and mask."""
import unittest

import torch

from layers.LeadSpec import LeadSpecCalibration
from layers.LeadSpecReliability import ReliabilityCalibration
from layers.LeadSpecLevel import LevelCalibration


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.rand(7,96,generator=torch.Generator().manual_seed(4))
        self.q = torch.tensor([1.,2.,5.,20.])
        self.layer = ReliabilityCalibration()

    def test_parseval_and_lead_order(self):
        layer,x,q = self.layer,self.x,self.q
        end = layer.smooth(x,q)
        torch.testing.assert_close(end,LeadSpecCalibration().smooth(x,q),rtol=0,atol=0)
        u = x.double().log1p()
        mu = u.mean(1,keepdim=True)
        residuals = []
        for lead in q:
            g = (1+(lead*layer.c*layer.omega).square()).reciprocal()
            low = mu + (((u-mu)@layer.basis)*g) @ layer.basis.T
            residuals.append(u-low)
        residual = torch.stack(residuals,dim=-1)
        v = residual.square().mean(1)
        expected = ((v+1e-12)/(v+residual[:,-1].square()+1e-12)).sqrt()
        got = layer.confidence(x,q,end)
        torch.testing.assert_close(got,expected,atol=1e-11,rtol=1e-11)
        torch.testing.assert_close(layer.confidence(x,q.flip(0),end.flip(1)),got.flip(1))
        self.assertTrue(((got>0)&(got<=1)).all())

    def test_level_only_preserves_local_correction(self):
        layer,x,q = LevelCalibration(),self.x,self.q
        s = torch.ones_like(x)
        b = torch.ones(len(x),len(q),dtype=torch.double)
        layer.coef[:,1].fill_(.2)
        original = LeadSpecCalibration()
        original.load_state_dict(layer.state_dict(),strict=True)
        torch.testing.assert_close(layer(x,s,b,q),original(x,s,b,q),rtol=0,atol=0)
        layer.coef[:,1].zero_()
        layer.coef[:,0].fill_(.15)
        slow = layer.smooth(x,q)
        g = layer.confidence(x,q,slow)
        expected = b+g*(slow-b)*(.15+.15/q.double())
        torch.testing.assert_close(layer(x,s,b,q),expected)

    def test_constant_and_mask(self):
        layer,x,q = self.layer,self.x,self.q
        fixed = torch.full_like(x,3.)
        end = layer.smooth(fixed,q)
        torch.testing.assert_close(layer.confidence(fixed,q,end),torch.ones_like(end))
        layer.coef.fill_(.25)
        self.assertEqual(sum(p.numel() for p in layer.parameters()),0)
        self.assertEqual(layer.coef.numel(),4)
        seen = torch.ones_like(x)
        seen[0,-1] = 0
        seen[1,:-1] = 0
        b = torch.ones_like(end)
        y = layer(x,seen,b,q)
        torch.testing.assert_close(y[:2],b[:2],atol=0,rtol=0)
        self.assertIs(ReliabilityCalibration.features,LeadSpecCalibration.features)


if __name__ == "__main__":
    unittest.main()
