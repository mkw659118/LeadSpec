import unittest

import numpy as np
import torch

from exp.exp_pgsc_lite import selection_scores,GRID
from layers.PGSC import PGSC
from layers.PGSCLite import PGSCLite


class TestLite(unittest.TestCase):
    def test_cached_smoother_and_state_size(self):
        h = [1,2,3,8,19,32]
        x = torch.linspace(.02,5.,96*5,dtype=torch.float64).reshape(5,96)
        seen = torch.ones_like(x)
        base = x[:, :len(h)]
        old = PGSC(288)
        old.season.fitted.fill_(True)  # zero daily harmonics for the reference calculation
        prior = old.features(x,seen,base,torch.arange(5),h)
        lite = PGSCLite(96,h)
        z = lite.features(x,seen,base)
        torch.testing.assert_close(z[...,0],prior[...,0],atol=1.e-12,rtol=0)
        self.assertEqual(sum(t.numel() for t in lite.state_dict().values()),2)
        torch.testing.assert_close(lite.kernel.sum(0),torch.ones(len(h),dtype=torch.float64))

    def test_sparse_lead_queries_and_reloaded_coefficients(self):
        x = torch.arange(288,dtype=torch.float64).view(3,96)/100
        seen = torch.ones_like(x)
        h = torch.arange(1,21)
        base = x[:, :20]
        full = PGSCLite(96,h)
        full.coef.copy_(torch.tensor([.2,.5]))
        pred = full(x,seen,base)
        subset = [3,18,0,9]
        narrow = PGSCLite(96,h[subset])
        narrow.load_state_dict(full.state_dict())
        torch.testing.assert_close(narrow(x,seen,base[:,subset]),pred[:,subset])
        self.assertTrue((pred>=0.).all())

    def test_fallback_and_invalid_inputs(self):
        layer = PGSCLite(96,[1,5])
        x = torch.arange(192).reshape(2,96).float()
        seen = torch.ones_like(x)
        base = torch.ones(2,2)
        torch.testing.assert_close(layer(x,seen,base),base)
        seen[0,-1]=0
        seen[1,:-1]=0
        layer.coef.fill_(2.)
        torch.testing.assert_close(layer(x,seen,base),base)
        with self.assertRaises(ValueError):
            layer(x,seen,base[:,:1])
        with self.assertRaises(ValueError):
            PGSCLite(96,[0])

    def test_constant_history_and_zero_residual(self):
        x = torch.full((3,96),.5,dtype=torch.float64)
        b = x[:,:5]
        lite = PGSCLite(96,range(1,6))
        lite.coef.fill_(1.)
        torch.testing.assert_close(lite(x,torch.ones_like(x),b),b,rtol=0,atol=1.e-12)

    def test_validation_weighting(self):
        records = [dict(horizon=h,strength=a,relative_loss=loss)
                   for a in GRID for h,loss in [(5,.9),(20,1.2)]]
        np.testing.assert_allclose(list(selection_scores(records).values()),np.ones(len(GRID)))
