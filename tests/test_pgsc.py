import unittest
from types import SimpleNamespace

import numpy as np
import torch

from exp.exp_pgsc_folds import FOLDS, prefix
from exp.exp_pgsc_main import fit_gain
from layers.PGSC import PGSC


class PGSCTest(unittest.TestCase):
    def test_schedule_and_future_data_isolation(self):
        values = (np.arange(3000).reshape(-1,1)+1).astype(float)
        w = SimpleNamespace(values=values, observed=values>0, history=96, horizon=5)
        for cut,end in FOLDS:
            self.assertLessEqual(end,2100)
            self.assertLess(cut,end)
            original = prefix(w,cut)
            changed = SimpleNamespace(**vars(w))
            changed.values = values.copy()
            changed.values[cut:] += 1000
            other = prefix(changed,cut)
            self.assertEqual(original.factor, other.factor)
            self.assertEqual(original.factor, values[:cut-150].mean())
            np.testing.assert_array_equal(original.values, other.values)

    def test_agreement_cancellation_and_nonnegative(self):
        layer = PGSC(96)
        x = torch.ones((1,1,9),dtype=torch.float64)
        base = torch.ones((1,1),dtype=torch.float64)
        layer.readout[:,0].copy_(torch.tensor([-1.,0.,1.]))
        z = layer.calibrate(base,x)
        self.assertEqual(float(z["gate"]),0.)
        torch.testing.assert_close(z["prediction"],base)
        layer.readout[:,0].fill_(-2.)
        z = layer.calibrate(base,x)
        self.assertGreater(float(z["gate"]),.99)
        self.assertEqual(float(z["prediction"]),0.)
        layer.strength.zero_()
        torch.testing.assert_close(layer.calibrate(base,x)["prediction"],base)

    def test_invariance_to_requested_leads_and_missing_endpoint(self):
        layer = PGSC(96)
        layer.season.fitted.fill_(True)
        layer.readout.fill_(.1)
        x = torch.arange(288,dtype=torch.float64).view(3,96)/100
        s = torch.ones_like(x)
        s[-1,-1]=0
        base = torch.ones(3,20,dtype=x.dtype)
        starts = torch.arange(3)
        leads = torch.arange(1,21)
        a = layer(x,s,base,starts,leads)
        self.assertTrue(torch.isfinite(a["prediction"]).all())
        self.assertEqual(float(a["gate"][-1].sum()),0.)
        torch.testing.assert_close(a["prediction"][-1],base[-1])
        order = [12,1,0,18]
        b = layer(x,s,base[:,order],starts,leads[order])
        torch.testing.assert_close(b["prediction"],a["prediction"][:,order])
        with self.assertRaises(ValueError):
            layer(x,s,base[:,:1],starts,[0])

    def test_same_lowpass_as_original_spectrum(self):
        layer = PGSC(96)
        layer.season.fitted.fill_(True)
        layer.season.coef.copy_(torch.linspace(-.1,.2,6))
        x = torch.linspace(.1,4.,288,dtype=torch.float64).reshape(3,96)
        seen = torch.ones_like(x)
        base = x[:,:5]
        i,h = torch.arange(3),torch.arange(1,6)
        z = layer.features(x,seen,base,i,h)
        out = layer.season(x,seen,base,i,h)["spectral_prediction"]
        torch.testing.assert_close(base+z[...,0],out,rtol=0.,atol=1.e-12)

    def test_fit_ignores_invalid_truth_and_zero_error(self):
        rng = np.random.RandomState(11)
        x = rng.randn(20,5,9)
        t = np.ones((20,5))
        y = t+.1*x[...,0]
        m = np.ones_like(y,dtype=bool)
        m[4:8,1:]=False
        a = fit_gain(x,y,t,m)
        y[~m]=1.e12
        b = fit_gain(x,y,t,m)
        torch.testing.assert_close(a,b)
        self.assertGreater(a[0].item(),0.)
        torch.testing.assert_close(fit_gain(x,t,t,m),torch.zeros_like(a))
