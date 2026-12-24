import unittest
from unittest.mock import patch

import numpy as np
import torch

from exp import exp_pgsc6_water as water
from exp import exp_pgsc6_variants as variants
from exp.exp_pgsc6_eval import water_metrics
from exp.exp_pgsc_main import fit_gain
from layers.TemporalQueryDecoder import _time_inputs


class FullStudy(unittest.TestCase):
    def test_test_endpoints(self):
        self.assertEqual(water.SPLITS[-1],(227905,236665,245425))
        for h,n in ((8,1094),(72,120)):
            i = water.grid(water.TEST,water.END,h,True)
            self.assertEqual(len(i),n)
            self.assertTrue((np.diff(i)==h).all())
            self.assertLessEqual(i[-1]+h,water.END)
            self.assertEqual(i[0],water.TEST)
            previous = None
            for train,val,end in water.SPLITS:
                self.assertLess(train,val)
                self.assertLess(val,end)
                if previous is not None:
                    self.assertLessEqual(previous,val)
                previous = end

    def test_vectorised_tqd_equation(self):
        for h in (8,72):
            m = water.Batch(h,"cpu")
            data = torch.rand(len(m.p),4,360)
            a,b = _time_inputs(data.flatten(0,1),torch.ones_like(data.flatten(0,1)),1.)
            inputs = torch.cat([a,b],1).view(len(m.p),4,-1)
            result = m.forward(inputs)
            q = torch.arange(1,h+1).float()
            for j,flat in enumerate(m.p):
                net = water.decode(flat)
                x = data[j]
                torch.testing.assert_close(net(x,torch.ones_like(x),q)[0],result[j],rtol=2.e-5,atol=1.e-6)

    def test_independent_adam_step(self):
        m = water.Batch(8,"cpu")
        torch.manual_seed(42)
        data = torch.rand(len(m.p),32,47)
        # Dropout is disabled only in this comparison to make the same mask trivial.
        initial = m.p.detach().clone()
        with patch.object(water.F,"dropout",lambda x,*args,**kwargs:x):
            m.update(data,torch.ones(32))
            for j in (0,5,9):
                p = initial[j].clone().requires_grad_()
                opt = torch.optim.Adam([p],lr=.0005,weight_decay=.0001)
                before = m.p
                m.p = p.unsqueeze(0)
                m.n = 1
                (m.forward(data[j:j+1])-data[j:j+1,:,39:]).abs().mean().backward()
                torch.nn.utils.clip_grad_norm_([p],1.)
                opt.step()
                m.p = before
                m.n = len(before)
                torch.testing.assert_close(m.p[j],p,rtol=1.e-5,atol=1.e-6)

    def test_nonoverlap_cosine_is_per_window(self):
        y = np.array([[1.,2.,3.],[9.,8.,7.]])
        p = np.array([[1.,2.,3.],[7.,8.,9.]])
        self.assertAlmostEqual(water_metrics(y,p)[2],0.)

    def test_missing_is_causal_and_history_only(self):
        i = torch.arange(48)+96
        x = torch.arange(96).float()[None].expand(len(i),-1)+i[:,None]
        s = torch.ones_like(x)
        for kind in ("random","block"):
            filled,obs = variants.missing(x,s,i,kind,2026)
            self.assertTrue((filled<=x).all())
            self.assertTrue((filled[obs>0]==x[obs>0]).all())
            if kind=="random":
                self.assertTrue((obs[:-1,1:]==obs[1:,:-1]).all())
            else:
                self.assertTrue(((obs==0).sum(1)==19).all())
                for row in obs:
                    a = torch.where(row==0)[0]
                    self.assertEqual(int(a[-1]-a[0]),18)

    def test_rolling_regression_matches_frozen_code(self):
        rng = np.random.default_rng(2026)
        base = rng.random((42,5))
        z = rng.normal(size=(42,5,6))
        y = rng.random((42,5))
        mask = rng.random((42,5))>.1
        val = variants.fit_readouts(z,y,base,mask,True)[0]
        np.testing.assert_allclose(val,fit_gain(z,y,base,mask).numpy(),atol=1.e-10)

    def test_nonoverlap_regression_reduces_to_flat_plus_lead_loss(self):
        rng = np.random.default_rng(2026)
        b = rng.random((30,8))
        z = rng.normal(size=(30,8,6))
        y = rng.random((30,8))
        val = variants.fit_readouts(z,y,b,np.ones_like(y,dtype=bool),False)[0]
        mask = np.zeros((30*8,8),dtype=bool)
        mask[::8] = True
        be = np.zeros_like(mask,dtype=float)
        be[::8]=b
        ye = np.zeros_like(be)
        ye[::8]=y
        ze = np.zeros((*be.shape,6))
        ze[::8]=z
        np.testing.assert_allclose(val,fit_gain(ze,ye,be,mask).numpy(),atol=1.e-10)
