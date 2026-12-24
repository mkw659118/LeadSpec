import unittest

import numpy as np
import pandas as pd
import torch

from configs.LeadSpecConfig import HORIZONS, TASKS,SEEDS
from configs.LeadWeightConfig import NEW,OLD, MODELS,CANDIDATES,ALL,SHAPES,ablations
from exp.exp_lead_weight import fit_readouts,numpy_predict,select
from exp.exp_calibration_schedule import schedules
from layers.LeadSpec import LeadSpecCalibration
from layers.LeadWeight import LeadWeightCalibration,bases
from modules.LeadWeight import LeadWeight
from run_train import _parse_args


class WeightStudyTest(unittest.TestCase):
    def setUp(self):
        self.q = torch.tensor([5,1,3.])
        g = torch.Generator().manual_seed(320)
        self.flow = torch.rand(12,96,generator=g)
        self.mask = torch.ones_like(self.flow)
        self.mask[0,-1] = 0
        self.mask[1,:-1] = 0
        self.t = torch.rand(12,3,generator=g).double()

    def test_normalization_and_linear_control(self):
        for h in (*HORIZONS,13):
            bank = bases(h)
            inv = bank["inverse"]
            np.testing.assert_array_equal(bank["linear"],schedules(h)["linear"])
            for f in bank.values():
                self.assertTrue(np.all(np.diff(f)<0))
                np.testing.assert_allclose([f.mean(),f.std()],[inv.mean(),inv.std()],rtol=1.e-13)
        with self.assertRaises(ValueError):
            bases(1)

    def test_original_compatibility_and_lead_subsets(self):
        old = LeadSpecCalibration()
        old.coef.copy_(torch.tensor([[.4,-.1],[.75,.5]]))
        model = LeadWeightCalibration(5,"inverse","inverse")
        model.coef.copy_(old.coef)
        args = self.flow,self.mask,self.t,self.q
        torch.testing.assert_close(old(*args),model(*args),atol=1.e-13,rtol=1.e-13)
        for name,(bg,loc) in CANDIDATES.items():
            layer = LeadWeightCalibration(5,bg,loc)
            layer.coef.copy_(old.coef)
            out = layer(*args)
            torch.testing.assert_close(out[:2],self.t[:2],atol=0.,rtol=0.)
            torch.testing.assert_close(old.smooth(self.flow,self.q),layer.smooth(self.flow,self.q),atol=0.,rtol=0.)
            for i in range(len(self.q)):
                v = layer(self.flow,self.mask,self.t[:,i:i+1],self.q[i:i+1])
                torch.testing.assert_close(out[:,i:i+1],v,atol=1.e-13,rtol=1.e-13)
            self.assertEqual(layer.coef.numel(),4)
            for bad in ([5,1,6],[2,0,3],[.5,2,4]):
                with self.assertRaises(ValueError):
                    layer(self.flow,self.mask,self.t,bad)

    def test_full_readout_numpy_and_mixed_roles(self):
        q = torch.arange(1.,6)
        t = torch.ones(len(self.flow),5,dtype=torch.double)
        base = LeadSpecCalibration()
        z = base.features(self.flow,self.mask,t,base.smooth(self.flow,q))
        coef = [.45,.25,-.44,.51]
        for m in CANDIDATES:
            actual = LeadWeight(m,5).set_coefficients(coef).calibration(self.flow,self.mask,t,q)
            expected = numpy_predict(t.numpy(),z.numpy(),bases(5),CANDIDATES[m],coef)
            np.testing.assert_allclose(actual.numpy(),expected,atol=1.e-13)

    def test_ablation_fits_do_not_reuse_full_coefficients(self):
        rng = np.random.default_rng(340)
        t,y = rng.normal(size=(2,90,5))
        z = rng.normal(size=(90,5,2))
        fitted = fit_readouts(z,y,t,np.ones_like(t,bool),5)
        self.assertEqual(set(fitted),set(NEW))
        self.assertFalse(set(NEW)&set(OLD))
        self.assertEqual(len(NEW),43)
        for name,(_,_,keep) in MODELS.items():
            self.assertTrue((np.delete(fitted[name],keep)==0.).all())
        self.assertNotEqual(fitted["vary_bg_sqrt"][:3],fitted["sqrt"][:3])
        for m in SHAPES:
            self.assertTrue(set(ablations(m).values())<=set(ALL))

    def test_preselected_minimum_gain(self):
        rows=[]
        for ds,h in TASKS:
            for s in SEEDS:
                for m in SHAPES:
                    a,b = {"sqrt":(.95,.95),"linear":(1.,1.2),"inverse":(1.1,1.),
                           "log":(.7,1.01 if h==5 else .7)}.get(m,(1.2,1.2))
                    rows.append(dict(dataset=ds,horizon=h,seed=s,variant=m,targets=300,NMAE=a,NRMSE=b))
        df = pd.DataFrame(rows)
        self.assertEqual(select(df)["selected"],"sqrt")
        with self.assertRaises(ValueError):
            select(df.iloc[:-1])

    def test_entry_and_frozen_tqd(self):
        cfg = _parse_args(["--mode","weight-study"])
        self.assertEqual(cfg.output_dir.name,"leadspec_weight_study")
        self.assertEqual(cfg.study_stage,"plan")
        self.assertNotEqual(cfg.output_dir,_parse_args(["--mode","leadspec"]).output_dir)
        model = LeadWeight("sqrt",5)
        self.assertFalse(any(p.requires_grad for p in model.tqd.parameters()))
        job = {"horizon":5,"weights":{"sqrt":[.1,.3,.2,.5]}}
        loaded = LeadWeight.from_job(job,"sqrt",tqd=model.tqd)
        self.assertIs(loaded.tqd,model.tqd)
        self.assertFalse(loaded.training)
        self.assertEqual(loaded.calibration.coef.tolist(),[[.1,.3],[.2,.5]])
