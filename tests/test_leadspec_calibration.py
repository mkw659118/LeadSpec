import unittest

import numpy as np
import torch

from exp.exp_calibration_study import EPS, fit_fold, project
from layers.LeadSpec import LeadSpecCalibration
from layers.CalibrationStudy import StudyCalibration
from modules.CalibrationStudy import CalibratedLeadSpec
from run_train import _parse_args


class CalibrationStudyTest(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(477)
        self.x = torch.rand(9, 96, generator=rng)
        self.b = torch.rand(9, 3, generator=rng).double()
        self.q = torch.tensor([5, 1, 3])
        self.s = torch.ones_like(self.x)
        self.s[0,-1] = 0.
        self.s[1,:-1] = 0.

    def test_exact_formulas_and_mask(self):
        for name in ("hier", "incr"):
            layer = StudyCalibration(name,5)
            layer.coef.copy_(torch.tensor([[.4, .22], [.31, -.3]],dtype=torch.double))
            if name=="incr":
                layer.rho.copy_(torch.arange(1.,6.)/3)
            q = self.q.double()
            slow = LeadSpecCalibration().smooth(self.x, q)
            torch.testing.assert_close(layer.smooth(self.x,q), slow, atol=0.,rtol=0.)
            d = self.x[:,-1:].double()-self.b
            first = self.b+(.4+.31/q)*d
            ref = first if name=="hier" else self.b+layer.rho[self.q-1]*d
            expected = (first+(.22-.3/q)*(slow-ref)).clamp_min(0.)
            expected[:2] = self.b[:2]
            actual = layer(self.x,self.s,self.b,q)
            torch.testing.assert_close(actual,expected,atol=1e-13,rtol=1e-13)
            clone = StudyCalibration(name,5)
            clone.load_state_dict(layer.state_dict(),strict=True)
            torch.testing.assert_close(clone(self.x,self.s,self.b,q),actual,rtol=0.,atol=0.)

    def test_zero_projection_and_bad_indices(self):
        layer = StudyCalibration("incr",5)
        torch.testing.assert_close(layer(self.x,self.s,self.b,self.q),self.b)
        for v in ([1,4,6], [1,2,1.5], [1,2,0]):
            with self.assertRaises(ValueError):
                layer(self.x,self.s,self.b,v)

    def test_train_projection_with_mask(self):
        rng = np.random.default_rng(2)
        d = rng.standard_normal((120,5))
        d[:,0]=0.
        r = .6*d+rng.standard_normal((120,5))
        mask = rng.random((120,5))<.8
        rho = project(d,r,mask)
        r[~mask] = 200.
        np.testing.assert_array_equal(rho,project(d,r,mask))
        self.assertEqual(rho[0],0.)
        np.testing.assert_allclose(np.where(mask,d*(r-d*rho),0.).sum(0),EPS*rho,atol=1.e-11)
        self.assertEqual(np.ptp(project(d,r,mask,True)),0.)

    def test_repeated_targets_and_cancellation(self):
        from exp.exp_calibration_attribution import parts
        y = np.ones((2,2))
        p = np.array([[1., 2.],[0., 1.]])
        result = parts(y, p)
        for k in ("AE","SE"):
            self.assertAlmostEqual(result[k+"_before"],1./3)
            self.assertAlmostEqual(result[k+"_cancel"],1./3)
            self.assertAlmostEqual(result[k+"_after"],0.)

    def test_matched_schedule_retains_readout_and_projection(self):
        from exp.exp_calibration_schedule import schedules, predict
        for horizon in (5,20):
            f = 1./np.arange(1,horizon+1)
            basis = schedules(horizon)
            np.testing.assert_array_equal(basis["reverse"],f[::-1])
            np.testing.assert_allclose(np.diff(basis["linear"],2),0.,atol=1.e-13)
            for b in basis.values():
                np.testing.assert_allclose([b.mean(),b.std()],[f.mean(),f.std()])
        rng = np.random.default_rng(112)
        t,d,r = rng.standard_normal((3,9,20))
        rho = np.linspace(.1,.4,20)
        w = [.22,.1,.02,-.3]
        u,v=.22+.02*f,.1-.3*f
        for m,expected in (("hier",t+u*d+v*(r-u*d)),("incr",t+u*d+v*(r-rho*d)),
                           ("LeadSpec",t+u*r+v*(d-r))):
            np.testing.assert_allclose(predict(w,m,f,t,d,r,d-r,rho),expected.clip(0),atol=1e-13)

    def test_paired_resampling_preserves_identical_forecasts(self):
        from exp.exp_calibration_analysis import boot
        y = np.arange(1.,5.).reshape(2,2)
        p = np.broadcast_to(y+.25,(2,3,2,2))
        w = np.array([[1.,1.],[2.,0.],[0.,2.]])
        scores = boot(y,p,w)
        np.testing.assert_array_equal(scores[:,0],scores[:,1])
        self.assertAlmostEqual(scores[0,0,0],1./10.)
        self.assertAlmostEqual(scores[0,0,1],.5/np.sqrt(30.))

    def test_frozen_first_stage_and_ablation_restrictions(self):
        rng = np.random.default_rng(652)
        y,t,d,r = rng.standard_normal((4,80,5))
        endpoints = {k:r for k in ("dynamic", "fixed", "mean")}
        arch = {"last_only":[.15,.4],"no_anchor":[.6,.22]}
        f = fit_fold(y,np.ones(y.shape,bool),t,d,endpoints,arch)
        w = f["weights"]
        self.assertEqual(w["hier"][::2],arch["last_only"])
        self.assertEqual(w["hier_reverse"][1::2],arch["no_anchor"])
        self.assertEqual(w["incr_only"][::2],[0.,0.])
        self.assertEqual(w["hier_flat"][2:],[0.,0.])
        self.assertEqual(w["incr_flat"][2:],[0.,0.])
        self.assertEqual(f["rho"]["reverse"],f["rho"]["dynamic"][::-1])
        self.assertEqual(w["hier_fixed"],w["hier"])
        self.assertEqual(w["incr_mean"],w["incr"])

    def test_isolated_cli_and_frozen_base(self):
        args = _parse_args(["--mode","calibration-study"])
        self.assertEqual(args.output_dir.name,"calibration_study")
        self.assertEqual(args.study_stage,"plan")
        self.assertNotEqual(args.output_dir,_parse_args(["--mode","leadspec"]).output_dir)
        for m in ("hier","incr"):
            model = CalibratedLeadSpec(m,5)
            self.assertFalse(any(p.requires_grad for p in model.tqd.parameters()))
            self.assertEqual(model.calibration.coef.numel(),4)
