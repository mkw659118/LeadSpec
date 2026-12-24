"""Numerical and CLI invariants for the additive SASC experiment."""
import math
import unittest

import numpy as np
import torch

from configs.SASCConfig import ARCHIVE, STUDY_DIR, SASCConfig, SEEDS
from exp.exp_sasc import select_c, C_NAMES
from layers.LeadSpec import LeadSpecCalibration
from layers.SASC import SASCCalibration
from modules.SASC import SASC
from run_train import _parse_args, main


class SASCChecks(unittest.TestCase):
    def setUp(self):
        self.x = torch.rand(7, 96, generator=torch.Generator().manual_seed(711))
        self.q = torch.tensor([1., 2., 5., 20.])

    def test_scalar_reference_and_grid(self):
        x = self.x[0].double().numpy()
        l = len(x)
        z = np.log1p(x)
        omega = np.arange(1,l) * (np.pi/l)
        dct = np.cos(np.outer(np.arange(l)+.5, omega)) * math.sqrt(2/l)
        parts = np.stack([z[j:j+48] for j in (0,16,32,48)])
        padded = np.pad(parts - parts.mean(1,keepdims=True), ((0,0),(0,48)))
        amp = abs(padded @ dct)
        r = amp.mean(0) / (amp.mean(0) + amp.std(0) + 1e-8)
        d = (z-z.mean()) @ dct
        expected = []
        for h in self.q.tolist():
            g = 1/(1+(4*h*omega/(1+r))**2)
            expected.append(max(0, np.expm1(z.mean()+dct[-1]@(g*d))))
        layer = SASCCalibration()
        y = layer.smooth(self.x, self.q)
        np.testing.assert_allclose(y[0], expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(layer.smooth(self.x[:1], self.q.flip(0)), y[:1].flip(1))
        torch.testing.assert_close(layer.smooth(self.x, self.q, True).log1p(),
                                   y.log1p().mean(1,keepdim=True).expand_as(y))

    def test_zero_strength_and_fallback(self):
        base = LeadSpecCalibration()
        zero = SASCCalibration(beta=0.)
        self.assertIs(SASCCalibration.forward, LeadSpecCalibration.forward)
        self.assertIs(SASCCalibration.features, LeadSpecCalibration.features)
        torch.testing.assert_close(zero.smooth(self.x,self.q), base.smooth(self.x,self.q),
                                   atol=1e-12, rtol=1e-12)
        normal = SASCCalibration()
        r = normal.stability(self.x.double().log1p())
        self.assertTrue(((r>=0)&(r<=1)).all())
        self.assertGreater((r[1]-r[0]).abs().max().item(), 0.01)
        self.assertFalse(torch.allclose(normal.smooth(self.x,self.q), zero.smooth(self.x,self.q)))
        torch.testing.assert_close(normal.smooth(torch.ones_like(self.x), self.q),
                                   torch.ones(7,4,dtype=torch.double))
        for beta in (-.1,float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                SASCCalibration(beta=beta)

    def test_state_and_masks(self):
        model = SASC(SASCConfig(c=8,beta=.25)).set_coefficients([.25,.5,.2,-.1]).eval()
        seen = torch.ones_like(self.x)
        seen[0,-1] = 0
        seen[1,:-1] = 0
        y,b = model(self.x, seen, self.q, return_base=True)
        torch.testing.assert_close(y[:2],b[:2],atol=0,rtol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()),15128)
        self.assertEqual(model.calibration.coef.numel(),4)
        cp = SASC().eval()
        cp.load_state_dict(model.state_dict(),strict=True)
        torch.testing.assert_close(y,cp(self.x,seen,self.q),atol=0,rtol=0)
        self.assertTrue((y>=0).all())

    def test_validation_only(self):
        rows = [dict(horizon=h,variant=name,NRMSE=abs(c-(2 if h==5 else 8)))
                for h in (5,20) for c,name in C_NAMES.items() for _ in range(2*len(SEEDS))]
        self.assertEqual([x["c"] for x in select_c(rows).values()],[2.,8.])
        with self.assertRaises(ValueError):
            select_c(rows[:-1])

    def test_entry_and_archive_protection(self):
        a = _parse_args(["--mode","sasc","--study-stage","full"])
        self.assertEqual((a.output_dir,a.history,a.variant),(STUDY_DIR,96,"SASC"))
        t = _parse_args(["--mode","train","--variant","SASC","--sasc-c","8"])
        self.assertEqual((t.seed,t.sasc_c,t.sasc_beta),(2026,8.,1.))
        with self.assertRaisesRegex(ValueError,"Read-only"):
            main(["--mode","sasc","--study-stage","full","--output-dir",str(ARCHIVE/"windows")])


if __name__ == "__main__":
    unittest.main()
