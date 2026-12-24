"""Mathematical, selection and archive checks for the five alternative filters."""
import unittest
from itertools import product

import numpy as np
import torch

from configs.LeadSpecConfig import TASKS, SEEDS
from configs.SASCConfig import ARCHIVE, STUDY_DIR
from exp.exp_spectral_study import GRID, select
from layers.LeadSpec import LeadSpecCalibration
from layers.EndpointResponse import EndpointResponse, LAWS
from modules.EndpointResponse import EndpointForecast
from layers.SpectralAlternatives import KINDS, SpectralFilter
from modules.SpectralAlternatives import SpectralAlternative
from run_train import _parse_args, main


class AlternativeChecks(unittest.TestCase):
    def setUp(self):
        self.x = torch.rand(5, 96, generator=torch.Generator().manual_seed(243))
        self.q = torch.tensor([1., 2., 5., 20.])

    def test_scalar_dct(self):
        x = np.log1p(self.x[0].double().numpy())
        omega = np.arange(1, 96) * np.pi / 96
        basis = np.cos(np.outer(np.arange(96)+.5, omega)) * np.sqrt(2/96)
        power = ((x-x.mean()) @ basis)**2
        persistence = power @ np.cos(omega) / (power.sum()+1e-8)
        sub = np.stack([x[i:i+48] for i in (0,16,32,48)])
        amp = np.abs((sub - sub.mean(1, keepdims=True)) @ basis[:48])
        r = amp.mean(0) / (amp.mean(0)+amp.std(0)+1e-8)
        for kind in KINDS:
            expected = []
            for h in self.q.tolist():
                lead = {"sqrt_lead": np.sqrt(h), "energy": h**(1.-persistence/2.)}.get(kind,h)
                scale = 4 * np.exp(r.mean()-r) if kind == "centered" else 4
                g = 1 / (1 + (omega * scale * lead)**2)
                k = 1/96 + basis @ (basis[-1] * g)
                if kind == "leave_last":
                    k[-1] = 0
                    k /= k.sum()
                level = k @ x
                if kind == "log_variance":
                    level += .5 * k @ (x - level)**2
                expected.append(np.expm1(level))
            layer = SpectralFilter(kind)
            y = layer.smooth(self.x, self.q)
            np.testing.assert_allclose(y[0], expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(layer.smooth(self.x[:1], self.q.flip(0)), y[:1].flip(1))
            fixed = layer.smooth(self.x,self.q,True)
            torch.testing.assert_close(fixed, fixed[:, :1].expand_as(fixed))

    def test_latest_is_excluded_only_in_level(self):
        layer = SpectralFilter("leave_last")
        changed = self.x.clone()
        changed[:, -1] += 5.
        level = layer.smooth(self.x,self.q)
        torch.testing.assert_close(level, layer.smooth(changed,self.q), rtol=0, atol=0)
        self.assertIs(SpectralFilter.forward, LeadSpecCalibration.forward)
        self.assertIs(SpectralFilter.features, LeadSpecCalibration.features)
        z1 = layer.features(self.x, torch.ones_like(self.x), torch.ones_like(level), level)
        z2 = layer.features(changed, torch.ones_like(changed), torch.ones_like(level), level)
        torch.testing.assert_close(z2[:,:,1] - z1[:,:,1], torch.full_like(level, 5.))

    def test_masks_constant_and_readout(self):
        seen = torch.ones_like(self.x)
        seen[0,-1] = 0
        seen[1,:-1] = 0
        for kind in KINDS:
            model = SpectralAlternative(kind, 8.).set_coefficients([.4,.2,.5,.7]).eval()
            self.assertEqual(model.calibration.coef.numel(), 4)
            self.assertEqual(sum(p.numel() for p in model.calibration.parameters()), 0)
            p, b = model(self.x, seen, self.q, return_base=True)
            torch.testing.assert_close(p[:2], b[:2], atol=0, rtol=0)
            torch.testing.assert_close(model.calibration.smooth(torch.ones_like(self.x), self.q),
                                       torch.ones_like(p))
            cp = {"tqd": model.tqd.state_dict(), "weights": {kind+"_c8": [.4,.2,.5,.7]}}
            loaded = SpectralAlternative.from_checkpoint(cp, kind, 8.)
            torch.testing.assert_close(p, loaded(self.x, seen, self.q), atol=0, rtol=0)

    def test_damping_laws_and_last_observation(self):
        x = np.log1p(self.x[0].double().numpy())
        omega = np.arange(1,96)*np.pi/96
        b = np.cos(np.outer(np.arange(96)+.5,omega))*np.sqrt(2/96)
        fixed = SpectralFilter("leave_last").smooth(self.x,self.q,True)
        torch.testing.assert_close(EndpointResponse("fixed_loo").smooth(self.x,self.q),fixed)
        changed = self.x.clone()
        changed[:,-1] += 100.
        for law in LAWS:
            layer = EndpointResponse(law)
            s = layer.smooth(self.x,self.q)
            torch.testing.assert_close(s, layer.smooth(changed,self.q),atol=0,rtol=0)
            if law == "fixed_loo":
                continue
            expected = []
            for h in self.q.int().tolist():
                d = (4*omega[:,None]*np.arange(1,h+1))**2
                g = {"heat":np.exp(-d[:,-1]),"cumulative":1/np.prod(1+d,axis=1),
                     "sum_penalty":1/(1+d.sum(axis=1))}[law]
                k = (1/96 + b @ (b[-1]*g))[:-1]
                expected.append(np.expm1(k @ x[:-1]/k.sum()))
            np.testing.assert_allclose(s[0],expected,atol=1e-12,rtol=1e-12)
        self.assertIs(EndpointForecast.forward,SpectralAlternative.forward)
        self.assertIs(EndpointResponse.forward,LeadSpecCalibration.forward)
        with self.assertRaises(ValueError):
            EndpointResponse("cumulative").smooth(self.x,[1,1.5])

    def test_validation_and_archive_guards(self):
        val = [dict(dataset=d, horizon=h, seed=s, variant=k, NRMSE=abs(c-(2 if h==5 else 8)),
                    NMAE=0 if method=="energy" else 1)
               for (d,h),s,(k,(method,c)) in product(TASKS, SEEDS, GRID.items())]
        r = select(val)
        self.assertEqual(r["c"]["5"]["leave_last"], 2.)
        self.assertEqual(r["c"]["20"]["leave_last"], 8.)
        self.assertEqual(r["winners"]["selected"]["pooled"], "energy")
        with self.assertRaises(ValueError):
            select(val + val[:1])
        self.assertEqual(_parse_args(["--mode","spectral-study"]).study_stage, "plan")
        for path in (ARCHIVE, STUDY_DIR):
            with self.assertRaisesRegex(ValueError, "Read-only"):
                main(["--mode","spectral-study","--study-stage","full","--output-dir",str(path)])


if __name__ == "__main__":
    unittest.main()
