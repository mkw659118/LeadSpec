import unittest

import torch
from layers.PGSC import PGSC
from layers.PGSCCompact import PGSCCompact


class TestPGSCCompact(unittest.TestCase):
    def setUp(self):
        self.x = torch.linspace(.1,4.,96*4,dtype=torch.float64).reshape(4,96)
        self.seen = torch.ones_like(self.x)
        self.seen[0,-1] = 0
        self.base = self.x[:,4:10]
        self.idx = torch.arange(4)+2100
        self.leads = torch.tensor([20,3,4,1,8,5])
        self.ref = PGSC(96)
        self.ref.season.coef.copy_(torch.linspace(-.2,.2,6))
        self.ref.season.fitted.fill_(True)
        self.ref.readout.copy_(torch.linspace(-.3,.5,27).reshape(3,9))

    def test_nine_equals_original_open_gate(self):
        model = PGSCCompact(96,with_share=True)
        model.season.load_state_dict(self.ref.season.state_dict())
        model.coef.copy_(self.ref.readout.mean(0).reshape(3,3))
        args = self.x,self.seen,self.base,self.idx,self.leads
        z = self.ref.features(*args)
        expected = (self.base+(z@self.ref.readout.T).mean(-1)).clamp_min(0.)
        torch.testing.assert_close(model(*args),expected,rtol=0.,atol=1.e-12)
        self.assertEqual(model.coef.numel(),9)

    def test_six_has_no_energy_share_and_matches_six_features(self):
        model = PGSCCompact(96)
        model.season.load_state_dict(self.ref.season.state_dict())
        model.coef.copy_(self.ref.readout[0,:6].view(2,3))
        args = self.x,self.seen,self.base,self.idx,self.leads
        self.assertIsNone(model.bands(*args)[2])
        z = self.ref.features(*args)[...,:6]
        expected = (self.base+z@model.coef.flatten()).clamp_min(0.)
        p = model(*args)
        torch.testing.assert_close(p,expected,rtol=0.,atol=1.e-12)
        torch.testing.assert_close(p[0],self.base[0])
        self.assertEqual(model.coef.numel(),6)
        b = model(self.x,self.seen,self.base[:,[2,4]],self.idx,self.leads[[2,4]])
        torch.testing.assert_close(p[:,[2,4]],b)

    def test_missing_phase_and_bad_leads(self):
        model = PGSCCompact(96)
        with self.assertRaises(ValueError):
            model(self.x,self.seen,self.base,self.idx,self.leads)
        model.season.fitted.fill_(True)
        with self.assertRaises(ValueError):
            model(self.x,self.seen,self.base,self.idx,torch.zeros(6))
