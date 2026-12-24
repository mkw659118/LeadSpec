import unittest

import numpy as np

from exp.exp_lead_distance import HORIZONS, FRESH, ARCHIVED
from exp.exp_lead_distance_eval import (split_leads,subset_fit,ref,setup,design,
                                        interventions,train_readouts,predict,all_names)
from run_train import _parse_args


class TestDistance(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(2037)
        self.y,self.t = g.normal(size=(2,52,10))
        self.z = g.normal(size=(52,10,2))
        self.mask = g.random((52,10))>.15

    def test_heldout_objective_matches_legacy_on_all_leads(self):
        a,cols = design(self.z,setup(10)["inverse"],"inverse")
        self.assertEqual(len(cols),4)
        actual = subset_fit(a,self.y,self.t,self.mask,np.ones(10,bool))
        expected, = ref.six.fit_readouts(a,self.y,self.t,self.mask,True,(.03,))
        np.testing.assert_allclose(actual,expected,rtol=1.e-12,atol=1.e-12)

    def test_training_cannot_use_excluded_columns(self):
        for mode in ("interpolate","extrapolate"):
            train,held = split_leads(10,mode)
            a = subset_fit(self.z,self.y,self.t,self.mask,train)
            y,t,z,m = [x.copy() for x in (self.y,self.t,self.z,self.mask)]
            y[:,held],t[:,held],z[:,held],m[:,held] = 1e6,123.,-500.,False
            b = subset_fit(z,y,t,m,train)
            np.testing.assert_array_equal(a,b)

    def test_held_out_distance_alignment(self):
        train,_ = split_leads(10,"extrapolate")
        actual = subset_fit(self.z,self.y,self.t,self.mask,train)
        expected, = ref.six.fit_readouts(self.z[:,:5],self.y[:,:5],self.t[:,:5],self.mask[:,:5],True,(.03,))
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
        for h in HORIZONS:
            train,test = split_leads(h,"interpolate")
            self.assertTrue(train[0] and train[-1] and test.any())
            self.assertTrue(np.all(train!=test))
            self.assertTrue(np.all((np.where(test)[0]+1)%2==0))

    def test_shift_changes_weights_only(self):
        folds = [(self.t,self.z,self.z,self.y,self.mask)]*3
        w = train_readouts(folds,10)["weights"]
        result = interventions(self.t,self.z,w,10)
        f = 1/np.arange(1.,11.)
        expected = predict(self.t,self.z,w["inverse"],f,np.flip(f))
        np.testing.assert_array_equal(result["loc_reversed"],expected)
        for j in range(1,10):
            x = np.roll(f,j)
            self.assertTrue((x!=f).all())
            np.testing.assert_array_equal(result["frozen_"+str(j)],predict(self.t,self.z,w["inverse"],x))
            np.testing.assert_array_equal(result["fit_"+str(j)],predict(self.t,self.z,w["fit_"+str(j)],x))

    def test_fixed_time_means_and_masks(self):
        for h in HORIZONS:
            bank = setup(h)
            np.testing.assert_array_equal(bank["reverse"],bank["inverse"][::-1])
            self.assertEqual(len(set(all_names(h))),len(all_names(h)))
        for key in ("static","constant","vary_bg","vary_loc"):
            _,axes = design(self.z,setup(10)[key],key)
            self.assertEqual(len(axes),2 if key in ("static","constant") else 3)

    def test_cli_uses_only_new_horizons(self):
        a = _parse_args(["--mode","lead-study"])
        self.assertEqual(a.study_stage,"plan")
        self.assertEqual(a.output_dir.name,"leadspec_lead_study")
        self.assertEqual(len(FRESH),40)
        self.assertFalse(set(k[1] for k in FRESH)&set(ARCHIVED))
