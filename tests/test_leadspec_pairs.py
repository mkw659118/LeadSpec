"""Regression checks for the paired report, without changing any train/test caches."""
import unittest
from unittest.mock import patch

import numpy as np

from exp import exp_leadspec_paired as paired
from exp.exp_leadspec_paired_report import summary, latex
from run_train import _parse_args


class PairedTests(unittest.TestCase):
    def test_forward_folds_only(self):
        settings = _parse_args(["--mode","leadspec-paired","--pair-model","NLinear"])
        self.assertEqual(settings.study_stage,"full")
        with patch.object(paired.train,"get_split",return_value=1) as fit, \
             patch.object(paired.ds,"calibration",return_value=np.ones((3,4))) as head:
            paired.fit_oof(("NLinear","abilene",5,2026),None,"cpu","test")
            self.assertEqual([c.args[2:5] for c in fit.call_args_list],
                             [(750,900,1300),(1150,1300,1700),(1550,1700,2100)])
            self.assertEqual(set(head.call_args.args[-1]),{"oof_900","oof_1300","oof_1700"})
            with self.assertRaises(ValueError):
                paired.fit_oof(("PatchTST","abilene",5,2026),None,"cpu","test")
            self.assertEqual(fit.call_count,3)

    def test_balanced_rows_and_no_incomplete_means(self):
        samples={}
        for d,v in (("abilene",1.),("geant",3.)):
            for seed in paired.cfg.SEEDS:
                samples["TQD",d,5,seed]=dict(base_NMAE=v,calibrated_NMAE=1.,
                    base_NRMSE=1.,calibrated_NRMSE=1.2,base_COS=.2,calibrated_COS=.5)
        rows=summary(samples)
        self.assertEqual(len(rows),3)
        meanrow=next(r for r in rows if r["dataset"]=="mean")
        self.assertAlmostEqual(meanrow["drop_NMAE"],50.)
        self.assertAlmostEqual(meanrow["drop_NRMSE"],-20.)
        self.assertAlmostEqual(meanrow["delta_COS"],.3)
        self.assertEqual(meanrow["wins_both"],0)
        self.assertIn(r"-20.00\%",latex(rows))
        del samples["TQD","geant",5,2035]
        self.assertEqual([r["dataset"] for r in summary(samples)],["abilene"])

    def test_do_not_create_a_test_forecast_when_base_is_missing(self):
        with patch.object(paired.train,"folder",return_value=paired.OUTPUT/"not-a-real-job"), \
             patch.object(paired.train,"train_split") as fit:
            spec=dict(signature="test",protocol=dict(reference={"leadspec_temporal":"test"}))
            self.assertEqual(paired.finish(("NLinear","abilene",5,2026),"cpu",spec),"waiting")
            fit.assert_not_called()
