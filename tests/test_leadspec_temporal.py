"""Check the temporal-only grid and interface without retraining the main study."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from configs import LeadSpecBackbonesConfig as c
from configs import LeadSpecTemporalConfig as t
from exp import exp_leadspec_backbone_train as engine
from exp.exp_leadspec_backbone_report import main_tex
from exp.exp_leadspec_temporal import plan, temporal_factory, summarize
from modules.LeadSpecTemporal import make_temporal


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_scope_and_no_partial_table(self):
        key, p, jobs = plan()
        self.assertEqual(len(set(jobs)),120)
        self.assertEqual({j[0] for j in jobs},{"NLinear","PMDformer","HMformer"})
        self.assertEqual(p["paired"],[])
        self.assertEqual(len(plan(True)[2]),12)
        self.assertNotEqual(key,plan(True)[0])
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                summarize(Path(tmp),key,p,jobs)
            self.assertFalse((Path(tmp)/"Table_II.tex").exists())

    def test_frozen_factory_is_restored(self):
        original=engine.make_backbone
        with self.assertRaises(ValueError):
            with temporal_factory():
                self.assertIs(engine.make_backbone,make_temporal)
                engine.make_backbone("TimesNet",5)
        self.assertIs(engine.make_backbone,original)

    def test_nlinear_endpoint_and_horizons(self):
        x=torch.rand(3,96,1)
        for h in c.HORIZONS:
            m=make_temporal("NLinear",h)
            torch.testing.assert_close(m(x+2),m(x)+2)
            with torch.no_grad():
                m.Linear.weight.zero_()
                m.Linear.bias.zero_()
            torch.testing.assert_close(m(x),x[:,-1:,:].expand(-1,h,-1))

    def test_extra_baselines_are_separate(self):
        labels=(*t.EXISTING,*t.MODELS)
        scores={(d,h,m):dict.fromkeys(c.METRICS,0.5) for d in c.DATASETS for h in c.HORIZONS
                for m in (*labels,"TQD","TQD + LeadSpec")}
        rendered=main_tex(scores,False,labels)
        for name in labels:
            self.assertIn(name,rendered)
        for name in ("TimesNet","FEDformer"):
            self.assertNotIn(name,rendered)
        self.assertIn("FEDformer",c.BACKBONES)


if __name__=="__main__":
    unittest.main()
