"""Integration tests for the portable protocol; does not train new models."""
import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from configs import LeadSpecBackbonesConfig as c
from exp import exp_leadspec_backbone_data as data
from exp.exp_leadspec_backbones import plan, split_shard
from exp.exp_leadspec_backbone_report import paired, report
from modules.LeadSpecBackbones import correct


class TestLeadSpecBackbones(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grid_and_sharding(self):
        sig,p,jobs=plan(False)
        self.assertEqual(len(set(jobs)),200)
        self.assertEqual(sum((x in c.TRANSFER)*3+(x!="TQD") for x,*_ in jobs),400)
        self.assertEqual(sorted(jobs),sorted(sum((jobs[i::3] for i in range(3)),[])))
        self.assertNotEqual(sig,plan(True)[0])
        for text in ("2/2","1/0","-1/3","bad"):
            with self.assertRaises(ValueError):
                split_shard(text)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                report(Path(tmp),jobs,sig,False)
            self.assertFalse((Path(tmp)/"Table_II.tex").exists())

    def test_train_separation(self):
        for ds in c.DATASETS:
            values,seen=data.series(ds)
            for h in c.HORIZONS:
                for cut,end in c.FOLDS:
                    stop=cut-150
                    self.assertLessEqual(end,c.SPLITS[0])
                    scale=data.scale_at(ds,stop)
                    self.assertEqual(scale,values[:stop][seen[:stop]].mean())
                    x,_,_=data.training(ds,h,stop,scale)
                    self.assertEqual(x.shape,(stop-c.HISTORY-h+1,c.HISTORY))
                    x,_,y,m=data.windows(ds,h,cut,end,scale)
                    self.assertEqual(len(x),end-cut-h+1)
                    self.assertEqual(x.shape[1],96)
                    valid=np.flatnonzero(m[:,0])
                    np.testing.assert_allclose(y[valid,0]*scale,values[cut+valid,0])
                    np.testing.assert_allclose(x[valid,-1].numpy()*scale,values[cut+valid-1,0],rtol=2.e-7)
                _,_,_,truth,mask=data.test_grid(ds,h)
                self.assertEqual(truth.shape,(601-h,h))
                self.assertTrue(mask.all())

    def test_alignment_not_flattening(self):
        truth=np.array([[1.,2.],[2.,3.]])
        pred=np.array([[1.,1.],[3.,3.]])
        metrics,idx,y,p=data.score(truth,pred,np.ones_like(pred,dtype=bool))
        np.testing.assert_array_equal(idx,[0,1,2])
        np.testing.assert_allclose(y,p)
        self.assertEqual(metrics["NMAE"],0)
        self.assertEqual(metrics["NRMSE"],0)
        self.assertAlmostEqual(metrics["COS"],1,places=7)

    def test_paired_ratios(self):
        row=lambda a:dict(NMAE=a,NRMSE=a,COS=0.5)
        p=paired("mean",5,"DLinear",[row(.5),row(.75)],[row(.25),row(.75)])
        self.assertAlmostEqual(p["gain_NMAE_pct"],20.)
        self.assertEqual(p["wins_NMAE"],1)

    def test_missing_history_fallback(self):
        x=torch.ones(3,96)
        m=torch.zeros_like(x)
        m[0,-1]=1
        m[1,:-1]=1
        base=torch.ones(3,5)*2
        pred=correct(x,m,base,[1,2,3,4])
        np.testing.assert_array_equal(base.numpy(),pred)

    def test_all_published_tqd_pairs(self):
        # Full agreement with the locked model is a prerequisite for replacing its backbone.
        data.check_inputs()
        for d in c.DATASETS:
            for h in c.HORIZONS:
                for s in c.SEEDS:
                    with np.load(c.INPUT/("%s_H%d_seed%d.npz"%(d,h,s)),allow_pickle=False) as ar:
                        _,v=data.evaluate(d,h,"TQD",ar)
                    self.assertEqual(v["fold_coef"].shape,(3,4))
                    self.assertEqual(v["target"].tolist(),list(range(2400,3000)))


if __name__=="__main__":
    unittest.main()
