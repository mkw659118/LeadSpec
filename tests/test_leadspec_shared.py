import unittest
import numpy as np
import torch

from layers.LeadSpecResponse import TrialCalibration
from modules.LeadSpecShared import SharedCalibration, load_shared
from exp import exp_leadspec_shared as s
from exp.exp_leadspec_response_checks import by_time
from configs.LeadSpecARCConfig import PROJECT_ROOT


class SharedReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_ridge_is_weight_energy(self):
        for h in [5,20]:
            w=np.array([.18,.6,-.35,.24])
            a,b=s.raw(w,h).reshape(2,2)
            cur=a+b/np.arange(1,h+1.)[:,None]
            np.testing.assert_allclose(np.square(cur).sum(1).mean(),w@w,atol=1.e-14)
            x=np.random.default_rng(11).normal(size=(12,h,2))
            z=np.concatenate([x,x/np.arange(1,h+1.)[:,None]],axis=-1)
            np.testing.assert_allclose(s.standard(z)@w,z@s.raw(w,h),atol=1.e-14)

    def test_same_reference_on_partial_query(self):
        x=torch.rand(18,96)
        for h in [5,20]:
            cal=SharedCalibration(h)
            q=torch.arange(1,h+1.)
            ref=cal.smooth(x,q)
            torch.testing.assert_close(ref,TrialCalibration("arc",2,True).signals(x,q)[0])
            torch.testing.assert_close(ref[:,[0,-1]],cal.smooth(x,q[[0,-1]]))
            torch.testing.assert_close(ref,ref[:,:1].expand_as(ref))
            with self.assertRaises(ValueError):
                cal.smooth(x,[h+1])

    def test_validity_and_constant(self):
        x=torch.ones(6,96)
        cal=SharedCalibration(5)
        cal.coef.copy_(torch.tensor([[.2,.3],[.1,.05]]))
        torch.testing.assert_close(cal.smooth(x,[1,5]),torch.ones(6,2,dtype=torch.double))
        m=torch.ones_like(x);m[:,-1]=0.
        base=torch.rand(6,5,dtype=torch.double)
        torch.testing.assert_close(cal(x,m,base,torch.arange(1.,6.)),base)

    @torch.no_grad()
    def test_all_frozen_seeds(self):
        target=PROJECT_ROOT/'results/leadspec_shared'
        if not (target/'verified.json').exists():
            self.skipTest('Run the shared-reference study before this integration test')
        for ds,h in s.TASKS:
            data=s.old.backbone.dataset(ds,h)
            x,seen,y,mask=s.old.block(data,2400,3000,data.factor)
            q=torch.arange(1.,h+1.)
            for seed in s.SEEDS:
                model=load_shared(ds,h,seed)
                result=model(x,seen,q)
                pred=(result.numpy()*data.factor).astype("f")
                with np.load(target/'predictions'/(s.old.code(ds,h,seed)+'.npz')) as f:
                    np.testing.assert_allclose(by_time(pred),by_time(f['candidate']),rtol=1.e-5,atol=1.e-9)
                    a=s.old.prior.metrics(by_time(y),by_time(pred/data.factor))
                    b=s.old.prior.metrics(by_time(y),by_time(f['candidate']/data.factor))
                    np.testing.assert_allclose(a,b,rtol=0.,atol=1e-6)

if __name__=='__main__':
    unittest.main()

