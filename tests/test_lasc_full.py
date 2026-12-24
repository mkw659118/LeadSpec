"""Validation checks for parallel TQD fits and full-window reductions."""
import unittest

import numpy as np
import torch

from exp import exp_full_tqd as fast
from exp import exp_lasc_supplement as orig
from exp.exp_full_single import evaluate
from exp.exp_full_report import bootstrap
from exp.exp_lasc_leads import prefix
from layers.TemporalQueryDecoder import _time_inputs


class FullExperimentTest(unittest.TestCase):
    def test_independent_updates(self):
        # Include two different initial states and different learning rates.
        torch.manual_seed(4)
        nets = [orig.newnet("TQD"), orig.newnet("TQD")]
        mat = torch.stack([fast.pack(net) for net in nets])
        values = [torch.rand(32, 96) for _ in nets]
        flags = [torch.ones_like(row) for row in values]
        data = [torch.stack(v) for v in zip(*[_time_inputs(x, m, 1.) for x,m in zip(values,flags)])]
        y = torch.rand(2, 32, 20)
        masks = (torch.rand_like(y) > .2).float()
        data.extend([y, masks])
        rates = [.0005, .001]
        r = fast.Replicas(mat.clone(),data,fast.constants(nets[0],"cpu"))
        r.lr.copy_(torch.tensor(rates)[:,None])
        rng = torch.get_rng_state()
        drop = torch.nn.functional.dropout(torch.ones(32,256),.3,True)
        r.step(fast.corrections(32,"cpu")[0,0],torch.arange(32),drop)
        for k, net in enumerate(nets):
            opt = torch.optim.Adam(net.parameters(), lr=rates[k], weight_decay=.0001)
            torch.set_rng_state(rng)
            output = orig.batch_fn(net, values[k], flags[k])(torch.arange(32))
            loss = ((output-y[k]).abs()*masks[k]).sum()/masks[k].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            grad = torch.cat([p.grad.flatten() for p in net.parameters()])
            torch.testing.assert_close(grad, r.m[k]*10-mat[k]*.0001, atol=1.e-6, rtol=1.e-4)
            opt.step()
            torch.testing.assert_close(fast.pack(net),r.theta[k],atol=1.e-5,rtol=1.e-4)
            check = orig.newnet("TQD").eval()
            check.load_state_dict(fast.state(r.theta[k]))
            ref = orig.predict(check, values[k],flags[k])
            trial = fast.forward(r.theta,data[0],data[1],*r.const)[k]
            torch.testing.assert_close(ref,trial,rtol=1.e-5,atol=1.e-6)

    def test_group_lr_schedule(self):
        rates, plateau, bad = np.full(2,.001), np.full(2,np.inf), np.zeros(2,int)
        sched = [torch.optim.lr_scheduler.ReduceLROnPlateau(
            torch.optim.Adam([torch.ones(1,requires_grad=True)],lr=.001),patience=8,factor=.5)
            for _ in rates]
        for i in range(200):
            scores = np.array([.82+np.sin(i//7)*.11,1.-.00001*i])
            fast.schedule(rates,plateau,bad,scores)
            for k, obj in enumerate(sched):
                obj.step(float(scores[k]))
                self.assertEqual(rates[k], obj.optimizer.param_groups[0]["lr"])

    def test_order_and_dropout_with_final_partial_batch(self):
        torch.manual_seed(2027)
        perm, mask = fast.epoch_draw(1985)
        torch.manual_seed(2027)
        order = torch.randperm(1985)
        layer = torch.nn.Dropout(.3)
        ref = torch.cat([layer(torch.ones(len(i),256)) for i in order.split(32)])
        self.assertTrue(torch.equal(order,perm))
        self.assertTrue(torch.equal(ref,mask))

    def test_score_boundaries(self):
        origin = np.arange(600)[:,None]
        target = origin + np.arange(20)
        truth = (target+1).astype(float)
        valid = (target < 600) & (target != 320)
        pred = truth.copy()
        pred[target==599] += 1.
        a = dict(y=truth, m=valid, k=1.)
        for row in evaluate(a,dict(single_gate=pred)):
            self.assertGreater(row["NMAE"],0)
            np.testing.assert_allclose([row["NMAE"],row["NRMSE"]],prefix(a,pred,row["h"]))
            self.assertEqual(row["targets"],599)

    def test_resample_whole_paths_inside_network(self):
        weights = bootstrap([("a",0),("a",1),("g",1)])
        np.testing.assert_allclose(weights[:,2],1/3)
        np.testing.assert_allclose(weights[:,:2].sum(1),2/3)


if __name__ == "__main__":
    unittest.main()
