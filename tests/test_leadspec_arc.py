"""ARC estimator, CLI and deployment checks. Do not train a backbone."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from run_train import _parse_args
from configs.LeadSpecARCConfig import NAME, MODE, OLD, OUT
from configs.LeadSpecConfig import STUDY_DIR
from modules.LeadSpecARC import LeadSpecARC, assemble, estimate_fold
from exp import exp_leadspec_arc as a


class TestARC(unittest.TestCase):
    def test_cli(self):
        study = _parse_args(["--mode", MODE, "--study-stage", "full"])
        self.assertEqual((study.variant, study.output_dir), (NAME, OUT))
        job = _parse_args(["--mode", "train", "--variant", "LeadSpec-v2"])
        self.assertEqual((job.dataset, job.horizon, job.seed, job.history), ("abilene",5,2026,96))
        self.assertEqual(_parse_args(["--mode","leadspec"]).output_dir, STUDY_DIR)
        self.assertEqual(_parse_args(["--mode","train","--variant","LeadSpec"]).variant, "LeadSpec")
        with patch("sys.stderr"):
            for opts in [["--mode",MODE,"--output-dir",str(OLD)],
                         ["--mode","train","--variant",NAME,"--horizon","10"]]:
                with self.assertRaises(SystemExit):
                    _parse_args(opts)

    def test_cross_estimator(self):
        np.testing.assert_equal(assemble([1.,2.],[3.,4.,5.,6.]), [1,4,2,6])
        np.testing.assert_equal(assemble([1],[2,3]), [1,3])
        with self.assertRaises(ValueError):
            assemble([0.,1.],[2.,3.])
        with self.assertRaises(ValueError):
            assemble([0.,float("inf")],[2.,3.,4.,5.])

    def test_estimate_with_and_without_cache(self):
        rng = np.random.default_rng(3)
        Z = rng.normal(size=(30,5,4))
        t = rng.random((30,5))
        truth = rng.random((30,5))
        ok = np.ones_like(t,dtype=bool)
        f = a.old.six.fit_readouts
        j = f(Z,truth,t,ok,True)
        lev = f(Z[..., ::2],truth,t,ok,True)
        target = assemble(lev[0],j[0])
        np.testing.assert_allclose(estimate_fold(Z,truth,t,ok)[0],target)
        with patch("exp.exp_pgsc6_variants.fit_readouts",side_effect=AssertionError("cache missed")):
            np.testing.assert_allclose(estimate_fold(Z,truth,t,ok,joint=j,level=lev)[0],target)

    def test_prediction(self):
        net = LeadSpecARC().set_estimates([.15,-.02],[-.08,.3,.4,.07]).eval()
        x = torch.rand((7,96),generator=torch.Generator().manual_seed(4))
        s = torch.ones_like(x)
        s[1,-1] = 0
        q = torch.arange(1,21).float()
        with torch.no_grad():
            p,t = net(x,s,q,return_base=True)
            b = net.calibration.smooth(x,q)
            h = q.double()
            expected = (t + (.15-.02/h)*(b-t) + (.3+.07/h)*(x[:,[-1]]-b)).clamp_min(0.)
            expected[1] = t[1]
            torch.testing.assert_close(p,expected,rtol=0,atol=1.e-12)
        self.assertEqual(net.calibration.coef.numel(),4)

    def test_frozen_archive(self):
        ctx = a.context()
        for tag, coef in ctx["reference"].items():
            actual = a.standard(ctx["jobs"][a.old.code(*tag)])[NAME]
            np.testing.assert_allclose(actual,coef,rtol=0,atol=1.e-14)


if __name__ == "__main__":
    unittest.main()
