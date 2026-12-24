"""Lead query and data-boundary tests for the lightweight spectral alternatives."""
import unittest
import numpy as np

from exp.exp_lasc_leads import prepare, features, corrected
from exp.exp_lead_search import evaluate, select, ALL
from exp.exp_lasc_measure import score
from layers.LeadSpectrum import LeadSpectrum, FAMILIES, CANDIDATES


class SpectrumTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27)
        self.x = rng.lognormal(size=(13,96))
        self.b = rng.random((13,20))
        self.study = LeadSpectrum(self.x, self.b)

    def test_lasc_and_crossed_ablation(self):
        a = prepare(dict(x=self.x,b=self.b))
        for c in (None,1,5,10,20):
            key = "spectral6" if c is None else "fixed"+str(c)
            expected = features(a,key)
            np.testing.assert_allclose(self.study.features("lasc6", c), expected, atol=1e-12)
            np.testing.assert_allclose(self.study.features("split4", c),
                                       expected[:,:,[0,1,4,5]], atol=1e-12)

    def test_query_and_fixed_filter(self):
        indices = [19,2,1,0,2,13]
        sliced = LeadSpectrum(self.x,self.b[:,indices],np.asarray(indices)+1)
        for name in FAMILIES:
            full = self.study.features(name)
            self.assertEqual(full.shape, (13,20,int(name[-1])))
            np.testing.assert_allclose(sliced.features(name),full[:,indices],atol=1.e-12)
            for c in (1,5,10,20):
                fixed = self.study.features(name,c)
                np.testing.assert_allclose(fixed[:,c-1],full[:,c-1],atol=1.e-12)

    def test_energy_conservation_and_missing_data(self):
        pair = self.study.features("energy2")
        total = np.broadcast_to(np.var(self.x,1,keepdims=True),self.b.shape)
        np.testing.assert_allclose((pair**2).sum(-1), total, atol=1.e-12)
        seen = np.ones_like(self.x)
        seen[0,-1] = 0.
        seen[1,:-1] = 0.
        for name in FAMILIES:
            z = self.study.features(name)
            p = corrected(dict(b=self.b,s=seen),z,np.ones(z.shape[-1]))
            np.testing.assert_array_equal(p[:2],self.b[:2])
            self.assertTrue((p>=0).all())
            self.assertTrue((abs(p-self.b)<=.15*(self.b+.1)+1e-12).all())
            self.assertTrue(np.isfinite(LeadSpectrum(np.ones_like(self.x),self.b).features(name)).all())

    def test_lock_excludes_test_data(self):
        rows=[dict(task=(ds,),val={name:[[1.,2.],[1.,2.]] for name in ALL})
              for ds in ("abilene","geant")]
        rows[0]["val"]["band6"]=[[.8,1.5],[.8,1.5]]
        rows[1]["val"]["duration6"]=[[.7,2.1],[.7,2.1]]
        lock,table=select(rows)
        self.assertEqual(lock["primary"], "band6")
        self.assertEqual(lock["nmae_only"], "duration6")
        rows[0]["test"]={name:0 for name in CANDIDATES}
        self.assertEqual(lock, select(rows)[0])

    def test_window_boundaries_match_historical_scorer(self):
        for size in (300,600):
            y = np.arange(size)[:,None] + np.arange(1,21)
            b = y.astype(float)
            b[y==size] += 10.
            a = dict(y=y,b=b,k=1.,m=y<=size)
            expected = {k:a[k][:-4] for k in ("y","b","m")}
            expected["k"] = 1.
            old = score(expected,{"test":b[:-4]},{},hs=(5,20))
            out = evaluate(a,None,"base",None)
            np.testing.assert_allclose(out, [[v["window"],v["wrmse"]] for v in old])
            self.assertGreater(out[0][0],0)
            with self.assertRaises(ValueError):
                evaluate(expected,None,"base",None)


if __name__ == "__main__":
    unittest.main()
