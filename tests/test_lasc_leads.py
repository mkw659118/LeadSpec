"""Invariants for the single-head decomposition study. All data here are synthetic."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from exp.exp_lasc_leads import (FIXED, HOLD, Q, eval_split, features, fit, per_lead, prefix,
                                prepare, response)
from exp.exp_lasc_leads_report import choose
from exp.exp_lasc_measure import score
from exp.exp_lasc_simple import design


class LeadStudyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(24)
        self.a = prepare(dict(x=rng.random((38, 96)), b=rng.random((38, 20)),
                              m=rng.random((38, 20)) > .1, y=rng.random((38, 20)), k=3.5))

    def test_filter_controls_isolate_only_cutoff(self):
        a = self.a
        reference = design(a["x"], a["b"])
        np.testing.assert_allclose(features(a, "spectral6"), reference)
        for tag in FIXED:
            col = int(tag[5:]) - 1
            phi = features(a, tag)
            np.testing.assert_allclose(phi[:, :, :2], np.repeat(reference[:, col:col+1, :2], 20, 1))
            np.testing.assert_allclose(phi[:, :, 2:4], phi[:, :, :2]*(2*np.log(Q)/np.log(20)-1)[None,:,None])
            np.testing.assert_allclose(phi[:, :, 4:], phi[:, :, :2]*a["gap"][..., None])
        np.testing.assert_allclose(features(a, "reverse")[:, :, :2], reference[:, ::-1, :2])
        np.testing.assert_array_equal(response(a["omega"], "hard"),
                                      response(a["omega"], "spectral6") >= .5)
        np.testing.assert_allclose(features(a, "p2"), reference)

    def test_unseen_lead_labels_cannot_affect_fit(self):
        for seen in HOLD.values():
            phi = features(self.a, "spectral6")
            coef, n = fit(self.a, phi, seen)
            other = dict(self.a, y=self.a["y"].copy())
            other["y"][:, ~np.isin(Q, seen)] = 1.e8
            check, count = fit(other, phi, seen)
            self.assertEqual(count, n)
            np.testing.assert_array_equal(check, coef)

    def test_selection_uses_validation_only(self):
        data = [dict(ds="x", col=2, validation={k:[[i, 1], [i, 1]] for i,k in enumerate(FIXED)})]
        pick, _ = choose(data, "all")
        self.assertEqual(set(pick.values()), {FIXED[0]})
        data[0]["main"] = {k: [[10-i, 1], [10-i, 1]] for i,k in enumerate(FIXED)}
        self.assertEqual(choose(data, "all")[0], pick)

    def test_common_targets_and_original_window_scores(self):
        n = 60
        x = torch.ones(n, 96)
        y = np.arange(n)[:, None] + Q[None, :]
        mask = y <= n
        mask[5, 15] = False
        with patch("exp.exp_lasc_leads.windows", return_value=(x, x, y.astype(float), mask)), \
             patch("exp.exp_lasc_leads.predict", return_value=torch.tensor(y)):
            a = eval_split(type("Dummy", (), {"factor": .1}), None, "test")
        self.assertEqual(len(a["indices"]), n-20)
        np.testing.assert_array_equal(per_lead(a, a["b"], Q), np.zeros((20, 2)))
        cropped = {k: a[k][:-4] for k in ("y", "m")}
        cropped["k"] = a["k"]
        for h in (5, 20):
            ref = score(cropped, {"mock": (a["b"]+3.)[:-4]}, {}, hs=(h,))[0]
            np.testing.assert_allclose(prefix(a, a["b"]+3., h), [ref["window"], ref["wrmse"]])


if __name__ == "__main__":
    unittest.main()
