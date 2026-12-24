import unittest

import numpy as np
import torch

from exp.exp_datp_main import JOBS, batch_fn, newnet, predict
from exp.exp_datp_main_report import aggregate, reference


class DatpMainTest(unittest.TestCase):
    def test_overlap_counts_and_edges(self):
        # Predictions for the same time come from distinct origins and leads.
        raw = np.array([[1, 4, 5], [2, 9, 12], [10, 8, 3.]])
        np.testing.assert_array_equal(aggregate(raw), [1, 3, 8, 10, 3])
        with self.assertRaises(ValueError):
            aggregate(np.array([[np.nan]]))

    def test_complete_paper_grid(self):
        names, values = reference()
        self.assertEqual(len(JOBS), 40)
        self.assertEqual(len(set(JOBS)), 40)
        self.assertEqual(len(names), 12)
        self.assertEqual(len(values), 48)
        np.testing.assert_array_equal(values["abilene", 5, "DATP-Net"], [.5198, .5889, .6430])
        np.testing.assert_array_equal(values["geant", 20, "DATP-Net"], [.4939, .6138, .4529])

    def test_cached_batch_matches_tqd(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(2026)
            x = torch.rand(7, 96)
            s = torch.ones_like(x)
            net = newnet("TQD").eval()
            for h in (5, 20):
                q = torch.arange(1, h+1, dtype=torch.float32)
                torch.testing.assert_close(batch_fn(net, x, s, q)(slice(None)), predict(net, x, s, q))
            torch.testing.assert_close(batch_fn(net, x, s)(slice(None)), predict(net, x, s))
