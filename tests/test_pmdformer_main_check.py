"""PMDformer audit tests with generated windows. No server or model training required."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from script import check_pmdformer_main as main


class TestMainCheck(unittest.TestCase):
    def test_only_matching_seeds_and_table_values(self):
        def row(ds, seed, x):
            return dict(dataset=ds, seed=seed, horizon=5, NMAE=x, NRMSE=x, COS=1-x)
        rows = [row("abilene", 2026, .6), row("geant", 2027, .5)]
        self.assertEqual(main.comparisons(rows), [])
        rows += [row("geant", 2026, .4)]
        by_key = {(r["dataset"], r["metric"]): r for r in main.comparisons(rows)}
        m = by_key["mean", "NMAE"]
        self.assertEqual(m["paired_seeds"], 1)
        self.assertAlmostEqual(m["current"], .5)
        self.assertAlmostEqual(m["old_II"], .55450)
        self.assertAlmostEqual(m["old_III_base"], .51815)
        self.assertAlmostEqual(m["delta_II"], -.05450)
        self.assertAlmostEqual(m["delta_III"], -.01815)
        self.assertEqual(by_key["geant", "NMAE"]["old_III_base"], "")
        with self.assertRaises(ValueError):
            main.comparisons(rows+rows)

    def test_audit_does_not_train_or_use_independent_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(main.training, "learn", side_effect=AssertionError("trained")):
                job = (main.MODEL, "geant", 20, 2026)
                self.assertIsNone(main.check_one(None, job, root/"full", root/"own", True))
                self.assertFalse(list(root.iterdir()))

    def test_committed_score_matching_and_rejection(self):
        for h in (5, 20):
            with self.subTest(h=h), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ds, seed = "abilene", 2026
                job = (main.MODEL, ds, h, seed)
                args = SimpleNamespace(signature="test")
                base = root/"jobs"/main.describe_job(*job)
                work = base/"main"
                time = np.arange(3000, dtype="f")[:, None]+1
                y = time[2400+np.arange(601-h)[:, None]+np.arange(h), 0]
                valid = np.ones_like(y, dtype=bool)
                pred = (y+np.arange(h, dtype="f"))/2
                main.save_npz(work/"pred.npz", forecast=pred, scale=2., history=96, first_target=2400)
                meta = dict(run=args.signature, job=job, train_end=2100, val_end=2400, end=3000,
                            best_epoch=10, epochs=50, pred_sha256=main.sha(work/"pred.npz"))
                main.save_json(work/"done.json", meta)
                scores = main.data.score(y, pred*2, valid)[0]
                row = dict(model=main.MODEL, dataset=ds, horizon=h, seed=seed, variant=main.MODEL,
                           targets=600, **scores)
                def commit(stage, rows):
                    p = base/"scores"/(stage+".csv")
                    main.save_csv(p, rows)
                    main.save_json(p.with_suffix(".done.json"), dict(run=args.signature,
                        inputs={"main": main.sha(work/"done.json")}, files={stage: main.sha(p)}))
                def read_full():
                    return main.check_one(args, job, root, root/"cache", False)
                with patch.object(main.data, "test_grid", return_value=(2., None, None, y, valid)), \
                     patch.object(main.data, "series", return_value=(time, None)), \
                     patch.object(main.training, "learn", side_effect=AssertionError("trained")):
                    commit("main", [row])
                    self.assertEqual(read_full()["pair_verified"], 0)
                    commit("transfer", [dict(row, variant="PMDformer+LeadSpec", COS=.3), row])
                    self.assertEqual(read_full()["pair_verified"], 1)
                    self.assertEqual(read_full()["pair_max_abs_diff"], 0)
                    commit("transfer", [dict(row, NMAE=.99)])
                    with self.assertRaises(AssertionError):
                        read_full()
                    args.signature = "different"
                    with self.assertRaises(ValueError):
                        read_full()


if __name__ == "__main__":
    unittest.main()
