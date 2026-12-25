"""Publication and full-run compatibility checks. Only generated arrays in temp dirs."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from exp.leadspec_paper import training, runner
from exp.leadspec_paper.common import save_json, save_npz, sha, load_json
from script import reuse_pmdformer_main as sync


class TestPMDReuse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = SimpleNamespace(root=self.root/"full", signature="same", keep_weights=True,
                                   models=["TQD", "PMDformer"], seeds=range(2026, 2036))
        self.run.root.mkdir()
        self.plan = runner.jobs(self.run)
        self.number = 41
        self.job = self.plan[self.number-1]
        rel = sync.describe_job(*self.job)
        self.check = self.root/"check"
        self.cache = self.check/"cache"/self.run.signature
        self.src = self.cache/rel/"main"
        self.dst = self.run.root/"jobs"/rel/"main"
        self.src.mkdir(parents=True)
        self.pred = self.src/"pred.npz"
        self.best = self.src/"best.pt"
        self.best.write_bytes(b"mock checkpoint - checksum test only")
        save_npz(self.pred, forecast=np.ones((596, 5)), validation=np.ones((296, 5)),
                 training=np.array([[1., .2, .4, .0005]]), history=96, first_target=2400, scale=2.)
        self.meta = dict(job=self.job, run=self.run.signature, pred_sha256=sha(self.pred),
                         weights_sha256=sha(self.best), best_epoch=1, epochs=1, best_valid_rmse=.4,
                         train_end=2100, val_end=2400, end=3000, scale=2.)
        save_json(self.src/"done.json", self.meta)
        y = np.ones((596, 5), dtype="f")
        for target, value in (("test_grid", (2., None, None, y, y > 0)),
                              ("series", (np.ones((3000, 1), dtype="f"), None))):
            mock = patch.object(training.data, target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def publish(self, apply=True):
        return sync.transfer(self.run, self.cache, self.plan, self.number, apply)

    def test_only_main_published_and_skipped_by_real_full_runner(self):
        self.assertEqual(self.publish(False), "ready")
        self.assertFalse(self.dst.exists())
        self.assertEqual(self.publish(), "imported")
        self.assertEqual(self.publish(), "existing")
        self.assertEqual([p.name for p in self.dst.parent.iterdir()], ["main"])
        for f in ("done.json", "pred.npz", "best.pt"):
            self.assertEqual(sha(self.dst/f), sha(self.src/f))
        self.assertFalse(self.best.samefile(self.dst/"best.pt"))
        def fake_fit(args, job, stop, cut, end):
            self.assertIn(cut, (900, 1300, 1700))
            return np.ones((396, 5)), np.ones((146, 5)), np.array([]), dict(scale=2., best_epoch=1, seconds=0.), {}
        with patch.object(training, "learn", side_effect=fake_fit) as learn:
            training.train_job(self.run, self.job)
        self.assertEqual([c.args[3] for c in learn.call_args_list], [900, 1300, 1700])

    def test_invalid_signature_prediction_or_checkpoint_is_never_published(self):
        for field in ("run", "pred_sha256", "weights_sha256", "job", "best_epoch"):
            with self.subTest(field=field):
                save_json(self.src/"done.json", {**self.meta, field: "wrong"})
                with self.assertRaises(ValueError):
                    self.publish()
                self.assertFalse(self.dst.exists())

    def test_partial_output_in_either_direction(self):
        (self.src/"done.json").unlink()
        self.assertEqual(self.publish(), "waiting")
        save_json(self.src/"done.json", self.meta)
        self.dst.mkdir(parents=True)
        (self.dst/"pred.npz.tmp").write_bytes(b"busy")
        self.assertEqual(self.publish(), "reserved")
        self.assertEqual((self.dst/"pred.npz.tmp").read_bytes(), b"busy")
        self.assertFalse((self.dst/"done.json").exists())

    def test_current_job_and_progress_during_staging(self):
        save_json(self.run.root/"progress.json", dict(completed=40, failed=[], planned=len(self.plan),
                                                       last_job=self.plan[39]))
        self.assertEqual(self.publish(), "reserved")
        self.assertFalse(self.dst.exists())
        with patch.object(sync, "reserved", side_effect=[False, True]):
            self.assertEqual(self.publish(), "reserved")
        self.assertFalse(self.dst.exists())
        self.assertFalse(list(self.run.root.glob(".pmd-stage-*")))

    def test_watch_waits_for_done_marker_and_reports_import(self):
        (self.src/"done.json").unlink()
        def on_tick(_):
            save_json(self.src/"done.json", self.meta)
        original = sync.transfer
        def select_one(run, cache, plan, number, apply):
            return original(run, cache, plan, number, apply) if number == 41 else "existing"
        with patch.object(sync.time, "sleep", side_effect=on_tick) as wait, \
             patch.object(sync, "transfer", side_effect=select_one), \
             contextlib.redirect_stdout(io.StringIO()):
            result = sync.synchronize(self.run, self.check, True, True)
        self.assertEqual(wait.call_count, 1)
        self.assertEqual(result, {"imported": 1, "existing": 39})
        self.assertEqual(load_json(self.check/"reuse_status.json")["counts"], result)


if __name__ == "__main__":
    unittest.main()
