"""Tests of the isolated Table II rerun. No CUDA or historical checkpoints needed."""
import csv
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from script import run_table2 as t


class TestTableIIOnly(unittest.TestCase):
    def test_11_models_times_40_main_splits(self):
        plan = t.tasks(False)
        self.assertEqual(len(plan), 440)
        self.assertEqual(len(set(plan)), 440)
        self.assertEqual(set(m for m, *_ in plan), {
            "PMDformer", "HMformer", "FeTS", "TimesNet", "iTransformer", "FEDformer",
            "PatchTST", "WPMixer", "P-sLSTM", "xLSTMTime", "xLSTM-Mixer"})
        self.assertEqual(len(t.tasks(True)), 44)
        for m in t.OVERLAP:
            self.assertEqual(sum(j[0] == m for j in plan), 40)
        self.assertEqual(t.cfg.MODEL_CONFIG["d_model"], 64)

    def test_read_only_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "full_01"
            t.save_json(src / "protocol.json", dict(profile="FULL", signature="a"))
            marker = src / "SUCCESS.json"
            def finish(_):
                t.save_json(marker, dict(status="COMPLETE", run="a"))
            with patch.object(t.time, "sleep", side_effect=finish) as delay:
                t.wait_for_full_01(src, 1)
                delay.assert_called_once_with(1)
            self.assertEqual(set(x.name for x in src.iterdir()), {"protocol.json", "SUCCESS.json"})
            t.save_json(marker, dict(status="COMPLETE", run="unrelated"))
            with self.assertRaises(ValueError):
                t.wait_for_full_01(src, 1)

    def test_only_main_split_and_exact_target_mean(self):
        job = ("PatchTST", "abilene", 5, 2026)
        # Unequal forecasts with repeated targets, including incomplete edge coverage.
        target = np.arange(600, dtype=np.float32) + 1
        truth = np.stack([target[i:i+596] for i in range(5)], axis=1)
        pred = truth + np.arange(5, dtype=np.float32)
        expected = np.zeros(600)
        count = np.zeros(600)
        for lead in range(5):
            expected[lead:lead+596] += pred[:, lead]
            count[lead:lead+596] += 1
        expected /= count
        grid = (2., None, None, truth, np.ones_like(truth, dtype=bool))
        series = np.r_[np.zeros(2400), target][:, None]
        meta = dict(job=list(job), stop=2100, cut=2400, end=3000, scale=2.,
                    epochs=2, best_epoch=2, validation_rmse=.2)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(t.data, "test_grid", return_value=grid), \
                patch.object(t.data, "series", return_value=(series, None)), \
                patch.object(t.trainer, "train_split", return_value=(pred/2, meta, {}, [.4, .2])) as train:
            work = Path(tmp)
            device = torch.device("cpu")
            row = t.one(work, job, device, False, "test")
            self.assertEqual(row["targets"], 600)
            self.assertEqual(t.one(work, job, device, False, "test"), row)
            train.assert_called_once_with(job, 2100, 2400, 3000, device, False)
            folder = t.trainer.folder(work, job)
            self.assertEqual([p.name for p in folder.glob("split_*")], ["split_2400"])
            with np.load(folder/"aligned.npz") as ar:
                np.testing.assert_array_equal(ar["base"], expected.astype("f"))
                np.testing.assert_array_equal(ar["target"], np.arange(2400, 3000))
            with self.assertRaises(ValueError):
                t.one(work, job, device, False, "wrong-protocol")
            (folder/"split_2400"/"pred.npz").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                t.one(work, job, device, False, "test")

    def test_aggregation_requires_all_seeds_and_keeps_rerun_values(self):
        rows = []
        for ds, seed in itertools.product(t.cfg.DATASETS, t.cfg.SEEDS):
            x = (.25 if ds == "abilene" else .75) + (seed-2026)*.01
            rows.append(dict(model="PMDformer", dataset=ds, horizon=5, seed=seed,
                             NMAE=x, NRMSE=x+.1, COS=1-x))
        net, both = t.aggregates(rows[:-1], t.cfg.SEEDS)
        self.assertEqual(len(net), 1)
        self.assertEqual(both, [])
        with self.assertRaises(ValueError):
            t.aggregates(rows+[rows[-1]], t.cfg.SEEDS)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            net, both = t.publish(out, rows, t.cfg.SEEDS, False)
            self.assertEqual(len(net), 2)
            self.assertAlmostEqual(both[0]["NMAE"], .545)
            with (out/"tables/comparison_to_original_III.csv").open(encoding="utf8") as f:
                check, = csv.DictReader(f)
            self.assertAlmostEqual(float(check["NMAE_new_II"]), .545)
            self.assertAlmostEqual(float(check["NMAE_old_III"]), .5181526724245082)
            self.assertAlmostEqual(float(check["NMAE_delta"]), .545-.5181526724245082)

    def test_factories_restore_original_dispatcher(self):
        original = t.trainer.make_backbone
        with t.factories(torch.device("cpu")), patch.object(t, "make_temporal") as temporal, \
                patch.object(t, "make_backbone") as archive, patch.object(t.models, "construct") as construct:
            for name in t.OVERLAP:
                t.trainer.make_backbone(name, 5)
            self.assertEqual(temporal.call_count, 2)
            self.assertEqual(archive.call_count, 2)
            construct.assert_not_called()
            t.trainer.make_backbone("FeTS", 20)
            construct.assert_called_once_with("FeTS", 20, 64, 32, torch.device("cpu"))
        self.assertIs(t.trainer.make_backbone, original)


if __name__ == "__main__":
    unittest.main()
