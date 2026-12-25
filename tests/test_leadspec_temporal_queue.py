"""Queue regression checks using temporary job markers, with no model fitting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from filelock import FileLock, Timeout

from exp import exp_leadspec_temporal_queue as queue
from run_train import _parse_args


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "full"
        self.out.mkdir()
        self.args = ["--mode", "leadspec-temporal", "--device", "cpu", "--output-dir", tmp.name]

    def test_model_locks(self):
        with FileLock(str(self.out / "HMformer.lock")), patch.object(queue, "resume") as resume:
            with self.assertRaises(Timeout):
                queue.run(_parse_args(self.args + ["--temporal-model", "HMformer"]))
            with self.assertRaises(Timeout):
                queue.run(_parse_args(self.args))
            queue.run(_parse_args(self.args + ["--temporal-model", "PMDformer"]))
            resume.assert_called_once_with(self.out, "PMDformer", "cpu")

    def test_skip_and_final_report(self):
        study = queue.study
        protocol = dict(models=list(study.config.MODELS))
        jobs = [(model, "abilene", 5, 2026) for model in protocol["models"]]
        study.trainer.write_json(self.out / "protocol.json", dict(signature="unit", protocol=protocol))

        def mark(out, job, *_):
            study.trainer.write_json(study.trainer.folder(out, job) / "complete.json", {})
            return "mock"

        mark(self.out, jobs[0])
        with patch.object(study, "plan", return_value=("unit", protocol, jobs)), \
             patch.object(study, "verify_existing"), patch.object(study.trainer, "check_job"), \
             patch.object(study.trainer, "run_job", side_effect=mark) as fit, \
             patch.object(study, "summarize") as report:
            hm = _parse_args(self.args + ["--temporal-model", "HMformer"])
            queue.run(hm)
            queue.run(hm)
            fit.assert_called_once_with(self.out, jobs[2], "cpu", False, "unit")
            report.assert_not_called()
            queue.run(_parse_args(self.args + ["--temporal-model", "PMDformer"]))
            self.assertEqual(fit.call_count, 2)
            report.assert_called_once_with(self.out, "unit", protocol, jobs)
            status = json.loads((self.out / "status.json").read_text(encoding="utf8"))
            self.assertEqual((status["completed"], status["stage"]), (3, "complete"))

    def test_wrong_protocol_rejected(self):
        (self.out / "protocol.json").write_text("{}", encoding="utf8")
        with patch.object(queue.study.trainer, "run_job") as fit:
            with self.assertRaisesRegex(ValueError, "different experiment"):
                queue.run(_parse_args(self.args + ["--temporal-model", "PMDformer"]))
            fit.assert_not_called()
