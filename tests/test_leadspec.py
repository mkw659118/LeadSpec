import unittest

import numpy as np
import torch

from exp import exp_leadspec as exp
from layers.LeadSpec import LeadSpecCalibration
from modules.LeadSpec import LeadSpec
from configs.LeadSpecConfig import DEFAULTS, STUDY_DIR, RUN_DIR
from run_train import _parse_args, get_experiment_name, main
from layers.PGSCCompact import PGSCCompact


class TestLeadSpec(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(317)
        self.x = torch.rand(8, 96, generator=g)
        self.s = torch.ones_like(self.x)
        self.s[0, -1] = 0.
        self.s[1, :-1] = 0.
        self.b = torch.rand(8, 5, generator=g).double()
        self.q = torch.arange(1, 6).float()
        self.model = LeadSpecCalibration()
        self.model.coef.copy_(torch.tensor([[.3, .1], [-.05, .22]]))

    def test_matches_full_dct_with_no_phase_or_energy(self):
        old = PGSCCompact(288)
        old.season.fitted.fill_(True)
        old.coef[:, :2].copy_(self.model.coef)
        for leads in (self.q, torch.tensor([20, 3, 4, 1, 8])):
            expected = old(self.x, self.s, self.b, torch.arange(len(self.b)), leads)
            actual = self.model(self.x, self.s, self.b, leads)
            torch.testing.assert_close(expected, actual, atol=1.e-12, rtol=1.e-12)
        self.assertEqual(self.model.coef.numel(), 4)
        self.assertEqual(set(self.model.state_dict()), {"c", "coef"})

    def test_masks_and_zero_calibration(self):
        out = self.model(self.x, self.s, self.b, self.q)
        torch.testing.assert_close(out[:2], self.b[:2], rtol=0., atol=0.)
        self.model.coef.zero_()
        torch.testing.assert_close(self.model(self.x, self.s, self.b, self.q), self.b, rtol=0., atol=0.)
        self.model.coef.fill_(-100)
        self.assertTrue((self.model(self.x, self.s, self.b, self.q) >= 0).all())

    def test_fixed_filter_and_rolling_controls(self):
        z = exp.candidates(self.x, self.q, self.model)
        fixed = z["fixed_band"]
        torch.testing.assert_close(fixed, fixed[:, 0:1].expand_as(fixed))
        # Fixed response equals the mean in log space before undoing log1p.
        torch.testing.assert_close(fixed[:, 0].log1p(), z[exp.LABEL].log1p().mean(1))
        expected = self.x[:, -4:].double().log1p().mean(1).expm1()
        torch.testing.assert_close(z["time_mean"][:, 0], expected)

    def test_ablation_designs(self):
        z = exp.candidates(self.x, self.q, self.model)
        designs = exp.designs(self.x, self.s, self.b, self.q, z)
        self.assertEqual(designs[exp.LABEL].shape, (8, 5, 4))
        for k in ("no_level", "no_anchor", "last_only", "no_inverse", "fixed_no_inverse"):
            self.assertEqual(designs[k].shape, (8, 5, 2))
        np.testing.assert_allclose(designs["last_only"][2:, :, 0],
                                   self.x[2:, -1:].numpy()-self.b[2:].numpy(), atol=1.e-12)
        pred = self.model(self.x, self.s, self.b, self.q).numpy()
        manual = self.b.numpy()+designs[exp.LABEL]@self.model.coef.numpy().ravel()
        np.testing.assert_allclose(pred, np.maximum(0, manual), atol=1.e-12)

    def test_no_time_index_dependency_and_input_validation(self):
        constant = torch.ones(24, 360)
        out = LeadSpecCalibration(360).smooth(constant, torch.arange(1, 73))
        torch.testing.assert_close(out, torch.ones_like(out))
        for bad in ([], [0, 1], [np.nan], [np.inf], [-1]):
            with self.assertRaises(ValueError):
                self.model.smooth(self.x, bad)
        for args in ((1, 4), (96, 0), (96, float("inf"))):
            with self.assertRaises(ValueError):
                LeadSpecCalibration(*args)

    def test_reduced_fold_readouts(self):
        rows = [{k: np.ones(4)*i for k in exp.NAMES if not k.startswith("last1") and k != "last2"}
                for i in (1, 3, 8)]
        values = exp.combine(rows)
        np.testing.assert_allclose(values[exp.LABEL], 4)
        np.testing.assert_allclose(values["last1"], 8)
        np.testing.assert_allclose(values["last2"], 5.5)

    def test_combined_model_and_historical_state_dict(self):
        from layers.PGSC4 import PGSC4 as ArchivedCalibration

        model = LeadSpec().set_coefficients(self.model.coef).eval()
        old = ArchivedCalibration()
        old.load_state_dict(model.calibration.state_dict(), strict=True)
        for q in (self.q, torch.tensor([20, 3, 7, 1])):
            pred, base = model(self.x, self.s, q, return_base=True)
            torch.testing.assert_close(pred, old(self.x, self.s, base, q), rtol=0, atol=0)
            torch.testing.assert_close(pred[:2], base[:2], rtol=0, atol=0)
        copy = LeadSpec().eval()
        copy.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(copy(self.x, self.s, self.q), model(self.x, self.s, self.q), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            model.set_coefficients([1, 2, 3, float("nan")])


class TestLeadSpecEntry(unittest.TestCase):
    def test_paper_defaults_and_other_models(self):
        cfg = _parse_args(["--mode", "train", "--variant", "LeadSpec"])
        self.assertEqual((cfg.variant, cfg.history, cfg.horizon, cfg.seed, cfg.hidden_size),
                         ("LeadSpec", DEFAULTS.history, 5, 2026, DEFAULTS.hidden_size))
        self.assertEqual(cfg.output_dir, RUN_DIR)
        self.assertIn("LeadSpec", get_experiment_name(cfg))
        other = _parse_args([])
        self.assertEqual((other.mode, other.history, other.horizon, other.seed), ("audit", 36, 6, 17))

    def test_study_modes_and_legacy_spellings(self):
        for mode, stage in (("leadspec", "full"), ("lasc-study", "leadspec-full"),
                            ("lasc-study", "pgsc4-full")):
            cfg = _parse_args(["--mode", mode, "--study-stage", stage])
            self.assertEqual((cfg.variant, cfg.mode, cfg.study_stage, cfg.output_dir),
                             ("LeadSpec", "leadspec", "full", STUDY_DIR))
        cfg = _parse_args(["--variant=leadspec", "--horizon=20", "--seed=2035"])
        self.assertEqual((cfg.variant, cfg.horizon, cfg.seed), ("LeadSpec", 20, 2035))

    def test_archive_is_read_only(self):
        from exp.exp_leadspec_archive import ARCHIVE
        for directory in (ARCHIVE, ARCHIVE / "windows"):
            with self.assertRaisesRegex(ValueError, "Read-only"):
                main(["--mode", "train", "--variant", "LeadSpec", "--output-dir", str(directory)])

    def test_invalid_checkpoint_and_options(self):
        import contextlib
        import io

        for args in (["--horizon", "6"], ["--dataset", "seattle"], ["--history", "12"],
                     ["--lr", "0.05"], ["--rounds", "11"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                _parse_args(["--variant", "LeadSpec", *args])
