"""LeadSpec-ARC shares the original decoder and transfer function.

The asymmetry is in the estimator, not in the inference graph. At inference
only four coefficients, in [a_level, a_local, b_level, b_local] order, are used.
"""
import numpy as np
from modules.LeadSpec import LeadSpec
from configs.LeadSpecConfig import DEFAULTS


def assemble(level, joint):
    """Use level-only coefficients for B, conditional coefficients for L."""
    a = np.asarray(level, dtype=float)
    j = np.asarray(joint, dtype=float)
    if a.shape not in ((1,), (2,)) or j.shape != (2 * len(a),):
        raise ValueError("Expected one or two paired level/local terms.")
    if not np.isfinite(a).all() or not np.isfinite(j).all():
        raise ValueError("Non-finite calibration weights")
    return np.column_stack((a, j[1::2])).ravel()


def estimate_fold(features, truth, base, valid, penalties=(DEFAULTS.ridge,), *,
                  joint=None, level=None):
    """Fit only absent parts. Features are [B,L] or [B,L,B/h,L/h]."""
    from exp.exp_pgsc6_variants import fit_readouts
    if features.shape[:-1] != valid.shape or features.shape[-1] not in (2, 4):
        raise ValueError("Unexpected feature grid")
    if joint is None:
        joint = fit_readouts(features, truth, base, valid, True, penalties)
    if level is None:
        level = fit_readouts(features[..., ::2], truth, base, valid, True, penalties)
    if len(joint) != len(level) or len(joint) != len(penalties):
        raise ValueError("Missing paired estimates")
    return [assemble(a, j) for a, j in zip(level, joint)]


class LeadSpecARC(LeadSpec):
    """Deployable with the V1 DCT/TQD architecture and a new four-value readout."""
    def set_estimates(self, level, joint):
        return self.set_coefficients(assemble(level, joint))
