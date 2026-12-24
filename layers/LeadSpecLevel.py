"""Optional alternative that gates the background residual and leaves the local term alone."""
from layers.LeadSpecReliability import ReliabilityCalibration


class LevelCalibration(ReliabilityCalibration):
    def forward(self, flow, seen, base, leads):
        q = self.grid(leads)
        slow = self.smooth(flow, q)
        gate = self.confidence(flow, q, slow)
        z = self.features(flow, seen, base, slow)
        w = self.coef[0] + self.coef[1] / q[:, None]
        correction = (gate * z[..., 0]) * w[:, 0] + z[..., 1] * w[:, 1]
        return (base + correction).clamp_min(0.).to(base.dtype)
