"""Lightweight single-readout alternatives to LASC. No forecasting labels are used here."""
from __future__ import annotations

import numpy as np


FILTERS = ("duration6", "band6", "phase6", "power6")
MOMENTS = ("share6", "lag6", "energy2", "energy6", "level4")
CANDIDATES = FILTERS + MOMENTS
FAMILIES = ("lasc6", "split4", *CANDIDATES)


class LeadSpectrum:
    """DCT of the entire history. All features share the same two-dimensional lead grid."""

    def __init__(self, x, base, leads=None, training_horizon=20):
        self.x = x = np.asarray(x, dtype=float)
        self.b = b = np.asarray(base, dtype=float)
        q = np.arange(1, b.shape[1]+1) if leads is None else np.asarray(leads, dtype=float)
        if (x.ndim != 2 or x.shape[1] < 2 or b.shape != (len(x), q.size)
                or q.ndim != 1 or not np.all(np.isfinite(q) & (q > 0))):
            raise ValueError("Expected positive lead queries and a matching history and baseline")
        self.q = q
        self.d = 2 * np.log(q) / np.log(max(training_horizon, 2)) - 1
        self.g = (x[:, -1:] - b) / (x[:, -1:] + b + .01)
        n = x.shape[1]
        self.mean = x.mean(axis=1, keepdims=True)
        self.end = x[:, -1:] - self.mean
        self.omega = np.pi * np.arange(1, n) / n
        basis = np.sqrt(2. / n) * np.cos(np.outer(np.arange(n) + .5, self.omega))
        coef = (x - self.mean) @ basis
        self.signed = coef * basis[-1]
        self.power = coef ** 2 / n
        self.variance = self.power.sum(axis=1, keepdims=True)

    def features(self, family, fixed=None):
        """A fixed ablation replaces the spectral query only, never d, g or baseline."""
        if family not in FAMILIES:
            raise ValueError(family)
        if fixed is not None and not (np.isfinite(fixed) and fixed > 0):
            raise ValueError("A positive fixed spectral query is required")
        h = self.q if fixed is None else np.array([float(fixed)])
        w, p, r = self.omega, self.power, self.signed
        h2 = np.outer(w ** 2, h)
        low = 1. / (1. + h2)
        if family == "duration6":
            low = np.sinc(np.outer(w, h) / (2 * np.pi)) ** 2
        elif family == "band6":
            low = 4. * low * (1. - low)
        elif family == "phase6":
            low = low * np.cos(np.outer(w, h))

        if family == "power6":
            # Scale the penalty by current spectral energy relative to mean bin power.
            rel = p / p.mean(axis=1, keepdims=True).clip(1.e-20)
            u = np.column_stack([np.sum(r * rel / (rel + v), axis=1) for v in h2.T])
        else:
            u = r @ low
        u = np.broadcast_to(u, self.b.shape)
        v = self.end - u
        d, g = self.d, self.g

        def stack(*cols):
            return np.stack([np.broadcast_to(c, self.b.shape) for c in cols], axis=-1)

        if family == "split4":
            return stack(u, v, g*u, g*v)
        if family == "share6":
            share = 2. * (p @ low) / self.variance.clip(1.e-20) - 1.
            return stack(u, v, share*u, share*v, g*u, g*v)
        if family == "lag6":
            agreement = (p @ np.cos(np.outer(w, h))) / self.variance.clip(1.e-20)
            return stack(u, v, agreement*u, agreement*v, g*u, g*v)
        if family in ("energy2", "energy6"):
            # Complementary lag energies sum in quadrature to window variance.
            kernel = .5 * (1. + np.cos(np.outer(w, h)))
            a = np.sqrt(np.maximum(p @ kernel, 0.))
            b = np.sqrt(np.maximum(p @ (1.-kernel), 0.))
            if family == "energy2":
                return stack(a, b)
            return stack(u, v, g*u, g*v, a, b)
        if family == "level4":
            scale = np.sqrt(np.maximum(p @ (1. - low)**2, 0.))
            mismatch = self.mean + u - self.b
            return stack(mismatch, v, scale, scale*g)
        return stack(u, v, d*u, d*v, g*u, g*v)
