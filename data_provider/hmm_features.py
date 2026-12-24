"""Per-OD two-state Gaussian HMM and causal one-step traffic innovations."""

from dataclasses import dataclass

import numpy as np


_EPS = 1e-6


@dataclass(frozen=True)
class StateData:
    features: np.ndarray       # [T,M,5] log flow, observation, gamma, residual, difference
    transitions: np.ndarray    # [train_end,M,4] filtered NN, NH, HN, HH probabilities
    parameters: dict


def _filter(u, observed, starts, params):
    """Forward probabilities only. Missing emissions convey no information."""
    low, high, var = params["low"], params["high"], params["variance"]
    enter, stay, initial = params["enter"], params["stay"], params["initial"]
    # Shared variance per OD makes the emission log likelihood ratio linear.
    evidence = np.where(observed, (u - (low + high) * 0.5) * (high - low) / var, 0.0)
    gamma = np.empty_like(u)
    for k in range(len(u)):
        prior = initial if starts[k] else enter + (stay - enter) * gamma[k - 1]
        logits = evidence[k] + np.log(prior / (1.0 - prior))
        gamma[k] = 1.0 / (1.0 + np.exp(-np.clip(logits, -45.0, 45.0)))
    return gamma


def _fit(u, observed, starts, iterations):
    """Batched Baum-Welch on the training prefix, never on validation/test rows."""
    count = observed.sum(axis=0)
    safe = np.maximum(count, 1)
    center = (observed * u).sum(axis=0) / safe
    variance = (observed * np.square(u - center)).sum(axis=0) / safe
    active = (count >= 2) & (variance > 1e-12)
    low = np.zeros_like(center)
    high = low.copy()
    if active.any():
        seen = np.where(observed[:, active], u[:, active], np.nan)
        low[active], high[active] = np.nanquantile(seen, [0.30, 0.85], axis=0)
    # Quantiles can coincide for sparse traces.
    tied = active & (high == low)
    high[tied] += np.sqrt(variance[tied])
    params = dict(low=low, high=high, variance=np.maximum(variance / 1.5, _EPS),
                  enter=np.full_like(low, 0.05), stay=np.full_like(low, 0.90),
                  initial=np.full_like(low, 0.20))
    for _ in range(iterations):
        gamma = _filter(u, observed, starts, params)
        enter, stay = params["enter"], params["stay"]
        smooth = gamma.copy()
        n01 = np.zeros_like(low)
        n11 = np.zeros_like(low)
        for k in range(len(u) - 2, -1, -1):
            if starts[k + 1]:
                continue
            prev = gamma[k]
            prior = enter + (stay - enter) * prev
            high_ratio = smooth[k + 1] / prior
            low_ratio = (1 - smooth[k + 1]) / (1 - prior)
            hh = prev * stay * high_ratio
            n01 += (1 - prev) * enter * high_ratio
            n11 += hh
            smooth[k] = np.clip(hh + prev * (1 - stay) * low_ratio, 0, 1)

        from_high = smooth[:-1][~starts[1:]]
        for name, num, den in (
            ("enter", n01, (1 - from_high).sum(axis=0)),
            ("stay", n11, from_high.sum(axis=0)),
        ):
            rate = np.divide(num, den, out=params[name].copy(), where=den > _EPS)
            params[name] = np.clip(rate, _EPS, 1 - _EPS)
        params["initial"] = np.clip(smooth[starts].mean(axis=0), _EPS, 1 - _EPS)
        squared = np.zeros_like(low)
        for name, w in (("low", 1 - smooth), ("high", smooth)):
            weight = observed * w
            mass = weight.sum(axis=0)
            mu = np.divide((weight * u).sum(axis=0), mass,
                           out=params[name].copy(), where=mass > _EPS)
            params[name] = mu
            squared += (weight * (u - mu) ** 2).sum(axis=0)
        params["variance"] = np.maximum(squared / safe, _EPS)

    # Label 1 always denotes the larger emission mean. Relabel the whole HMM.
    swap = params["high"] < params["low"]
    low, high = params["low"], params["high"]
    params["low"], params["high"] = np.minimum(low, high), np.maximum(low, high)
    a, b = params["enter"], params["stay"]
    params["enter"] = np.where(swap, 1 - b, a)
    params["stay"] = np.where(swap, 1 - a, b)
    params["initial"] = np.where(swap, 1 - params["initial"], params["initial"])
    params["active"] = active & (params["high"] > params["low"] + _EPS)
    return params


def _pair_targets(gamma, starts, params):
    """P(Z[k-1], Z[k] | x[:k+1]) in order NN, NH, HN, HH."""
    pairs = np.zeros((*gamma.shape, 4), dtype=np.float32)
    a, b = params["enter"], params["stay"]
    prev, curr = gamma[:-1], gamma[1:]
    prior = (1 - prev) * a + prev * b
    low, high = (1 - curr) / (1 - prior), curr / prior
    pairs[1:, :, 0] = (1 - prev) * (1 - a) * low
    pairs[1:, :, 1] = (1 - prev) * a * high
    pairs[1:, :, 2] = prev * (1 - b) * low
    pairs[1:, :, 3] = prev * b * high
    pairs[starts] = 0
    return pairs


def filter_features(values, observed, segments, scale, params, alpha):
    """Replay a prefix with frozen training parameters, including EWMA memory before L."""
    starts = np.r_[True, segments[1:] != segments[:-1]]
    u = np.log1p(np.where(observed, values, 0.0) / scale)
    gamma = _filter(u, observed, starts, params)
    gamma[:, ~params["active"]] = 0

    features = np.zeros((*u.shape, 5), dtype=np.float32)
    features[..., 1] = observed
    features[..., 2] = gamma
    for k, row in enumerate(u):
        if starts[k]:
            seen = np.zeros_like(row, dtype=bool)
            mean = np.zeros_like(row)
            last = np.zeros_like(row)
        valid = observed[k]
        # Score against the previous estimate before incorporating x[k].
        features[k, :, 3] = np.where(valid & seen, np.maximum(row - mean, 0), 0)
        if not starts[k]:
            features[k, :, 4] = np.where(valid & observed[k - 1], row - last, 0)
        updated = np.where(seen, mean + alpha * (row - mean), row)
        mean = np.where(valid, updated, mean)
        last = np.where(valid, row, last)
        features[k, :, 0] = last
        seen |= valid
    return features, gamma


def build_state_data(values, observed, segments, train_end, scale, iterations, alpha):
    if iterations < 1 or not 0 < alpha <= 1:
        raise ValueError("HMM iterations must be positive and EWMA alpha must be in (0, 1]")
    train = np.where(observed[:train_end], values[:train_end], 0.0)
    starts = np.r_[True, segments[1:train_end] != segments[:train_end - 1]]
    params = _fit(np.log1p(train / scale), observed[:train_end], starts, iterations)
    features, gamma = filter_features(values, observed, segments, scale, params, alpha)
    pairs = _pair_targets(gamma[:train_end], starts, params)
    return StateData(features, pairs, params)
