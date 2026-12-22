"""Multimodal residual scorer used by the calibrated initial ranking."""

import numpy as np
from scipy.stats import rankdata


def rank(scores, names):
    result = [(name, float(value)) for name, value in zip(names, scores, strict=True)
              if np.isfinite(value)]
    return sorted(result, key=lambda pair: (-pair[1], pair[0]))


def torcl(case, _source, clock):
    def residual(before, during):
        baseline = before[0].copy()
        rest = []
        for row in before:
            baseline = 0.9 * baseline + 0.1 * row
            rest.append(np.abs(row - baseline).sum(axis=-1))
        return np.array(rest), np.abs(during - baseline).sum(axis=-1)

    def inverse_ranks(x):
        inv = 1 / rankdata(-x, method='average')
        return (inv - inv.min()) / (np.ptp(inv) + 1e-12)

    normals = list(case.X['normal'])
    incidents = list(case.X['incident'])
    normals[0] = np.where(case.metrics_observed['normal'], normals[0], 0)
    incidents[0] = np.where(case.metrics_observed['incident'], incidents[0], 0)
    with clock:
        before, after = zip(*(residual(a, b[:8]) for a, b in zip(normals, incidents, strict=True)))
        previous = np.sum(before, axis=0)
        total = np.sum(after, axis=0)
        exceeded = total > np.quantile(previous, 0.99, axis=0)
        hit = np.where(exceeded.any(axis=0), np.argmax(exceeded, axis=0), np.inf)
        coincident = ((after[0] > np.quantile(before[0], 0.99, axis=0)) &
                     (after[2] > np.quantile(before[2], 0.99, axis=0))).mean(axis=0)
        score = 1.0 * inverse_ranks(-hit) + 1.0 * inverse_ranks(total.sum(axis=0)) + 1.0 * inverse_ranks(coincident)
        ranking = rank(score, case.services)
    return ranking, {'source': 'paper_equations_1_to_13', 'binned_horizon_seconds': 120}
