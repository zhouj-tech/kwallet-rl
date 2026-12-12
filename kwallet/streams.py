"""Request process used for the four-regime set-policy studies."""

from functools import lru_cache

import numpy as np

REGIMES = ("US", "UB", "LNS", "LNB")


@lru_cache(None)
def scale(regime):
    rng = np.random.default_rng(1234567)
    raw = (
        rng.uniform(20, 80, 200000)
        if regime in ("US", "UB")
        else rng.lognormal(0, 0.65 if regime == "LNS" else 0.70, 200000)
    )
    return 50 / float(raw.mean())


def generate_stream(regime, horizon, seed):
    """Same four-regime calibration, rounding/clipping/bursts as the audited G2 generator."""
    if regime not in REGIMES:
        raise ValueError("Unregistered transaction regime")
    rng, remaining, out = np.random.default_rng(seed), 0, []
    for _ in range(horizon):
        if remaining > 0:
            burst, remaining = True, remaining - 1
        elif regime in ("UB", "LNB") and rng.random() < 0.035:
            remaining = max(1, int(rng.poisson(6))) - 1
            burst = True
        else:
            burst = False
        raw = (
            float(rng.uniform(20, 80, 1)[0])
            if regime in ("US", "UB")
            else float(rng.lognormal(0, 0.65 if regime == "LNS" else 0.70, 1)[0])
        )
        value = raw * scale(regime) * (1.4 if burst else 1.0)
        out.append(int(round(max(1.0, min(value, 100.0 if regime in ("US", "UB") else 180.0)))))
    return np.asarray(out, dtype="<i4")
