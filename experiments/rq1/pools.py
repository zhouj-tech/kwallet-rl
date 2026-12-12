"""Regenerate and fingerprint the 14 RQ1 pools, without producing unused variants."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import md5
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_POOL_DIR = HERE.parents[1] / "runs" / "rq1" / "pools"


@dataclass(frozen=True)
class RegimeSpec:
    key: str
    label: str
    dist_family: str
    bursty: bool
    note: str

    target_mean: float = 50.0
    max_tx: float = 200.0
    min_tx: float = 1.0

    # uniform
    uniform_half_width: float = 30.0

    # truncated light (truncated normal)
    trunc_light_std: float = 15.0
    trunc_light_low: float = 1.0
    trunc_light_high: float = 120.0

    # lognormal / truncated lognormal
    log_sigma: float = 0.5
    trunc_lognormal_max: float = 120.0

    # power law / truncated power law
    power_alpha: float = 2.5
    power_xmin: float = 5.0
    trunc_powerlaw_max: float = 120.0

    # burst settings
    burst_start_prob: float = 0.0
    burst_length_mean: float = 0.0
    burst_size_multiplier: float = 1.0


# =========================================================
# 12 个 regime：短 key + 可读 label
# =========================================================
REGIME_SPECS: Dict[str, RegimeSpec] = {
    "US": RegimeSpec(
        key="US",
        label="U-S",
        dist_family="uniform",
        bursty=False,
        note="bounded baseline; smooth uniform transactions",
        target_mean=50.0,
        max_tx=100.0,
        uniform_half_width=30.0,
    ),
    "TLS": RegimeSpec(
        key="TLS",
        label="TL-S",
        dist_family="trunc_light",
        bursty=False,
        note="light-tail smooth regime; truncated normal around target mean",
        target_mean=50.0,
        max_tx=120.0,
        trunc_light_std=15.0,
        trunc_light_low=1.0,
        trunc_light_high=120.0,
    ),
    "LNS": RegimeSpec(
        key="LNS",
        label="LN-S",
        dist_family="lognormal",
        bursty=False,
        note="smooth lognormal; realistic right-skew heavy tail",
        target_mean=50.0,
        max_tx=180.0,
        log_sigma=0.65,
    ),
    "TLNS": RegimeSpec(
        key="TLNS",
        label="TLN-S",
        dist_family="trunc_lognormal",
        bursty=False,
        note="smooth truncated lognormal; controlled heavy tail",
        target_mean=50.0,
        max_tx=120.0,
        log_sigma=0.55,
        trunc_lognormal_max=120.0,
    ),
    "TPLS": RegimeSpec(
        key="TPLS",
        label="TPL-S",
        dist_family="trunc_powerlaw",
        bursty=False,
        note="smooth truncated power law; strong tail with cap",
        target_mean=50.0,
        max_tx=120.0,
        power_alpha=2.3,
        power_xmin=8.0,
        trunc_powerlaw_max=120.0,
    ),
    "PLS": RegimeSpec(
        key="PLS",
        label="PL-S",
        dist_family="powerlaw",
        bursty=False,
        note="smooth power law; extreme heavy-tail stress test",
        target_mean=50.0,
        max_tx=250.0,
        power_alpha=2.2,
        power_xmin=8.0,
    ),
    # B 组统一 burst 参数，避免和 tail 一起变化
    "UB": RegimeSpec(
        key="UB",
        label="U-B",
        dist_family="uniform",
        bursty=True,
        note="bursty uniform; isolates time-structure effect without heavy tail",
        target_mean=50.0,
        max_tx=100.0,
        uniform_half_width=30.0,
        burst_start_prob=0.035,
        burst_length_mean=6.0,
        burst_size_multiplier=1.4,
    ),
    "TLB": RegimeSpec(
        key="TLB",
        label="TL-B",
        dist_family="trunc_light",
        bursty=True,
        note="bursty truncated light-tail; mild-value complexity plus burst",
        target_mean=50.0,
        max_tx=120.0,
        trunc_light_std=15.0,
        trunc_light_low=1.0,
        trunc_light_high=120.0,
        burst_start_prob=0.035,
        burst_length_mean=6.0,
        burst_size_multiplier=1.4,
    ),
    "LNB": RegimeSpec(
        key="LNB",
        label="LN-B",
        dist_family="lognormal",
        bursty=True,
        note="bursty lognormal; realistic complex regime with skew and burst",
        target_mean=50.0,
        max_tx=180.0,
        log_sigma=0.70,
        burst_start_prob=0.035,
        burst_length_mean=6.0,
        burst_size_multiplier=1.4,
    ),
    "TLNB": RegimeSpec(
        key="TLNB",
        label="TLN-B",
        dist_family="trunc_lognormal",
        bursty=True,
        note="bursty truncated lognormal; stable realistic heavy-tail burst regime",
        target_mean=50.0,
        max_tx=120.0,
        log_sigma=0.58,
        trunc_lognormal_max=120.0,
        burst_start_prob=0.035,
        burst_length_mean=6.0,
        burst_size_multiplier=1.4,
    ),
    "TPLB": RegimeSpec(
        key="TPLB",
        label="TPL-B",
        dist_family="trunc_powerlaw",
        bursty=True,
        note="bursty truncated power law; high-pressure heavy tail with cap",
        target_mean=50.0,
        max_tx=120.0,
        power_alpha=2.2,
        power_xmin=8.0,
        trunc_powerlaw_max=120.0,
        burst_start_prob=0.035,
        burst_length_mean=6.0,
        burst_size_multiplier=1.4,
    ),
    "PLB": RegimeSpec(
        key="PLB",
        label="PL-B",
        dist_family="powerlaw",
        bursty=True,
        note="bursty power law; worst-case stress regime",
        target_mean=50.0,
        max_tx=250.0,
        power_alpha=2.1,
        power_xmin=8.0,
        burst_start_prob=0.035,
        burst_length_mean=6.0,
        burst_size_multiplier=1.4,
    ),
}

REGIME_ORDER = [
    "US",
    "TLS",
    "LNS",
    "TLNS",
    "TPLS",
    "PLS",
    "UB",
    "TLB",
    "LNB",
    "TLNB",
    "TPLB",
    "PLB",
]


def build_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# =========================================================
# 各分布族采样
# =========================================================
def _sample_raw_uniform(spec: RegimeSpec, rng: np.random.Generator, size: int) -> np.ndarray:
    low = max(spec.min_tx, spec.target_mean - spec.uniform_half_width)
    high = min(spec.max_tx, spec.target_mean + spec.uniform_half_width)
    return rng.uniform(low, high, size=size)


def _sample_raw_trunc_light(spec: RegimeSpec, rng: np.random.Generator, size: int) -> np.ndarray:
    out = []
    needed = size
    while needed > 0:
        cand = rng.normal(
            loc=spec.target_mean, scale=spec.trunc_light_std, size=max(needed * 2, 1000)
        )
        cand = cand[(cand >= spec.trunc_light_low) & (cand <= spec.trunc_light_high)]
        if cand.size > 0:
            take = min(needed, cand.size)
            out.append(cand[:take])
            needed -= take
    return np.concatenate(out, axis=0)


def _sample_raw_lognormal(spec: RegimeSpec, rng: np.random.Generator, size: int) -> np.ndarray:
    return rng.lognormal(mean=0.0, sigma=spec.log_sigma, size=size)


def _sample_raw_trunc_lognormal(
    spec: RegimeSpec, rng: np.random.Generator, size: int
) -> np.ndarray:
    out = []
    needed = size
    while needed > 0:
        cand = _sample_raw_lognormal(spec, rng, max(needed * 3, 3000))
        cand = cand[cand <= spec.trunc_lognormal_max]
        if cand.size > 0:
            take = min(needed, cand.size)
            out.append(cand[:take])
            needed -= take
    return np.concatenate(out, axis=0)


def _sample_raw_powerlaw(spec: RegimeSpec, rng: np.random.Generator, size: int) -> np.ndarray:
    y = rng.pareto(spec.power_alpha, size=size)
    x = spec.power_xmin * (1.0 + y)
    return x


def _sample_raw_trunc_powerlaw(spec: RegimeSpec, rng: np.random.Generator, size: int) -> np.ndarray:
    out = []
    needed = size
    while needed > 0:
        cand = _sample_raw_powerlaw(spec, rng, max(needed * 3, 3000))
        cand = cand[cand <= spec.trunc_powerlaw_max]
        if cand.size > 0:
            take = min(needed, cand.size)
            out.append(cand[:take])
            needed -= take
    return np.concatenate(out, axis=0)


def sample_raw_by_family(spec: RegimeSpec, rng: np.random.Generator, size: int) -> np.ndarray:
    family = spec.dist_family
    if family == "uniform":
        return _sample_raw_uniform(spec, rng, size)
    elif family == "trunc_light":
        return _sample_raw_trunc_light(spec, rng, size)
    elif family == "lognormal":
        return _sample_raw_lognormal(spec, rng, size)
    elif family == "trunc_lognormal":
        return _sample_raw_trunc_lognormal(spec, rng, size)
    elif family == "powerlaw":
        return _sample_raw_powerlaw(spec, rng, size)
    elif family == "trunc_powerlaw":
        return _sample_raw_trunc_powerlaw(spec, rng, size)
    else:
        raise ValueError(f"Unknown dist_family: {family}")


# =========================================================
# 关键：完整机制校准
# =========================================================
_CALIBRATION_CACHE: Dict[str, float] = {}


def _sample_one_tx_with_scale(
    spec: RegimeSpec,
    rng: np.random.Generator,
    in_burst: bool,
    base_scale: float,
) -> int:
    raw = float(sample_raw_by_family(spec, rng, 1)[0])

    tx = raw * base_scale
    if in_burst:
        tx *= spec.burst_size_multiplier

    tx = max(spec.min_tx, min(float(tx), spec.max_tx))
    return int(round(tx))


def _simulate_episode_with_scale_and_mask(
    spec: RegimeSpec,
    episode_length: int,
    rng: np.random.Generator,
    base_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    txs = np.zeros(episode_length, dtype=np.int32)
    burst_mask = np.zeros(episode_length, dtype=bool)

    burst_remaining = 0

    for t in range(episode_length):
        if burst_remaining > 0:
            in_burst = True
            burst_remaining -= 1
        else:
            if spec.bursty and spec.burst_start_prob > 0 and rng.random() < spec.burst_start_prob:
                burst_remaining = max(1, int(rng.poisson(spec.burst_length_mean)))
                in_burst = True
                burst_remaining -= 1
            else:
                in_burst = False

        burst_mask[t] = in_burst
        txs[t] = _sample_one_tx_with_scale(
            spec=spec,
            rng=rng,
            in_burst=in_burst,
            base_scale=base_scale,
        )

    return txs, burst_mask


def get_effective_mean_scale(
    spec: RegimeSpec,
    calibration_sample_size: int,
    seed: int = 1234567,
    n_iter: int = 3,
) -> float:
    """
    不只对 raw family 校准，
    而是对“raw family + burst + clipping + rounding”的完整机制校准。
    """
    cache_key = f"{spec.key}|{calibration_sample_size}|effective"
    if cache_key in _CALIBRATION_CACHE:
        return _CALIBRATION_CACHE[cache_key]

    # 先按 raw family 粗校准
    rng0 = build_rng(seed)
    raw = sample_raw_by_family(spec, rng0, calibration_sample_size)
    raw_mean = float(np.mean(raw))
    scale = spec.target_mean / raw_mean if raw_mean > 0 else 1.0

    # 再对完整机制做多轮修正
    steps_per_episode = min(1000, calibration_sample_size)
    num_episodes = max(20, calibration_sample_size // steps_per_episode)

    for i in range(n_iter):
        sim_vals = []

        for ep in range(num_episodes):
            rng = build_rng(seed + 10_000 * (i + 1) + ep)
            ep_vals, _ = _simulate_episode_with_scale_and_mask(
                spec=spec,
                episode_length=steps_per_episode,
                rng=rng,
                base_scale=scale,
            )
            sim_vals.append(ep_vals)

        sim = np.concatenate(sim_vals).astype(np.float64)
        realized_mean = float(np.mean(sim))
        if realized_mean > 0:
            scale *= spec.target_mean / realized_mean

    _CALIBRATION_CACHE[cache_key] = scale
    return scale


# =========================================================
# episode / pool 生成
# =========================================================
def generate_regime_episode(
    spec: RegimeSpec,
    episode_length: int,
    rng: np.random.Generator,
    calibration_sample_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    scale = get_effective_mean_scale(
        spec=spec,
        calibration_sample_size=calibration_sample_size,
    )
    return _simulate_episode_with_scale_and_mask(
        spec=spec,
        episode_length=episode_length,
        rng=rng,
        base_scale=scale,
    )


def generate_regime_pool(
    regime_name: str,
    num_episodes: int,
    episode_length: int,
    base_seed: int,
    calibration_sample_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    spec = REGIME_SPECS[regime_name]
    pool = np.zeros((num_episodes, episode_length), dtype=np.int32)
    burst_mask_pool = np.zeros((num_episodes, episode_length), dtype=bool)

    for ep in range(num_episodes):
        rng = build_rng(base_seed + ep)
        txs, burst_mask = generate_regime_episode(
            spec=spec,
            episode_length=episode_length,
            rng=rng,
            calibration_sample_size=calibration_sample_size,
        )
        pool[ep] = txs
        burst_mask_pool[ep] = burst_mask

    return pool, burst_mask_pool


def generate_mixed_equal_pool(
    regime_order: List[str],
    total_episodes: int,
    episode_length: int,
    base_seed: int,
    calibration_sample_size: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    pieces = []
    mask_pieces = []
    counts = {}

    n_regimes = len(regime_order)
    base_each = total_episodes // n_regimes
    remainder = total_episodes % n_regimes

    cursor_seed = base_seed
    for i, regime_name in enumerate(regime_order):
        count = base_each + (1 if i < remainder else 0)
        counts[regime_name] = count
        part, part_mask = generate_regime_pool(
            regime_name,
            count,
            episode_length,
            cursor_seed,
            calibration_sample_size,
        )
        pieces.append(part)
        mask_pieces.append(part_mask)
        cursor_seed += 1_000_000

    pool = np.concatenate(pieces, axis=0)
    burst_mask_pool = np.concatenate(mask_pieces, axis=0)

    shuffle_rng = build_rng(base_seed + 999_999)
    perm = shuffle_rng.permutation(pool.shape[0])
    pool = pool[perm]
    burst_mask_pool = burst_mask_pool[perm]

    return pool, burst_mask_pool, counts


def rebuild():
    DATA_POOL_DIR.mkdir(parents=True, exist_ok=True)
    with (HERE / "transaction_pool_seed_manifest.csv").open() as stream:
        spec = list(csv.DictReader(stream))
    with (HERE / "transaction_pool_fingerprints.csv").open() as stream:
        expected = list(csv.DictReader(stream))
    if len(spec) != 14 or len(expected) != 14:
        raise ValueError("Incomplete RQ1 pool specification")
    for row, record in zip(spec, expected):
        output = DATA_POOL_DIR / record["file_name"]
        regime = row["regime"]
        if regime != record["regime"]:
            raise ValueError("Regimes out of order")
        if output.exists():
            arr = np.load(output, allow_pickle=False)
        else:
            args = int(row["episodes"]), int(row["horizon"]), int(row["seed"]), 200_000
            if regime == "all":
                arr = generate_mixed_equal_pool(REGIME_ORDER, *args)[0]
            else:
                arr = generate_regime_pool(regime, *args)[0]
        # The historical fingerprints use raw little-endian int32 bytes, without .npy headers.
        digest = md5(arr.astype("<i4", copy=False).tobytes()).hexdigest()
        if (
            digest != record["md5"]
            or arr.dtype != np.int32
            or arr.shape != (int(row["episodes"]), int(row["horizon"]))
        ):
            raise ValueError(f"Unexpected array for {output.name}: {digest}")
        if not output.exists():
            with output.open("xb") as stream:
                np.save(stream, arr, allow_pickle=False)
        print("Verified", output.name, flush=True)


if __name__ == "__main__":
    rebuild()
