"""RQ1 flat environment, 12-regime pool I/O and evaluation helpers."""

from __future__ import annotations

import hashlib
import os
from collections import deque
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .pools import DATA_POOL_DIR as DATA_POOL_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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
DEFAULT_MIX_EQ_MASTER = (
    "MIX12_EQ_US_TLS_LNS_TLNS_TPLS_PLS_UB_TLB_LNB_TLNB_TPLB_PLB_master_T1000.npy"
)
DEFAULT_MIX_EQ_VAL = "MIX12_EQ_US_TLS_LNS_TLNS_TPLS_PLS_UB_TLB_LNB_TLNB_TPLB_PLB_val_T1000.npy"
DEFAULT_STATIC_EVAL_FILES = {r: f"{r}_static_eval_T1000.npy" for r in REGIME_ORDER}


def count_parameters(model: nn.Module) -> Dict[str, int]:
    return {
        "total": int(sum(p.numel() for p in model.parameters())),
        "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
    }


def train_pool_file_for_regime(train_regime: str) -> str:
    if train_regime == "MIX12_EQ":
        return DEFAULT_MIX_EQ_MASTER
    if train_regime in REGIME_ORDER:
        return f"{train_regime}_static_master_T1000.npy"
    raise ValueError(f"Unknown train_regime={train_regime}. Use MIX12_EQ or one of {REGIME_ORDER}")


def load_tx_pool(pool_path: str, expected_steps: int) -> np.ndarray:
    if not os.path.exists(pool_path):
        raise FileNotFoundError(f"Pool file not found: {pool_path}")
    if pool_path.endswith(".npy"):
        tx_pool = np.load(pool_path)
    elif pool_path.endswith(".json"):
        with open(pool_path, "r", encoding="utf-8") as f:
            tx_pool = np.array(json.load(f), dtype=np.int32)
    else:
        raise ValueError(f"Unsupported pool format: {pool_path}")
    if tx_pool.ndim != 2:
        raise ValueError(f"tx_pool must be 2D [episodes, steps], got ndim={tx_pool.ndim}")
    if tx_pool.shape[1] != expected_steps:
        raise ValueError(f"Expected steps={expected_steps}, got {tx_pool.shape[1]}")
    return tx_pool


def verify_data_integrity(pool_path: str, expected_steps: int, label: str = "") -> bool:
    try:
        tx_pool = load_tx_pool(pool_path, expected_steps)
        pool_hash = hashlib.md5(tx_pool.tobytes()).hexdigest()
        print(f"[data] {label} shape={tx_pool.shape} md5={pool_hash} path={pool_path}")
        return True
    except Exception as exc:
        print(f"[data] failed {label}: {exc}")
        return False


def compute_pool_fingerprint(pool_path: str, expected_steps: int) -> Dict[str, Any]:
    tx_pool = load_tx_pool(pool_path, expected_steps)
    return {
        "path": pool_path,
        "shape": [int(x) for x in tx_pool.shape],
        "md5": hashlib.md5(tx_pool.tobytes()).hexdigest(),
    }


def build_pool_fingerprints(config: Dict[str, Any], paths: Dict[str, Any]) -> Dict[str, Any]:
    train_steps = int(config["train"]["max_steps"])
    eval_steps = int(config["eval"]["max_steps"])
    return {
        "train": compute_pool_fingerprint(paths["train_pool_path"], train_steps),
        "validation": compute_pool_fingerprint(paths["val_pool_path"], train_steps),
        "eval": {
            regime: compute_pool_fingerprint(pool_path, eval_steps)
            for regime, pool_path in paths["test_pool_paths"].items()
        },
    }


class KWalletEnv:
    """
    Shared fixed-setting K-wallet environment for both benchmark modes.

    Leakage rule:
    - At decision step t, current_tx is tx[t].
    - recent_tx_window is exactly tx[max(0, t-W):t], i.e. only transactions
      already processed before the current decision.
    - tx_history is appended only after tx[t] has been processed in step().
    """

    def __init__(
        self,
        C: float = 1200.0,
        k: int = 3,
        F: int = 3,
        max_transaction: int = 1000,
        max_steps: int = 1000,
        seed: int = 123,
        model_mode: str = "attn_context",
        attention_window_size: int = 50,
        enable_shaping: bool = False,
        alpha_drop: float = 0.02,
        beta_flush: float = 0.01,
    ):
        if model_mode not in {"baseline", "attn_context"}:
            raise ValueError(f"Unsupported model_mode={model_mode}")
        self.C = float(C)
        self.k = int(k)
        self.F = int(F)
        self.max_transaction = int(max_transaction)
        self.max_steps = int(max_steps)
        self.wallet_size = self.C / self.k
        self.num_actions = (self.k + 1) ** 2

        self.model_mode = model_mode
        self.attention_window_size = int(attention_window_size)
        self.tx_history = deque(maxlen=self.attention_window_size)

        self.enable_shaping = bool(enable_shaping)
        self.alpha_drop = float(alpha_drop)
        self.beta_flush = float(beta_flush)
        self.IMBALANCE_PENALTY = 0.02
        self.WASTEFUL_REFRESH_PENALTY = 0.02
        self.WASTEFUL_REFRESH_THRESH = 0.6
        self.INVALID_ACTION_PENALTY = 0.05

        self.rng = np.random.default_rng(seed)
        self._tx_stream: Optional[List[int]] = None
        self._recent_tx_cache: Optional[np.ndarray] = None
        self._recent_mask_cache: Optional[np.ndarray] = None
        self.reset()

    @property
    def base_state_size(self) -> int:
        return 3 * self.k + 2

    @property
    def state_size(self) -> int:
        if self.model_mode == "baseline":
            return self.base_state_size
        return self.base_state_size + 2 * self.attention_window_size

    def reset(self, tx_stream: Optional[np.ndarray | List[int]] = None) -> np.ndarray:
        self.wallets = [self.wallet_size] * self.k
        self.freeze_until = [-1] * self.k
        self.pending_refill = [False] * self.k

        self.total_settled = 0.0
        self.total_accepted = 0.0
        self.num_flushes = 0
        self.drops = 0
        self.oversize_drops = 0
        self.insufficient_drops = 0
        self.time = 0
        self.tx_history.clear()

        if tx_stream is not None:
            self._tx_stream = [int(x) for x in tx_stream]
        else:
            self._tx_stream = [
                int(self.rng.integers(1, self.max_transaction + 1)) for _ in range(self.max_steps)
            ]
        self._build_recent_context_cache()

        self.current_tx = self._tx_stream[self.time]
        return self._get_state()

    def _usable(self, i: int) -> bool:
        return self.time > self.freeze_until[i]

    def _get_base_state(self) -> List[float]:
        state = []
        for w in self.wallets:
            state.append(w / self.wallet_size)
        for i in range(self.k):
            state.append(0.0 if self._usable(i) else 1.0)
        for i in range(self.k):
            rem = max(0, self.freeze_until[i] - self.time)
            state.append((rem / self.F) if self.F > 0 else 0.0)
        state.append(self.current_tx / self.max_transaction)
        state.append(self.time / max(1, self.max_steps - 1))
        return state

    def _build_recent_context_cache(self) -> None:
        if self.model_mode != "attn_context":
            self._recent_tx_cache = None
            self._recent_mask_cache = None
            return

        n_steps = len(self._tx_stream)
        window = self.attention_window_size
        values = np.zeros((n_steps, window), dtype=np.float32)
        masks = np.zeros((n_steps, window), dtype=np.float32)
        tx = np.asarray(self._tx_stream, dtype=np.float32) / float(self.max_transaction)

        for t in range(n_steps):
            start = max(0, t - window)
            hist = tx[start:t]
            hist_len = int(hist.shape[0])
            if hist_len > 0:
                values[t, window - hist_len :] = hist
                masks[t, window - hist_len :] = 1.0

        self._recent_tx_cache = values
        self._recent_mask_cache = masks

    def _get_recent_tx_window_and_mask(self) -> Tuple[np.ndarray, np.ndarray]:
        if (
            self._recent_tx_cache is not None
            and self._recent_mask_cache is not None
            and self.time < self._recent_tx_cache.shape[0]
        ):
            return self._recent_tx_cache[self.time], self._recent_mask_cache[self.time]

        hist = list(self.tx_history)
        if len(hist) > self.attention_window_size:
            hist = hist[-self.attention_window_size :]
        pad_len = self.attention_window_size - len(hist)
        padded = [0.0] * pad_len + hist
        valid_mask = [0.0] * pad_len + [1.0] * len(hist)
        values = np.array([float(x) / self.max_transaction for x in padded], dtype=np.float32)
        return values, np.array(valid_mask, dtype=np.float32)

    def get_recent_tx_debug(self) -> Tuple[List[int], List[float]]:
        hist = list(self.tx_history)
        pad_len = self.attention_window_size - len(hist)
        padded = [0] * pad_len + [int(x) for x in hist]
        valid_mask = [0.0] * pad_len + [1.0] * len(hist)
        return padded, valid_mask

    def _get_state(self) -> np.ndarray:
        state = self._get_base_state()
        if self.model_mode == "attn_context":
            recent_tx, recent_mask = self._get_recent_tx_window_and_mask()
            return np.concatenate(
                [np.array(state, dtype=np.float32), recent_tx, recent_mask]
            ).astype(
                np.float32,
                copy=False,
            )
        return np.array(state, dtype=np.float32)

    def _decode_action(self, action_int: int) -> Tuple[int, int]:
        if not (0 <= action_int < self.num_actions):
            raise ValueError(f"Action out of range: {action_int}")
        base = self.k + 1
        settle_choice = action_int // base
        flush_choice = action_int % base
        return settle_choice, flush_choice

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        reward = 0.0
        flushes_this_step = 0
        refresh_targets = []
        tx = self.current_tx
        settle_choice, flush_choice = self._decode_action(action)
        pre_refresh_balances = {i: self.wallets[i] for i in range(self.k)}

        if flush_choice < self.k:
            if self._usable(flush_choice):
                self.pending_refill[flush_choice] = True
                self.wallets[flush_choice] = 0.0
                self.freeze_until[flush_choice] = self.time + self.F - 1
                self.num_flushes += 1
                flushes_this_step += 1
                refresh_targets.append(flush_choice)
            elif self.enable_shaping:
                reward -= self.INVALID_ACTION_PENALTY

        fit_idx = None
        if tx > self.wallet_size:
            self.drops += 1
            self.oversize_drops += 1
            reward -= self.alpha_drop
        elif settle_choice < self.k:
            if (
                self._usable(settle_choice)
                and (settle_choice not in refresh_targets)
                and self.wallets[settle_choice] >= tx
            ):
                self.wallets[settle_choice] -= tx
                self.total_settled += tx
                self.total_accepted += tx
                reward += float(tx) / self.max_transaction
                fit_idx = settle_choice
            else:
                self.drops += 1
                self.insufficient_drops += 1
                reward -= self.alpha_drop
        else:
            self.drops += 1
            self.insufficient_drops += 1
            reward -= self.alpha_drop

        reward -= self.beta_flush * flushes_this_step

        if self.enable_shaping:
            usable_balances = [self.wallets[i] for i in range(self.k) if self._usable(i)]
            if len(usable_balances) >= 2:
                std_norm = float(np.std(np.array(usable_balances)) / self.wallet_size)
                reward -= self.IMBALANCE_PENALTY * std_norm
            for i in refresh_targets:
                if (pre_refresh_balances[i] / self.wallet_size) >= self.WASTEFUL_REFRESH_THRESH:
                    reward -= self.WASTEFUL_REFRESH_PENALTY

        self.tx_history.append(float(tx))
        self.time += 1

        for i in range(self.k):
            if self.pending_refill[i] and self._usable(i):
                self.wallets[i] = self.wallet_size
                self.pending_refill[i] = False

        if self.time < len(self._tx_stream):
            self.current_tx = self._tx_stream[self.time]

        done = self.time >= self.max_steps
        info = {
            "fit_idx": fit_idx,
            "tx": tx,
            "settle_choice": settle_choice,
            "flush_choice": flush_choice,
            "settled_value": float(tx if fit_idx is not None else 0.0),
            "accepted": bool(fit_idx is not None),
            "dropped": bool(fit_idx is None and tx <= self.wallet_size),
            "oversize_dropped": bool(tx > self.wallet_size),
            "flushes_this_step": flushes_this_step,
        }
        return self._get_state(), float(reward), bool(done), info

    def get_metrics(self) -> Dict[str, float]:
        return {
            "settled": self.total_settled,
            "drops": self.drops,
            "oversize_drops": self.oversize_drops,
            "insufficient_drops": self.insufficient_drops,
            "flushes": self.num_flushes,
            "utilization": self.total_accepted / (self.C * self.max_steps),
            "avg_tx_value": self.total_settled / max(1, self.max_steps - self.drops),
            "drop_rate": self.drops / self.max_steps,
        }


def run_leakage_sanity_checks(config: Dict[str, Any]) -> None:
    env_cfg = config["env"]
    attn_cfg = config["attention_context"]
    window_size = 5
    toy_stream = [101, 202, 303, 404, 505, 606, 707]
    env = KWalletEnv(
        C=env_cfg["C"],
        k=env_cfg["k"],
        F=env_cfg["F"],
        max_transaction=env_cfg["T"],
        max_steps=len(toy_stream),
        seed=config["seed"],
        model_mode="attn_context",
        attention_window_size=window_size,
        enable_shaping=env_cfg["enable_shaping"],
        alpha_drop=config["reward"]["alpha_drop"],
        beta_flush=config["reward"]["beta_flush"],
    )
    env.reset(tx_stream=toy_stream)
    padded, mask = env.get_recent_tx_debug()
    if padded != [0] * window_size or mask != [0.0] * window_size:
        raise AssertionError("Leakage check failed after reset: recent window must be all padding.")

    for t in range(len(toy_stream)):
        padded, mask = env.get_recent_tx_debug()
        expected_hist = toy_stream[max(0, t - window_size) : t]
        expected = [0] * (window_size - len(expected_hist)) + expected_hist
        expected_mask = [0.0] * (window_size - len(expected_hist)) + [1.0] * len(expected_hist)
        if padded != expected:
            raise AssertionError(
                f"Leakage check failed at t={t}: got {padded}, expected {expected}"
            )
        if mask != expected_mask:
            raise AssertionError(
                f"Mask check failed at t={t}: got {mask}, expected {expected_mask}"
            )
        future_values = set(toy_stream[t + 1 :])
        observed_nonzero = {x for x in padded if x != 0}
        if observed_nonzero.intersection(future_values):
            raise AssertionError(f"Future value leaked into state at t={t}: {observed_nonzero}")
        if t < len(toy_stream) - 1:
            env.step(env.k * (env.k + 1) + env.k)

    if attn_cfg.get("window_size", 50) <= 0:
        raise AssertionError("Attention window_size must be positive.")
    print("[leakage] sanity checks passed: recent window uses only tx[max(0,t-W):t].")


class RecentTxAttentionEncoder(nn.Module):
    def __init__(
        self,
        window_size: int,
        d_model: int = 32,
        n_heads: int = 2,
        context_dim: int = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.tx_projection = nn.Linear(1, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, window_size, d_model))
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.out = nn.Sequential(
            nn.Linear(d_model, context_dim),
            nn.ReLU(),
        )

    def forward(self, recent_tx: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # recent_tx: [batch, window], valid_mask: [batch, window], 1=real tx, 0=padding
        valid_bool = valid_mask > 0.5
        key_padding_mask = ~valid_bool
        all_padding = ~valid_bool.any(dim=1)
        if all_padding.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_padding] = False

        x = self.tx_projection(recent_tx.unsqueeze(-1)) + self.pos_embedding
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ffn(x))

        masked = x * valid_bool.unsqueeze(-1).float()
        denom = valid_bool.sum(dim=1, keepdim=True).clamp(min=1).float()
        pooled = masked.sum(dim=1) / denom
        context = self.out(pooled)
        context = context * (~all_padding).unsqueeze(1).float()
        return context


def compute_cross_regime_aggregate(test_results: Dict[str, Any]) -> Dict[str, float]:
    val_accs = [test_results[r]["summary"]["value_accept_ratio"]["mean"] for r in test_results]
    drops = [test_results[r]["summary"]["drops"]["mean"] for r in test_results]
    flushes = [test_results[r]["summary"]["flushes"]["mean"] for r in test_results]
    return {
        "mean_value_accept_ratio": float(np.mean(val_accs)),
        "worst_regime_value_accept_ratio": float(np.min(val_accs)),
        "std_value_accept_ratio_across_regimes": float(np.std(val_accs)),
        "mean_drops": float(np.mean(drops)),
        "mean_flushes": float(np.mean(flushes)),
    }
