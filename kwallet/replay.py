"""Deterministic CPU evaluation. Keep accounting in float64 even for fractional capacity."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .env import Config, accounting, action_pair, initial, transition
from .features import observe
from .models import make_model


def load_policy(path, digest):
    """Accept an original selected Set-SC checkpoint or its tensor-only export."""
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong checkpoint digest for {path.name}")
    policy = make_model("Set-SC-PPO", 24)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            state = {name: torch.from_numpy(array) for name, array in archive.items()}
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    policy.load_state_dict(state, strict=True)
    return policy.eval()


@torch.inference_mode()
def scalar(policy, cfg, requests):
    """Original observation, policy and E0. Return accounting and the action digest."""
    if len(requests) != cfg.horizon:
        raise ValueError("Wrong stream length")
    state, trace = initial(cfg), sha256()
    for request in requests:
        obs = observe(cfg, state, int(request))
        s, f = policy.sample(obs, deterministic=True)[0][0].tolist()
        trace.update(bytes((s, f)))
        state, _, _ = transition(cfg, state, int(request), action_pair(s, f, cfg.k))
    return accounting(cfg, state), trace.hexdigest()


@torch.inference_mode()
def batched(policy, cfg: Config, requests):
    """Evaluate independent streams in parallel. CPU reduction order can affect close logits."""
    if (
        requests.ndim != 2
        or requests.shape[1] != cfg.horizon
        or not np.issubdtype(requests.dtype, np.integer)
        or np.any(requests <= 0)
    ):
        raise ValueError("Expected a batch of positive integer request streams")
    n, k, w = len(requests), cfg.k, cfg.w
    row = torch.arange(n)
    balance = torch.full((n, k), w, dtype=torch.float64)
    timer = torch.zeros((n, k), dtype=torch.int64)
    noop = torch.ones((n, 1), dtype=torch.bool)
    tokens = torch.empty((n, k, 4))
    glob = torch.empty((n, 4))
    glob[:, 1], glob[:, 2] = cfg.fee / w, 1 / k
    settled = torch.zeros(n, dtype=torch.int64)
    count = torch.zeros_like(settled)
    accepted = torch.zeros_like(settled)
    for t, amount in enumerate(torch.as_tensor(requests.T.copy(), dtype=torch.int64)):
        available = timer == 0
        eligible = available & (balance >= amount[:, None])
        tokens[:, :, 0] = balance / w
        tokens[:, :, 1] = available
        tokens[:, :, 2] = timer.double() / cfg.F
        tokens[:, :, 3] = eligible
        glob[:, 0] = amount.double() / w
        glob[:, 3] = t / max(cfg.horizon - 1, 1)
        obs = {
            "tokens": tokens,
            "global": glob,
            "settle_mask": torch.cat((eligible, noop), 1),
            "flush_mask": torch.cat((available, noop), 1),
        }
        s = policy.settle_logits(obs).argmax(1)
        f = policy.flush_logits(obs, s).argmax(1)
        flush = f != k
        idx = row[flush], f[flush]
        timer[idx], balance[idx] = cfg.F, 0.0
        count += flush
        # A chosen wallet can be flushed before settlement on this very step.
        pay = (s != k) & (s != f)
        balance[row[pay], s[pay]] -= amount[pay].double()
        accepted += pay
        settled += amount * pay
        timer.sub_(1)
        balance[timer == 0] = w
        timer.clamp_(min=0)
    return np.column_stack((settled.numpy(), count.numpy(), accepted.numpy()))
