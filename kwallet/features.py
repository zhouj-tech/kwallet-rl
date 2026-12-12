"""Common physical information. No F/tau task vector or history input."""

import torch
from .env import available, legal_masks


def observe(c, s, request):
    settle, flush = legal_masks(c, s, request)
    tokens = [
        [b / c.w, float(available(s, i)), (d - s.t) / c.F if d else 0, float(settle[i])]
        for i, (b, d) in enumerate(zip(s.balances, s.due))
    ]
    # fee is fixed; 10/w is a physical scaling feature, not a varying task input.
    physical = [request / c.w, 10 / c.w, 1 / c.k, s.t / max(1, c.horizon - 1)]
    return {
        "tokens": torch.tensor([tokens], dtype=torch.float32),
        "global": torch.tensor([physical], dtype=torch.float32),
        "settle_mask": torch.tensor([settle]),
        "flush_mask": torch.tensor([flush]),
    }


def stack(observations):
    if not observations:
        raise ValueError("Empty observation batch")
    return {k: torch.cat([o[k] for o in observations]) for k in observations[0]}
