"""Six learner interfaces; all tensors stay on CPU. Set shapes are k independent."""

import math
import torch
from torch import nn
from torch.distributions import Categorical

PPO_METHODS = ("JA-PPO", "IFAC-PPO", "Flat-SC-PPO", "Set-SC-PPO", "Set-Independent-PPO")
LEARNERS = ("Joint-Double-DQN",) + PPO_METHODS


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Linear(h, b))


def check_observation(o):
    x, g = o["tokens"], o["global"]
    if x.device.type != "cpu" or g.device.type != "cpu":
        raise ValueError("CPU-only observations")
    if x.ndim != 3 or x.shape[-1] != 4 or g.shape != (x.shape[0], 4) or x.shape[1] < 1:
        raise ValueError("Expected tokens[B,k,4], physical global[B,4]")
    if not bool(torch.isfinite(x).all() and torch.isfinite(g).all()):
        raise ValueError("Nonfinite observation")
    for name in ("settle_mask", "flush_mask"):
        m = o[name]
        if (
            m.device.type != "cpu"
            or m.dtype != torch.bool
            or m.shape != (x.shape[0], x.shape[1] + 1)
            or not bool(m[:, -1].all())
        ):
            raise ValueError("Invalid action mask or missing NOOP")
    return x.shape[:2]


def flat(o):
    return torch.cat([o["tokens"].flatten(1), o["global"]], -1)


def masked(logits, mask):
    return logits.masked_fill(~mask, -torch.inf)


def joint_mask(o):
    return (o["settle_mask"].unsqueeze(2) & o["flush_mask"].unsqueeze(1)).flatten(1)


def actor_init(head):
    nn.init.normal_(head[-1].weight, std=0.01)
    nn.init.zeros_(head[-1].bias)


class CPUModel(nn.Module):
    def to(self, *args, **kwargs):
        device = kwargs.get(
            "device", args[0] if args and isinstance(args[0], (str, torch.device)) else "cpu"
        )
        if torch.device(device).type != "cpu":
            raise ValueError("CPU-only model")
        return super().to(*args, **kwargs)

    def cuda(self, *args, **kwargs):
        raise ValueError("CPU-only model")


class JointDQN(CPUModel):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.q = nn.Sequential(
            nn.Linear(4 * k + 4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, (k + 1) ** 2),
        )

    def forward(self, o, apply_mask=True):
        _, k = check_observation(o)
        if k != self.k:
            raise ValueError("Fixed-k DQN")
        q = self.q(flat(o))
        return masked(q, joint_mask(o)) if apply_mask else q


class Policy(CPUModel):
    def __init__(self, method, k=None):
        super().__init__()
        if method not in PPO_METHODS:
            raise ValueError("Unknown PPO method")
        self.method, self.k = method, k
        self.is_set = method.startswith("Set-")
        self.conditional = method in {"Flat-SC-PPO", "Set-SC-PPO"}
        if self.is_set:
            self.encoder = mlp(4, 64, 64)
            self.settle_wallet, self.settle_noop = mlp(132, 64, 1), mlp(68, 64, 1)
            if self.conditional:
                self.null = nn.Parameter(torch.zeros(64))
                self.flush_wallet, self.flush_noop = mlp(198, 64, 1), mlp(133, 64, 1)
            else:
                # No selected vector, same-wallet flag, or settlement NOOP flag exists.
                self.flush_wallet, self.flush_noop = mlp(132, 64, 1), mlp(68, 64, 1)
            self.critic = mlp(68, 64, 1)
            for head in (self.settle_wallet, self.settle_noop, self.flush_wallet, self.flush_noop):
                actor_init(head)
        else:
            if type(k) is not int or k < 1:
                raise ValueError("Flat policies require fixed k")
            self.encoder = mlp(4 * k + 4, 128, 128)
            self.critic = nn.Linear(128, 1)
            if method == "JA-PPO":
                self.joint = mlp(128, 128, (k + 1) ** 2)
                actor_init(self.joint)
            else:
                self.settle = mlp(128, 128, k + 1)
                if self.conditional:
                    self.selected = nn.Embedding(k + 1, 32)
                self.flush = mlp(160 if self.conditional else 128, 128, k + 1)
                actor_init(self.settle)
                actor_init(self.flush)

    def to(self, *args, **kwargs):
        device = kwargs.get(
            "device", args[0] if args and isinstance(args[0], (str, torch.device)) else "cpu"
        )
        if torch.device(device).type != "cpu":
            raise ValueError("CPU-only policy")
        return super().to(*args, **kwargs)

    def representations(self, o):
        _, k = check_observation(o)
        if self.is_set:
            h = self.encoder(o["tokens"])
            g = torch.cat([h.mean(1), o["global"]], -1)
            return h, g
        if k != self.k:
            raise ValueError("Flat policy cannot change wallet count")
        g = self.encoder(flat(o))
        return None, g

    @staticmethod
    def prior(k, dtype):
        return torch.tensor([-math.log(k)] * k + [-math.log(24)], dtype=dtype)

    def settle_logits(self, o):
        h, g = self.representations(o)
        if self.method == "JA-PPO":
            p = self.joint_logits(o).reshape(-1, self.k + 1, self.k + 1)
            return torch.logsumexp(p, 2)
        if self.is_set:
            k = h.shape[1]
            z = torch.cat(
                [
                    self.settle_wallet(torch.cat([h, g[:, None].expand(-1, k, -1)], -1)).squeeze(
                        -1
                    ),
                    self.settle_noop(g),
                ],
                -1,
            )
        else:
            k = self.k
            z = self.settle(g)
        return masked(z + self.prior(k, z.dtype), o["settle_mask"])

    def flush_logits(self, o, selected):
        h, g = self.representations(o)
        B, k = o["tokens"].shape[:2]
        if (
            selected.shape != (B,)
            or selected.dtype != torch.long
            or bool(((selected < 0) | (selected > k)).any())
        ):
            raise ValueError("selected must have shape [B], integer columns [0,k]")
        if self.method == "JA-PPO":
            return self.joint_logits(o).reshape(B, k + 1, k + 1)[torch.arange(B), selected]
        if self.is_set:
            gg = g[:, None].expand(-1, k, -1)
            if self.conditional:
                ns = (selected == k).to(g.dtype)[:, None]
                hs = h[torch.arange(B), selected.clamp(max=k - 1)]
                hs = torch.where(ns.bool(), self.null.expand(B, -1), hs)
                same = (torch.arange(k)[None] == selected[:, None]).to(g.dtype)[:, :, None]
                wi = torch.cat(
                    [h, hs[:, None].expand(-1, k, -1), gg, same, ns[:, None].expand(-1, k, -1)], -1
                )
                ni = torch.cat([hs, g, ns], -1)
            else:
                wi, ni = torch.cat([h, gg], -1), g
            z = torch.cat([self.flush_wallet(wi).squeeze(-1), self.flush_noop(ni)], -1)
        else:
            z = self.flush(torch.cat([g, self.selected(selected)], -1) if self.conditional else g)
        return masked(z + self.prior(k, z.dtype), o["flush_mask"])

    def joint_logits(self, o):
        _, g = self.representations(o)
        k = self.k
        p = self.prior(k, g.dtype)
        return masked(self.joint(g) + (p[:, None] + p[None, :]).flatten(), joint_mask(o))

    def value(self, o):
        return self.critic(self.representations(o)[1]).squeeze(-1)

    def sample(self, o, deterministic=False):
        with torch.no_grad():
            k = o["tokens"].shape[1]
            if self.method == "JA-PPO":
                d = Categorical(logits=self.joint_logits(o))
                a = d.logits.argmax(-1) if deterministic else d.sample()
                actions = torch.stack([a // (k + 1), a % (k + 1)], -1)
            else:
                ds = Categorical(logits=self.settle_logits(o))
                s = ds.logits.argmax(-1) if deterministic else ds.sample()
                df = Categorical(logits=self.flush_logits(o, s))
                f = df.logits.argmax(-1) if deterministic else df.sample()
                actions = torch.stack([s, f], -1)
            lp, _, v = self.evaluate(o, actions)
            return actions, lp, v

    def evaluate(self, o, actions):
        B, k = check_observation(o)
        if (
            actions.shape != (B, 2)
            or actions.dtype != torch.long
            or bool(((actions < 0) | (actions > k)).any())
        ):
            raise ValueError("Actions must be long[B,2]")
        if self.method == "JA-PPO":
            d = Categorical(logits=self.joint_logits(o))
            lp, ent = d.log_prob(actions[:, 0] * (k + 1) + actions[:, 1]), d.entropy()
        else:
            ds = Categorical(logits=self.settle_logits(o))
            df = Categorical(logits=self.flush_logits(o, actions[:, 0]))
            lp, ent = (
                ds.log_prob(actions[:, 0]) + df.log_prob(actions[:, 1]),
                ds.entropy() + df.entropy(),
            )
        return lp, ent, self.value(o)

    def joint_probabilities(self, o):
        if self.method == "JA-PPO":
            return self.joint_logits(o).softmax(-1).reshape(-1, self.k + 1, self.k + 1)
        B, k = check_observation(o)
        ps = self.settle_logits(o).softmax(-1)
        # Enumerate a fixed settlement column per call, never pass [B,K+1] into a gather.
        pf = torch.stack(
            [
                self.flush_logits(o, torch.full((B,), i, dtype=torch.long)).softmax(-1)
                for i in range(k + 1)
            ],
            1,
        )
        return ps[:, :, None] * pf

    def entropy_estimate(self, o, selected=None):
        """Current-policy conditional joint entropy with its score gradient term.

        For E_s[H_f(s)], differentiate both H_f and p_s. A fresh draw is
        required: using the rollout's old-policy settlement would be biased.
        The optional selected argument supports deterministic gradient tests.
        """
        if self.method == "JA-PPO":
            return Categorical(logits=self.joint_logits(o)).entropy()
        ds = Categorical(logits=self.settle_logits(o))
        if selected is None:
            selected = ds.sample()
        hf = Categorical(logits=self.flush_logits(o, selected)).entropy()
        if not self.conditional:
            return ds.entropy() + hf
        lp = ds.log_prob(selected)
        return ds.entropy() + hf + hf.detach() * (lp - lp.detach())


def make_model(method, k):
    if method not in LEARNERS:
        raise ValueError("Unregistered learner")
    return JointDQN(k) if method == "Joint-Double-DQN" else Policy(method, k)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
