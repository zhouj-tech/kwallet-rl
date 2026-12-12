"""Actual Double-DQN and clipped-PPO kernels; no scientific launch entry point."""

import copy
import random
from collections import deque
import torch
from torch.nn import functional as F
from .features import stack


class Replay:
    def __init__(self, capacity=1000, seed=0):
        if capacity < 1:
            raise ValueError("Replay capacity")
        self.data, self.rng = deque(maxlen=capacity), random.Random(seed)

    def add(self, obs, action, reward, next_obs, done):
        self.data.append(
            (
                {k: v.detach().clone() for k, v in obs.items()},
                int(action),
                float(reward),
                {k: v.detach().clone() for k, v in next_obs.items()},
                bool(done),
            )
        )

    def sample(self, batch):
        if batch < 1 or batch > len(self.data):
            raise ValueError("Replay sample unavailable")
        rows = self.rng.sample(list(self.data), batch)
        return (
            stack([r[0] for r in rows]),
            torch.tensor([r[1] for r in rows]),
            torch.tensor([r[2] for r in rows], dtype=torch.float32),
            stack([r[3] for r in rows]),
            torch.tensor([r[4] for r in rows]),
        )

    def state_dict(self):
        return {"capacity": self.data.maxlen, "data": list(self.data), "rng": self.rng.getstate()}

    def load_state_dict(self, state):
        self.data = deque(state["data"], maxlen=state["capacity"])
        self.rng.setstate(state["rng"])


@torch.no_grad()
def double_targets(online, target, next_obs, rewards, dones, gamma):
    best = online(next_obs).argmax(-1)
    target_values = target(next_obs).gather(1, best[:, None]).squeeze(1)
    return rewards + gamma * torch.where(dones, torch.zeros_like(target_values), target_values)


class DQNTrainer:
    def __init__(self, model, *, lr=3e-4, gamma=0.98, target_interval=10):
        self.model, self.target = model, copy.deepcopy(model)
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma, self.target_interval, self.updates = gamma, target_interval, 0

    def update(self, batch):
        obs, actions, rewards, next_obs, done = batch
        y = double_targets(self.model, self.target, next_obs, rewards, done, self.gamma)
        q = self.model(obs, apply_mask=False).gather(1, actions[:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite DQN loss")
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5, error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.model.state_dict())
        return float(loss.detach())

    def state_dict(self):
        return {
            "optimizer": self.optimizer.state_dict(),
            "target": self.target.state_dict(),
            "updates": self.updates,
            "gamma": self.gamma,
            "target_interval": self.target_interval,
        }

    def load_state_dict(self, s):
        self.optimizer.load_state_dict(s["optimizer"])
        self.target.load_state_dict(s["target"])
        self.updates, self.gamma, self.target_interval = (
            s["updates"],
            s["gamma"],
            s["target_interval"],
        )


def gae(rewards, values, dones, bootstrap=0.0, gamma=0.98, lam=0.95):
    advantages, carry = torch.zeros_like(rewards), torch.tensor(0.0)
    for t in reversed(range(len(rewards))):
        nxt = bootstrap if t == len(rewards) - 1 else values[t + 1]
        live = (~dones[t]).float()
        delta = rewards[t] + gamma * nxt * live - values[t]
        carry = delta + gamma * lam * live * carry
        advantages[t] = carry
    return advantages, advantages + values


def ppo_update(
    model,
    optimizer,
    obs,
    actions,
    old_logp,
    advantages,
    returns,
    *,
    clip=0.2,
    entropy_coef=0.01,
    epochs=1,
    batch_size=256,
):
    n = len(actions)
    if n < 1:
        raise ValueError("Empty rollout")
    advantages = advantages.detach()
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    old_logp, returns = old_logp.detach(), returns.detach()
    losses = []
    for _ in range(epochs):
        for idx in torch.randperm(n).split(batch_size):
            batch = {k: v[idx] for k, v in obs.items()}
            lp, _, val = model.evaluate(batch, actions[idx])
            ent = model.entropy_estimate(batch)
            ratio = (lp - old_logp[idx]).exp()
            actor = -torch.minimum(
                ratio * advantages[idx], ratio.clamp(1 - clip, 1 + clip) * advantages[idx]
            ).mean()
            loss = actor + 0.5 * (returns[idx] - val).square().mean() - entropy_coef * ent.mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    return sum(losses) / len(losses)
