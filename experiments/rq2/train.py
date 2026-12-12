"""Train one matched block. Short and full modes use separate, fresh run directories."""

import argparse
import csv
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from kwallet.env import Config, initial, action_pair, transition
from kwallet.features import observe, stack
from kwallet.learning import gae
from kwallet.models import make_model
from kwallet.replay import scalar
from kwallet.streams import REGIMES, generate_stream


def seed(key):
    namespace = "KWALLET-THESIS-REBUILD-v1-FORMAL120"
    return int.from_bytes(sha256(f"{namespace}|{key}".encode()).digest()[:8], "big")


def schedule(arm, episode):
    """episode uses zero-based indexing in the seed ledger."""
    k = (12, 24, 36)[episode % 3] if arm == "multi" else 24
    return k, REGIMES[episode % 4]


@contextmanager
def torch_domain(domains, name):
    old = torch.get_rng_state()
    torch.set_rng_state(domains[name])
    try:
        yield
    finally:
        domains[name] = torch.get_rng_state()
        torch.set_rng_state(old)


def rng_domains(job):
    return {
        key: torch.Generator().manual_seed(job["seeds"][key]).get_state()
        for key in ("rollout", "shuffle", "entropy")
    }


def grouped_ppo_update(model, optimizer, rows, domains, beta, *, epochs, batch_size):
    rewards = torch.tensor([r["reward"] for r in rows])
    values = torch.tensor([r["value"] for r in rows])
    adv, returns = gae(rewards, values, torch.tensor([r["done"] for r in rows]))
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    old = torch.tensor([r["logp"] for r in rows])
    actions = torch.tensor([r["action"] for r in rows], dtype=torch.long)
    updates, losses = 0, []
    for _ in range(epochs):
        with torch_domain(domains, "shuffle"):
            permutation = torch.randperm(len(rows))
        for idx in permutation.split(batch_size):
            groups = {}
            for i in idx.tolist():
                groups.setdefault(rows[i]["k"], []).append(i)
            loss = torch.tensor(0.0)
            for k in sorted(groups):
                ids = torch.tensor(groups[k])
                obs = stack([rows[i]["obs"] for i in ids.tolist()])
                lp, _, val = model.evaluate(obs, actions[ids])
                with torch_domain(domains, "entropy"):
                    ent = model.entropy_estimate(obs)
                ratio = (lp - old[ids]).exp()
                group_loss = -torch.minimum(
                    ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]
                ).mean()
                group_loss += 0.5 * (returns[ids] - val).square().mean() - beta * ent.mean()
                loss = loss + len(ids) / len(idx) * group_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach()))
    return {"optimizer_steps": updates, "mean_loss": sum(losses) / len(losses)}


def collect(model, domains, cfg, requests):
    state = initial(cfg)
    for i, request in enumerate(requests.tolist()):
        obs = observe(cfg, state, request)
        with torch_domain(domains, "rollout"):
            actions, logp, value = model.sample(obs)
        st, fl = actions[0].tolist()
        state, reward, _ = transition(cfg, state, request, action_pair(st, fl, cfg.k))
        yield dict(
            k=cfg.k,
            obs=obs,
            action=[st, fl],
            logp=float(logp[0]),
            value=float(value[0]),
            reward=reward,
            done=i + 1 == cfg.horizon,
        )


def train_arm(folder, block, arm, smoke, validation):
    seeds = {
        key: seed(f"{key}|Set-SC-PPO|block|{block}")
        for key in ("init", "rollout", "shuffle", "entropy")
    }
    episodes, horizon, interval = (12, 16, 12) if smoke else (960, 1000, 120)
    folder.mkdir()
    config = dict(
        block=block,
        arm=arm,
        smoke=smoke,
        seeds=seeds,
        episodes=episodes,
        horizon=horizon,
        validation_every=interval,
        torch=torch.__version__,
        numpy=np.__version__,
    )
    (folder / "protocol.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(seeds["init"]).get_state())
        model = make_model("Set-SC-PPO", 24)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    domains = rng_domains({"seeds": seeds})
    best = -float("inf")
    with (folder / "validation.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "mean_money", "checkpoint_sha256"])
        for start in range(0, episodes, 4):
            rows = []
            for i in range(start, start + 4):
                k, regime = schedule(arm, i)
                requests = generate_stream(regime, horizon, seed(f"train|{block}|{i}"))
                rows.extend(collect(model, domains, Config(k, k * 50, 3, horizon), requests))
            beta = 0.03 + (0.003 - 0.03) * (start // 4) / max(1, episodes // 4 - 1)
            grouped_ppo_update(
                model,
                optimizer,
                rows,
                domains,
                beta,
                epochs=1 if smoke else 4,
                batch_size=16 if smoke else 256,
            )
            episode = start + 4
            if episode % interval:
                continue
            checkpoint = folder / f"ep{episode:04d}.npz"
            np.savez(checkpoint, **{k: x.detach().numpy() for k, x in model.state_dict().items()})
            digest = sha256(checkpoint.read_bytes()).hexdigest()
            cfg = Config(24, 1200, 3, horizon)
            score = np.mean([scalar(model, cfg, seq)[0]["Money"] for seq in validation])
            writer.writerow([episode, score, digest])
            handle.flush()
            if score > best:  # strict improvement preserves earliest exact tie
                best = score
                selected = dict(
                    episode=episode, file=checkpoint.name, sha256=digest, money=float(score)
                )
            print(f"B{block:02d} {arm} episode={episode} validation Money={score:.3f}", flush=True)
    (folder / "selected.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=10, choices=range(50), metavar="0..49")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--smoke", action="store_true", help="12 short episodes per arm for software checks"
    )
    mode.add_argument(
        "--full", action="store_true", help="960,000 transitions per arm plus validation"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    validation = [
        generate_stream(g, 16 if args.smoke else 1000, seed(f"validation|{g}|{i}"))
        for g in REGIMES
        for i in range(1 if args.smoke else 4)
    ]
    for arm in ("multi", "single"):
        train_arm(args.out / arm, args.block, arm, args.smoke, validation)
    print("Smoke run only." if args.smoke else "Training and validation complete.")


if __name__ == "__main__":
    main()
