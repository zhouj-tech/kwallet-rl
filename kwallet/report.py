"""Rebuild the result tables from numeric observations, without PyTorch or checkpoints."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.stats import t

from .streams import REGIMES, generate_stream

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"
COUNTS = (8, 18, 30, 48)
BUDGETS = (800, 900, 1000, 1200)
ARMS = ("multi", "single")
ACTORS = ("JA-PPO", "IFAC-PPO", "Flat-SC-PPO")
RULES = ("FlushAll", "FlushWhenFull")
FAMILIES = ("US", "TLS", "LNS", "TLNS", "TPLS", "PLS", "UB", "TLB", "LNB", "TLNB", "TPLB", "PLB")
SEEDS = (123, 323, 532, 777, 999, 2027, 3407, 4501, 6101, 8888)
PANELS = {"w1": (0, 10, 80), "w2": (10, 40, 320), "c": (0, 50, 320)}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_files():
    hashes = (DATA / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    names = set()
    for row in hashes:
        digest, name = row.split("  ")
        require(name == Path(name).name and name not in names, "Invalid manifest")
        names.add(name)
        actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        require(actual == digest, f"Input digest mismatch: {name}")
    expected = {
        "rq1.csv",
        "rq1_runs.csv",
        "rq2_runs.csv",
        "panels.csv",
        "w1_streams.npz",
        "w1.npz",
        "w2.npz",
        "c_original.npz",
        "c_replay.npz",
        "rq1_validation.csv",
        "rq2_validation.csv",
        "masked_wide.csv",
        "masked_summary.csv",
    }
    require(names == expected, "Incomplete input manifest")


def paired(values):
    """Two-sided, pointwise Student t interval. Each value represents one matched pair."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    require(n > 1 and values.ndim == 1 and np.isfinite(values).all(), "Invalid paired data")
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    return from_moments(n, mean, sd, int((values > 0).sum()))


def from_moments(n, mean, sd, positive):
    require(n > 1 and sd > 0, "Degenerate contrast")
    se = sd / math.sqrt(n)
    margin = t.ppf(0.975, n - 1) * se
    return dict(
        n=n,
        mean=mean,
        sd=sd,
        lower=mean - margin,
        upper=mean + margin,
        positive=positive,
        p=2 * t.sf(abs(mean / se), n - 1),
        holm=None,
    )


def holm(rows):
    """Apply step-down adjustment in place, over just the supplied family."""
    previous = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r["p"])):
        previous = min(1.0, max(previous, row["p"] * (len(rows) - i)))
        row["holm"] = previous


def check_selection():
    """Re-select each candidate from its validation curve, keeping the first exact tie."""
    for prefix, columns, score, stride, size in [
        ("rq1", ("C", "method", "seed"), "value_accept_ratio", 50, 20),
        ("rq2", ("block", "arm"), "money", 120, 8),
    ]:
        expected = {}
        for run in records(prefix + "_runs.csv"):
            if prefix == "rq2" and int(run["block"][1:]) < 10:
                continue  # The exploratory archive contains selection receipts only.
            expected[tuple(run[k] for k in columns)] = int(run["selected_episode"])
        curves = {}
        for r in records(prefix + "_validation.csv"):
            key = tuple(r[k] for k in columns)
            curves.setdefault(key, []).append((int(r["episode"]), float(r[score])))
        require(curves.keys() == expected.keys(), "Validation keys differ")
        for key, curve in curves.items():
            curve.sort()
            require(
                [ep for ep, _ in curve] == list(range(stride, stride * size + 1, stride)),
                f"Wrong validation grid: {key}",
            )
            require(all(math.isfinite(score) for _, score in curve), "Invalid score")
            require(max(curve, key=lambda x: x[1])[0] == expected[key], f"Wrong selection: {key}")


def masked_controls():
    """Appendix controls have separate two-sided Holm families and evaluation panels."""
    available = records("masked_summary.csv")
    tests = []
    for r in available:
        stats = from_moments(int(r["n"]), float(r["mean"]), float(r["sd"]), int(r["positive"]))
        tests.append(
            dict(source="moments", C=int(r["C"]), left=r["left"], right=r["right"], **stats)
        )
    require(len(tests) == 6, "Missing masked contrasts")
    holm(tests)
    wide = records("masked_wide.csv")
    pairs = []
    for c in (800, 1200):
        subset = [row for row in wide if int(row["C"]) == c]
        require(sorted(int(r["seed"]) for r in subset) == list(SEEDS[:5]), "Wrong wide seeds")
        data = [float(x["Flat-SC-PPO"]) - float(x["wide_IFAC"]) for x in subset]
        pairs.append(
            dict(source="pairs", C=c, left="Flat-SC-PPO", right="wide_IFAC", **paired(data))
        )
    holm(pairs)
    return tests + pairs


def flat_tables():
    runs = records("rq1_runs.csv")
    expected = {(c, a, s) for c in BUDGETS for a in ACTORS for s in SEEDS}
    require(
        len(runs) == len(expected)
        and {(int(r["C"]), r["method"], int(r["seed"])) for r in runs} == expected,
        "Missing or duplicate RQ1 runs",
    )
    obs = {}
    for r in records("rq1.csv"):
        key = (int(r["C"]), r["method"], r["seed"], r["regime"])
        require(key not in obs and int(r["episodes"]) == 200, f"Bad RQ1 observation: {key}")
        obs[key] = float(r["money"])
    require(len(obs) == 128 * 12 and all(map(math.isfinite, obs.values())), "Bad RQ1 coverage")
    means, contrasts, seed_scores = [], [], []
    for label, regimes in [("all12", FAMILIES), ("shared4", REGIMES)]:
        family = []
        for c in BUDGETS:
            scores = {}
            for method in RULES + ACTORS:
                seeds = SEEDS if method in ACTORS else ("",)
                scores[method] = np.array(
                    [fmean(obs[c, method, str(s), g] for g in regimes) for s in seeds]
                )
            means.append(dict(panel=label, C=c, **{key: x.mean() for key, x in scores.items()}))
            for i, s in enumerate(SEEDS):
                seed_scores.append(
                    dict(panel=label, C=c, seed=s, **{actor: scores[actor][i] for actor in ACTORS})
                )
            for model in ACTORS[:2]:
                diff = scores["Flat-SC-PPO"] - scores[model]
                family.append(dict(panel=label, C=c, comparator=model, **paired(diff)))
        holm(family)
        contrasts.extend(family)
    return {
        "rq1_masked": masked_controls(),
        "rq1_means": means,
        "rq1_contrasts": contrasts,
        "rq1_seeds": seed_scores,
    }


def panel_rows(panel):
    rows = [r for r in records("panels.csv") if r["panel"] == panel]
    n = PANELS[panel][2]
    require(len(rows) == n and len({x["stream_sha256"] for x in rows}) == n, "Wrong panel size")
    for i, r in enumerate(rows):
        require(
            int(r["index"]) == i
            and r["regime"] == REGIMES[i // (n // 4)]
            and int(r["incoming"]) > 0,
            "Stream order or regime mismatch",
        )
    return rows


def regenerate(panel):
    """Compare the actual request bytes against the released digests."""
    rows = panel_rows(panel)
    if panel == "w1":
        with np.load(DATA / "w1_streams.npz", allow_pickle=False) as payload:
            x = payload["requests"].astype("<i4")
    else:
        x = np.stack([generate_stream(r["regime"], 1000, int(r["seed"])) for r in rows])
    require(x.shape == (len(rows), 1000) and (x > 0).all(), "Bad request array")
    for r, seq in zip(rows, x):
        digest = hashlib.sha256(seq.astype("<i4", copy=False).tobytes()).hexdigest()
        require(
            digest == r["stream_sha256"] and int(seq.sum()) == int(r["incoming"]),
            f"Panel {panel}, sequence {r['index']} failed verification",
        )
    return x


def outcomes(panel):
    """The axes are block, arm, wallet count, shared test stream, outcome field."""

    def read(name, blocks, streams):
        with np.load(DATA / (name + ".npz"), allow_pickle=False) as a:
            x = np.stack([a["settled"], a["flushes"]], -1)
        require(
            x.shape == (blocks, 2, 4, streams, 2)
            and x.dtype.kind in "iu"
            and (x >= 0).all()
            and (x[..., 1] <= 1000).all(),
            "Bad array: " + name,
        )
        return x.astype(np.int64)

    if panel == "c":
        return np.concatenate((read("c_original", 46, 320), read("c_replay", 4, 320)))
    return read(panel, *PANELS[panel][1:])


def transfer_tables():
    trials = records("rq2_runs.csv")
    require(
        len(trials) == len({r["checkpoint_sha256"] for r in trials}) == 100
        and {(r["block"], r["arm"]) for r in trials}
        == {(f"B{b:02d}", arm) for b in range(50) for arm in ARMS},
        "Bad RQ2 inventory",
    )
    require(
        len({r["stream_sha256"] for r in records("panels.csv")}) == 720,
        "Duplicate sequence across panels",
    )
    tests, blocks, breakdown, accounts = [], [], [], []
    for name, (start, n, size) in PANELS.items():
        incoming = np.array([int(r["incoming"]) for r in panel_rows(name)])
        x = outcomes(name)
        require((x[..., 0] <= incoming).all(), "Settled value exceeds incoming value")
        # Ratios must be formed BEFORE averaging. Rejected requests stay in the denominator.
        settled, fees = x[..., 0], 10 * x[..., 1]
        net = settled - fees
        by_regime = (net / incoming).reshape(n, 2, 4, 4, size // 4).mean(-1)
        ratios = by_regime.mean(-1)
        delta = 100 * (ratios[:, 0] - ratios[:, 1])
        family = []
        for j, k in enumerate(COUNTS):
            for i in range(n):
                source = "replay" if name == "c" and i >= 46 else "original"
                blocks.append(
                    dict(
                        panel=name,
                        block=f"B{start + i:02d}",
                        k=k,
                        source=source,
                        multi=ratios[i, 0, j],
                        single=ratios[i, 1, j],
                        delta_pp=delta[i, j],
                    )
                )
            for r, regime in enumerate(REGIMES):
                diff = 100 * (by_regime[:, 0, j, r] - by_regime[:, 1, j, r])
                breakdown.append(dict(panel=name, k=k, regime=regime, mean_pp=diff.mean()))
            v = delta[:, j]
            stats = (
                paired(v)
                if name != "w1"
                else dict(
                    n=n,
                    mean=v.mean(),
                    sd=v.std(ddof=1),
                    lower=None,
                    upper=None,
                    positive=int((v > 0).sum()),
                    p=None,
                    holm=None,
                )
            )
            family.append(dict(panel=name, target=str(k), **stats))
            accounts.append(
                dict(
                    panel=name,
                    k=k,
                    **{
                        f"{arm}_{label}": a[:, m, j].mean()
                        for label, a in (
                            ("settled", settled),
                            ("fees", fees),
                            ("net", net),
                            ("ratio", net / incoming),
                        )
                        for m, arm in enumerate(ARMS)
                    },
                )
            )
        if name != "w1":
            holm(family)
        tests.extend(family)
        outer = delta[:, [0, 3]].mean(1)
        inner = delta[:, [1, 2]].mean(1)
        if name == "w1":
            tests.append(
                dict(
                    panel=name,
                    target="outer",
                    n=n,
                    mean=outer.mean(),
                    sd=outer.std(ddof=1),
                    lower=None,
                    upper=None,
                    positive=int((outer > 0).sum()),
                    p=None,
                    holm=None,
                )
            )
        else:
            tests.append(dict(panel=name, target="equal", **paired(delta.mean(1))))
        if name == "w2":
            for label, values in [
                ("outer", outer),
                ("inner", inner),
                ("outer_minus_inner", outer - inner),
            ]:
                tests.append(dict(panel=name, target=label, **paired(values)))
    return {
        "rq2_summary": tests,
        "rq2_pairs": blocks,
        "rq2_regimes": breakdown,
        "rq2_accounting": accounts,
    }


def render(rows):
    s = io.StringIO()
    out = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow(
            {
                k: format(v, ".11g") if isinstance(v, (float, np.floating)) else v
                for k, v in row.items()
            }
        )
    return s.getvalue()


def matches(reference, actual):
    """Keep labels exact, allowing rounding differences in numerical library versions."""
    a, b = list(csv.reader(io.StringIO(reference))), list(csv.reader(io.StringIO(actual)))
    if len(a) != len(b):
        return False
    for expected, observed in zip(a, b):
        if len(expected) != len(observed):
            return False
        for x, y in zip(expected, observed):
            if x != y:
                try:
                    if not math.isclose(float(x), float(y), rel_tol=2e-9, abs_tol=2e-12):
                        return False
                except ValueError:
                    return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also write fresh tables to a new directory")
    parser.add_argument("--streams", action="store_true", help="Verify all 720 test sequences")
    args = parser.parse_args()
    verify_files()
    check_selection()
    if args.streams:
        for panel in PANELS:
            regenerate(panel)
        print("Verified 720 distinct request sequences.")
    tables = {**flat_tables(), **transfer_tables()}
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        text = render(rows)
        if args.output:
            (args.output / (name + ".csv")).write_text(text, encoding="utf-8")
        else:
            ref = (ROOT / "results" / (name + ".csv")).read_text(encoding="utf-8")
            require(matches(ref, text), f"Reference mismatch: {name}. Use --output DIR to inspect.")
    print("RQ1 | Mean Raw Money per episode")
    print(render(tables["rq1_means"][:4]).rstrip())
    print("\nRQ2 | Multi minus single, percentage points")
    for r in tables["rq2_summary"]:
        ci = f"[{r['lower']:+.2f}, {r['upper']:+.2f}]" if r["lower"] is not None else "descriptive"
        adj = f"  Holm p={r['holm']:.4g}" if r["holm"] is not None else ""
        print(f"{r['panel']:>2} {r['target']:>17} n={r['n']:2}  {r['mean']:+8.4f}  {ci}{adj}")
    print(
        f"\n{len(tables)} tables " + ("written." if args.output else "match the reference files.")
    )


if __name__ == "__main__":
    main()
