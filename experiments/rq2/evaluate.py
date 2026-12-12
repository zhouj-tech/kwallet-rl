"""Evaluate one selected policy or check an archived run against released observations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from kwallet.env import Config
from kwallet.replay import batched, load_policy, scalar
from kwallet.report import ARMS, COUNTS, PANELS, outcomes, records, regenerate, verify_files


def evaluate(model, requests, panel, counts, reference=None, use_scalar=False):
    for k in counts:
        cfg = Config(k=k, C=1200 if panel == "c" else k * 50)
        if use_scalar:
            info = [scalar(model, cfg, x)[0] for x in requests]
            observed = np.array([(i["settled"], i["executed_flushes"]) for i in info])
        else:
            observed = np.concatenate(
                [
                    batched(model, cfg, requests[j : j + 64])[:, :2]
                    for j in range(0, len(requests), 64)
                ]
            )
        net = observed[:, 0] - 10 * observed[:, 1]
        ratio = net / requests.sum(axis=1)
        print(f"k={k}  streams={len(net)}  Money={net.mean():.5f}  mean ratio={ratio.mean():.7f}")
        if reference is not None:
            wanted = reference[COUNTS.index(k), : len(net)]
            different = np.any(wanted != observed, axis=1)
            if different.any():
                raise ValueError(
                    f"{different.sum()} stream(s) differ at k={k}. "
                    "Check runtime and decoding precision. Published values are unchanged."
                )
            print("All settled values and executed flush counts match.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--trained", type=Path, help="Arm directory written by experiments.rq2.train"
    )
    source.add_argument("--original", type=Path, help="Trusted local Bxx_arm.pt checkpoint")
    p.add_argument("--panel", choices=list(PANELS), required=True)
    p.add_argument("--k", type=int, choices=COUNTS, help="Default evaluates all four counts")
    p.add_argument("--scalar", action="store_true", help="Use the original, slower scalar E0")
    p.add_argument(
        "--first", type=int, metavar="N", help="Diagnostic only. First N streams in panel order."
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    verify_files()
    first, n, size = PANELS[args.panel]
    if args.first is not None and not 1 <= args.first <= size:
        p.error("Invalid stream limit")
    reference = None
    if args.trained:
        info = json.loads((args.trained / "selected.json").read_text(encoding="utf-8"))
        checkpoint = args.trained / Path(info["file"]).name
        if checkpoint.suffix != ".npz":
            p.error("Expected tensor-only NPZ from the training command")
        digest = info["sha256"]
        print("Fresh policy evaluation. These results are separate from the released tables.")
    else:
        checkpoint = args.original
        runs = {f"{r['block']}_{r['arm']}": r for r in records("rq2_runs.csv")}
        if checkpoint.stem not in runs:
            p.error("Use the original checkpoint name, e.g. B46_multi.pt")
        row = runs[checkpoint.stem]
        block = int(row["block"][1:]) - first
        if not 0 <= block < n:
            p.error("This block does not belong to the requested panel")
        digest = row["checkpoint_sha256"]
        reference = outcomes(args.panel)[block, ARMS.index(row["arm"])]
    requests = regenerate(args.panel)
    if args.first:
        requests = requests[: args.first]
        print("Diagnostic prefix only. Regimes may be unbalanced.")
    evaluate(
        load_policy(checkpoint, digest),
        requests,
        args.panel,
        [args.k] if args.k else COUNTS,
        reference,
        args.scalar,
    )


if __name__ == "__main__":
    main()
