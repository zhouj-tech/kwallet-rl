# Reproducing K-Wallet

[Overview](../README.md) · [Methods](methods.md) · [Array formats and provenance](../evidence/README.md)

Use the repository root as the working directory. A CPU is sufficient. Commands below assume a POSIX shell. The verification environment used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.5.1 CPU and Matplotlib 3.10.8. Different numerical libraries can change floating-point ties during inference.

## 1. Inspect a decision and reproduce the tables

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m kwallet.demo
python -m pip install -r requirements.txt
python -m kwallet.report --streams
```

The example finishes with Money of 60 and 90. The difference comes entirely from the first wallet choice. The numerical check finishes with `8 tables match the reference files.` No downloaded weights, GPU, private paths or training jobs are needed.

To write a separate set of tables to a **new** directory and regenerate the overview figure, run

```bash
python -m kwallet.report --output runs/recomputed
python -m kwallet.figure
```

The first command refuses an existing directory. The second rebuilds [the SVG](transfer.svg) in place from the released observations.

## 2. Install the training dependencies and run tests

```bash
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
```

Tests check the timing of wallet returns, action coding, conservation of funds, small exact dynamic programs, action masks, probability normalization, mixed-size learning, the released data and the generated figure.

## 3. Run both training schedules on a small example

```bash
python -m experiments.rq2.train --block 10 --smoke --out runs/demo-b10
python -m experiments.rq2.evaluate --trained runs/demo-b10/multi --panel w2 --k 8 --first 2
```

The smoke test uses 12 episodes of 16 steps per arm and one training epoch per update. Its scores have no research interpretation. The evaluation command above uses just two request streams from the first regime. Omit `--first` for a balanced panel.

For a new paired training run using the full schedule, choose a new destination and run

```bash
python -m experiments.rq2.train --block 10 --full --out runs/full-b10
python -m experiments.rq2.evaluate --trained runs/full-b10/multi --panel w2
python -m experiments.rq2.evaluate --trained runs/full-b10/single --panel w2
```

This is a long CPU job. Each arm gets 960,000 training transitions and eight validation checks. The runner writes tensor-only checkpoints, a protocol, a validation table and the selected candidate to each arm directory. It reuses the original E0, observation, model, GAE and grouped PPO logic. It replaces the earlier machine-specific scheduler with a portable loop. A fresh run can diverge from an archived model. It does not overwrite or feed into the reference tables.

Use blocks 0–9 with `w1`, blocks 10–49 with `w2` and blocks 0–49 with `c`. These labels refer to test panels. The training schedules use fixed per-wallet capacity for both arms.

### Replay with a locally held original checkpoint

Weights are excluded from this release. If you have an original selected checkpoint, the evaluator compares its file hash with [the selection inventory](../evidence/rq2_runs.csv) before loading its tensors. It then checks settlement totals and executed flushes against the corresponding observations for each stream. For example, with locally held files in the ignored `checkpoints/` directory, run

```bash
python -m experiments.rq2.evaluate --original checkpoints/B46_multi.pt --panel c
python -m experiments.rq2.evaluate --original checkpoints/B10_single.pt --panel w2 --k 18 --first 2 --scalar
```

The default replay processes up to 64 streams in parallel. `--scalar` uses the original per-request policy and environment. It is slower. If results differ, retain the runtime details and the mismatches. A new evaluation must not silently replace released observations.

## 4. Regenerate the fixed-count study

```bash
python -m experiments.rq1.pools
python -m experiments.rq1.rules --policy FlushAll --interface_mode one_flush --C 800
python -m experiments.rq1.rules --policy FlushWhenFull --interface_mode one_flush --C 800
```

Pool generation can take several minutes. It reproduces 5,000 training, 300 validation and 12 × 200 test streams, then checks the historical array fingerprints. Training uses the first 1,000 shuffled rows and validation uses the first 200. Both rule commands use the one-flush interface of the main table.

Run one short training check per architecture after creating the pools.

```bash
for model in joint independent conditional
do
  python -m experiments.rq1.$model --C 800 --seed 123 --episodes 1 --eval_episodes 1 --save_mode none
done
```

For a full Flat-SC-PPO run, use

```bash
python -m experiments.rq1.conditional --k 24 --C 800 --seed 123 --episodes 1000 --eval_episodes 200 --conditional_embed_dim 32 --conditional_hidden_size 256 --reward_mode original --save_mode full
```

The other modules use the same shared flags without the two conditional dimensions. The complete design crosses all three models with C in {800, 900, 1000, 1200} and the ten seeds in [the run inventory](../evidence/rq1_runs.csv). The fixed-count actors here use the original unmasked interface. The generic masked models in [kwallet/models.py](../kwallet/models.py) are unsuitable substitutes for this comparison.

## Maintaining a new experiment

Keep generated files under `runs/`. Record the source revision, environment, seed block, selected episode, model digest and request fingerprints before comparing methods. Keep a new cohort or test panel under a distinct identifier. Check per-stream accounting and the paired design before updating any summary. Use the numeric checks and tests above to detect accidental changes to the historical tables.
