# K-Wallet

**Learning when to settle a payment and when to replenish a wallet.**

A payment of 30 arrives. Wallets A and B each hold 50. If the policy picks A for both settlement and replenishment, the simulator takes A offline first. The payment fails and the flush still costs 10. Settling from B while flushing A earns 20 on the same step.

This project studies how to represent those two choices in a PPO policy and how well one policy transfers to a different number of wallets. All transactions are synthetic.

[Reproduce the experiments](docs/reproduce.md) · [Methods and limitations](docs/methods.md) · [Data and provenance](evidence/README.md) · [Results](results/)

## Start here

Run the four-request example with Python alone, then recompute the results with NumPy and SciPy. Run commands from the repository root in a fresh Python 3.11 or 3.12 environment.

```bash
python -m kwallet.demo
python -m pip install -r requirements.txt
python -m kwallet.report --streams
```

The last command checks the input hashes, verifies checkpoint choices where validation histories are available, checks 720 request sequences and compares eight regenerated tables with the reference CSV files. It runs on CPU without pretrained weights. [Training and replay](docs/reproduce.md) use PyTorch.

## Does a policy trained at several wallet counts transfer better?

Both policies use the same Set-SC-PPO architecture and 960,000 training steps per run. One trains at 12, 24 and 36 wallets. The other trains only at 24. Both encounter the same requests within each training pair. The four counts below are unseen by both policies.

![Mean gains at 8, 18, 30 and 48 wallets. The gains at 8 and 18 pass Holm correction in both panels.](docs/transfer.svg)

| Evaluation | Training pairs | Mean gain across counts | Pointwise 95% CI |
| --- | ---: | ---: | ---: |
| Fixed capacity per wallet, w = 50 | 40 | +5.16 pp | [2.22, 8.09] |
| Fixed total collateral, C = 1,200 | 50 | +10.73 pp | [7.07, 14.40] |

Gains are percentage-point changes in net proceeds divided by all incoming value. Each count receives equal weight. At 30 wallets in the first panel, the point estimate is +3.49 pp, but the four-target Holm-adjusted p-value is 0.0672. The strongest evidence for a gain is at **8 and 18 wallets**.

The panels use different resource constraints, training cohorts and test streams. They share training pairs. The second panel includes a [documented replay of the last four pairs](evidence/README.md#recovery-of-the-fixed-total-panel).

[Per-pair observations](results/rq2_pairs.csv) · [Tests and intervals](results/rq2_summary.csv) · [Revenue and fees](results/rq2_accounting.csv) · [Demand regimes](results/rq2_regimes.csv)

## How should the two actions be represented?

At 24 wallets, either choice can also be NOOP. A joint actor computes **625 scores**. Independent heads and a conditional actor each compute **50 scores** per sampled decision. The conditional actor passes the selected settlement index to its flush head. All 625 pairs remain representable. The score count alone does not measure runtime.

| Total collateral | FlushAll | FlushWhenFull | Joint PPO | Independent PPO | Flat-SC-PPO |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 800 | 2,772.78 | 2,288.24 | 3,368.57 | 3,607.05 | **3,999.25** |
| 900 | 4,047.32 | 3,512.46 | 5,636.16 | 6,347.35 | **6,627.98** |
| 1,000 | 5,402.43 | 4,802.56 | 8,332.27 | 8,786.44 | **9,064.80** |
| 1,200 | 8,591.65 | 7,810.86 | 14,443.01 | 14,472.93 | **14,687.65** |

Entries give mean net proceeds per 1,000 requests over 12 equally weighted regimes. Each learned entry averages ten matched seeds. Each rule uses one deterministic evaluation with at most one flush per step. Flat-SC-PPO has the largest mean in all four rows. After adjustment across eight comparisons, the difference from independent PPO clears the 0.05 threshold only at C = 900. Model widths also differ.

[Seed-level means](results/rq1_seeds.csv) · [Paired comparisons](results/rq1_contrasts.csv) · [Masked controls](results/rq1_masked.csv)

## Code map

| Question | Where to look |
| --- | --- |
| What happens when actions conflict? | [E0 transitions](kwallet/env.py) and [hand-checked traces](kwallet/m0.py) |
| How do the three flat policies differ? | [Joint](experiments/rq1/joint.py), [independent](experiments/rq1/independent.py) and [conditional](experiments/rq1/conditional.py) |
| What lets one model handle different counts? | [Observations](kwallet/features.py), [shared encoder and heads](kwallet/models.py), [mixed-count training](experiments/rq2/train.py) |
| How are test results checked? | [Policy replay](experiments/rq2/evaluate.py), [statistics](kwallet/report.py) and [tests](tests/) |

The two studies use different observations, training budgets, action masks and metrics. Their numbers answer different questions. The [reproduction guide](docs/reproduce.md) describes how to run each study and keep new results separate from the released evidence.
