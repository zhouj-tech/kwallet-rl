# Evidence and provenance

[Overview](../README.md) · [Reproduction guide](../docs/reproduce.md) · [Analysis implementation](../kwallet/report.py)

The release contains numerical observations from synthetic transactions, validation scores and SHA-256 identifiers. It omits private machine paths, model binaries, manuscript files and machine-specific job logs. [SHA256SUMS](SHA256SUMS) covers the numerical inputs. A file digest can identify a local checkpoint but cannot reconstruct its weights.

## Fixed count

- [rq1.csv](rq1.csv) gives 1,440 learned regime means from 120 trained policies and 96 rule means. The three learned actors share ten seeds within each budget. Each row covers 200 episodes. Learned episode-level Money and incoming-value pairs were unavailable, so these data support raw Money comparisons only.
- [rq1_runs.csv](rq1_runs.csv) records model, budget, seed, selected episode, parameter count and digests. All 120 archived evaluation JSON files matched their recorded digests. The extracted means also matched the separately retained regime table. Rule means were checked against all 19,200 underlying episodes.
- [rq1_validation.csv](rq1_validation.csv) gives all 20 candidate scores per run. The earliest maximum settled-value fraction selects the checkpoint. The [pool files](../experiments/rq1/transaction_pool_fingerprints.csv) use historical MD5 fingerprints of the array bytes for compatibility.
- [masked_summary.csv](masked_summary.csv) contains only the moments and sign counts of six masked contrasts. The analysis recomputes intervals, two-sided tests and Holm adjustments from the sample sizes, means and sample SDs. Individual seed scores for these six contrasts are unavailable. [masked_wide.csv](masked_wide.csv) contains the ten pairs for the separate width control. These appendix results use distinct test data.

## Cross-count panels

Each NPZ contains two ordinary integer arrays, `settled` and `flushes`. Their axes are **training block × arm × target count × stream**. Arm order is multi then single. Target order is 8, 18, 30, 48. Each file starts at the first block shown below. Streams follow [panels.csv](panels.csv), in US, UB, LNS and LNB order. Indices restart within each panel.

| Panel | Observations | Blocks | Streams per target | Policy–target–stream records |
| --- | --- | --- | ---: | ---: |
| w1 · original w = 50 | [w1.npz](w1.npz) | B00–B09 | 80 | 6,400 |
| w2 · expanded w = 50 | [w2.npz](w2.npz) | B10–B49 | 320 | 102,400 |
| c · archived C = 1,200 | [c_original.npz](c_original.npz) | B00–B45 | 320 | 117,760 |
| c · replay C = 1,200 | [c_replay.npz](c_replay.npz) | B46–B49 | 320 | 10,240 |

US and UB are smooth and bursty uniform requests. LNS and LNB are smooth and bursty lognormal requests. Each panel is balanced across regimes. The same sequence is used across arms, blocks and counts within a panel. All 720 sequence digests across panels are distinct. For w1 the archived request bytes are retained in [w1_streams.npz](w1_streams.npz) because its manifest lacks seeds. For w2 and c the [generator](../kwallet/streams.py) regenerates the arrays from integer seeds. The SHA-256 digest is over 1,000 little-endian signed 32-bit requests. Read seeds as integers, never as floating-point values.

For example, reconstruct the first multi-count outcome at eight wallets in B10 from the repository root.

```python
from kwallet.report import outcomes, panel_rows

settled, flushes = outcomes("w2")[0, 0, 0, 0]
incoming = int(panel_rows("w2")[0]["incoming"])
print(settled, flushes, (settled - 10 * flushes) / incoming)
# 11134 279 0.16420348322345765
```

[The run inventory](rq2_runs.csv) identifies all 100 selected models. For the 80 expanded-study models, the original checkpoint bytes matched the recorded hashes and loaded with 43,525 parameters each. [Validation curves](rq2_validation.csv) support independent selection from eight candidates for each of these 80 runs. The first 20 exploratory runs have selection receipts only in the release. Their original checkpoint binaries and full validation curves were unavailable for this audit.

## Recovery of the fixed-total panel

The earlier fixed-total archive ends at B45. Its 46-pair average is +9.6734 pp. The final study includes B46–B49 as well. Their original fixed-total score files were unavailable, so the last four pairs were evaluated again using the eight previously selected models. No policy was retrained, fine-tuned or reselected.

1. Regenerate all 320 original fixed-total streams. Compare request bytes by SHA-256 and check incoming totals.
2. Evaluate a control from the original cohort, B45 multi, at all four counts. Settled value, executed flushes and accepted-request count matched on all 1,280 streams across counts.
3. Evaluate B46–B49, both arms and all counts, with batch size 64, CPU deterministic argmax, one model per job, event order E0 and w = 1200/k. Save the 10,240 new observations separately.
4. Combine the two disjoint block ranges only within this common test panel. The 50-pair average is +10.7318 pp with 39 positive pairs. The per-count estimates, intervals and net proceeds agree with the final reported tables at their displayed precision. Agreement at displayed precision cannot establish byte identity with the missing files.

The main fixed-capacity estimate uses w2 alone. The original w1 panel remains exploratory. Neither is pooled with c. The fixed-total analysis reuses training pairs and is a supplementary resource comparison.

## Source records

| Public inputs | Origin of the numeric records |
| --- | --- |
| RQ1 means, validation and identifiers | Fixed-count historical evaluation and validation JSON records, checked against the run audit and regime tables in the thesis evidence archive |
| RQ1 rules and masked controls | Archived one-flush evaluation records and masked-control evidence tables |
| w1 and w2 | Four-count final evaluation archive, original exploratory records at the four unseen counts and the B10–B49 integrated per-stream table |
| c, B00–B45 | Fixed-total 320-stream archive from the earlier thesis evidence package |
| c, B46–B49 | Separate deterministic replay described above, using the selected models in the four-count archive |

The public tables support recomputation from observations. Full policy replay requires the matching private checkpoints. Short training runs test the implementation and do not reproduce the original training history.
