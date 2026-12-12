# Methods and interpretation

[Project overview](../README.md) · [Run commands](reproduce.md) · [Evidence guide](../evidence/README.md)

## One decision in E0

A wallet has capacity $w=C/k$. A stream contains 1,000 positive requests. Each payment must fit in one available wallet. A failed payment is dropped immediately. A policy can skip either operation.

1. The policy observes the request and the pre-decision state. Conditional policies choose a settlement index first and use that choice to score a flush.
2. The simulator executes the flush first. It charges 10 for an executed flush, removes the wallet's remaining balance and takes it offline for decisions $t,t+1,t+2$. An attempted flush of an offline wallet has no effect.
3. The simulator attempts settlement. Choosing the just-flushed wallet loses the payment. No retry or split is available.
4. A flushed wallet returns full before decision $t+3$. Collateral that returns after the last request earns no terminal bonus.

The order in which the policy samples the actions differs from the order in which E0 executes them. See the [transition implementation](../kwallet/env.py) and [four-step example](../kwallet/demo.py).

For settled value $s_t$, drop indicator $d_t$ and number of executed flushes $f_t$, the training reward and economic outcome are

$$
r_t = s_t/1000 - 0.02 d_t - 0.01 f_t,
\qquad M = \sum_t s_t - 10\sum_t f_t.
$$

Thus $\sum_t r_t=M/1000-0.02\sum_t d_t$. The extra training penalty discourages dropped payments. Economic evaluation charges only the flush fees.

## RQ1 · Coupled actions at 24 wallets

The [flat environment](../experiments/rq1/environment.py) emits 74 inputs. Three ordered groups encode balances, unavailable flags and timers for 24 wallets. The last two inputs encode the request and time. Actions are unmasked. Each head includes NOOP.

| Actor | Factorization | Scores per decision | Trainable parameters |
| --- | --- | ---: | ---: |
| JA-PPO | One distribution over settlement and flush pairs | 625 | 106,866 |
| IFAC-PPO | Two independent distributions given the observation | 50 | 32,691 |
| Flat-SC-PPO | Settlement followed by flush conditioned on that sample | 50 | 77,907 |

Flat-SC-PPO concatenates a 32-dimensional settlement embedding with the shared representation and uses a 256-unit conditional hidden layer. Each learned policy trains for 1,000 episodes. Every 50 episodes it is evaluated on 200 validation streams. The earliest maximum mean settled-value fraction wins. All actors and both [adapted rules](../experiments/rq1/rules.py) use the same twelve test pools of 200 streams apiece. The one-flush restriction applies to both rules here.

Net proceeds are averaged by regime, then equally across regimes per seed. For each budget the conditional actor is compared with each learned alternative on ten matched seeds. Two-sided paired t tests use a post hoc Holm family of eight. The four-regime sensitivity analysis has its own family. The deterministic rule means have no training-seed uncertainty estimate.

The masked controls use a different panel and five seeds at two budgets. Equalizing the width more closely reduces the evidence for a conditioning advantage. Neither comparison against the widened independent head clears its two-budget Holm threshold. The published main comparison cannot isolate conditioning from the extra parameters.

## RQ2 · Transfer to unseen counts

A shared two-layer network maps each wallet to 64 features. Each row contains relative balance, availability, remaining recovery time divided by three, and settlement eligibility. Four global inputs encode request size and fee relative to wallet capacity, reciprocal count and elapsed time. Mean pooling summarizes the set. The flush scorer also sees the selected settlement representation, a same-wallet flag and a settlement-NOOP flag. The model has 43,525 parameters at every count.

The settlement mask excludes offline or underfunded wallets. The flush mask excludes offline wallets. Both masks keep NOOP and permit a same-wallet conflict. Deterministic evaluation takes the settlement argmax, then the conditional flush argmax. Ties use the first index.

Each pair shares random-number seeds, streams and validation conditions. The multi-count schedule cycles through 12, 24 and 36 wallets for 320 episodes each. The single-count arm uses 24 for all 960 episodes. Training uses $w=50$. Both arms check mean Money on 16 validation streams at $k=24,C=1200$ every 120 episodes, retaining the earliest maximum. The CPU training entry point keeps separate random-number streams for rollout, shuffling and entropy estimation.

Both PPO studies use Adam with learning rate 0.0003, discount 0.98, GAE parameter 0.95, clip 0.2, four optimization epochs, minibatches of 256, value weight 0.5 and gradient norm limit 1. The entropy coefficient declines from 0.03 to 0.003. RQ2 groups four episodes per update and weights same-count groups by their share of the minibatch.

## Statistical unit and limits

For each episode, divide Money by **all** incoming value, including rejected requests. Average ratios within each regime, then average the four regimes equally. Pooling the numerators and denominators would weight larger streams more heavily. For each target count the observation is the paired difference

$$
D_b(k)=100\left(\bar\rho_{b,\mathrm{multi}}(k)-\bar\rho_{b,\mathrm{single}}(k)\right).
$$

The unit is a training pair. For the equal-count result, average its four differences *within the pair* before computing the mean and interval across pairs. Each four-count panel uses its own Holm correction on two-sided target tests. Intervals are pointwise paired t intervals. The equal-count, inner, outer and outer-minus-inner contrasts are exploratory and outside the four-target family.

At fixed $w=50$, the total budget grows from 400 to 2,400. At fixed $C=1200$, capacity per wallet falls from 150 to 25. Changing the count also changes the resources available to a payment. The two panels cannot isolate a causal effect of wallet count. The fixed-capacity outer-minus-inner difference is +0.98 pp with a 95% interval of [−0.20, 2.15]. This leaves the relative advantage of extrapolation uncertain.

## Background

The online collateral maintenance problem and rule baselines draw on [Almashaqbeh, Chen and Russell, Competitive Policies for Online Collateral Maintenance, AFT 2024](https://doi.org/10.4230/LIPIcs.AFT.2024.26). E0 specifies its own timing and one-flush constraint. Theoretical guarantees for other event orders are outside the scope of these experiments.
