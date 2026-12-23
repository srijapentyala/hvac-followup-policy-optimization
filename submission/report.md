# HVAC Follow-up Next-Action Policy — Report

## TL;DR

**A learned long-term value model, wrapped in tested guardrails, turns the old
policy's −13.6 points per conversation into +23.2: a gain of +36.8
[95% CI +33.5, +40.0]**, with opt-outs falling from 25% to 3% and sales doubling.

![Expected return per conversation for every policy](results/figures/policy_value.png)

![Customer outcomes, old vs submitted policy](results/figures/customer_outcomes.png)

* **How:** Fitted Q-Iteration with small, heavily regularized gradient-boosted
  trees values each action by the *whole remaining conversation*, so it learns to
  ask what the objection is before offering. Served as stdlib-only Python
  (~0.9 ms per decision), with input normalization, escalation guardrails, two
  product rules and a rule-based fallback. `act()` never raises.
* **Evidence:** three off-policy estimators (importance sampling, doubly robust,
  fitted value model), 4-fold cross-fitted, paired confidence intervals. It beats
  every baseline on all three, and beats the old policy on every slice examined
  and on the provided train → valid split (+26.2 vs −13.5). Against my own
  hand-written rule policy the margin is smaller and less certain: 4–7 points
  overall, tied on three slices, and about level on one estimator in the
  train → valid split (Sections 3.2, 3.3). The evaluator itself was checked
  against a value we know:
  it predicts the old policy's return within 1.3 points (Section 3.1).
* **Robustness:** still first with 30% of `track_hint` values scrambled, with
  noisy scores, and under four alternative reward weightings (Section 3.5).
  Every product rule was tested on its own: the kept ones are value-neutral
  (+0.4 [−0.2, +1.0]) and are there for trust; two that cost value were rejected.
* **The trade-off:** positive reviews fall from 4.5% to 1.2%, because the reward
  prices a review at +11 and an opt-out at −61. Section 3.6 gives the business a
  menu: what each extra review would cost in return.
* **Caveat:** these are offline estimates from old logs. They show the policy is
  better in the environment that produced the logs, not that the same gain will
  hold on a different simulator or on real customers (Q4).

| Question | Where |
|---|---|
| Q1. What does the policy do, in product language? | [Q1](#q1-when-does-the-policy-do-what-product-language) |
| Q2. Baselines | [Q2](#q2-baselines) |
| Q3. Performance, slices, robustness, trade-offs | [Q3](#q3-performance) (3.1–3.6) |
| Q4. Limits of learning from old logs | [Q4](#q4-limits-of-learning-from-old-logs) |
| Q5. Visible fields vs leakage | [Q5](#q5-visible-fields-vs-leakage) |
| Q6. Three most likely failure modes | [Q6](#q6-three-most-likely-failure-modes) |
| Q7. Rolling out to 5% of traffic | [Q7](#q7-rolling-out-to-5-of-production-traffic) |

---

## 1. What the logs taught us

The old policy is stochastic, and every action has non-zero probability in every
logged state (min `action_prob` ≈ 0.006). That makes importance-weighted
off-policy learning and evaluation possible. Episodes run at most 4 decisions.

| Finding (train logs) | Consequence for the policy |
|---|---|
| Opt-out costs −61 and is the largest loss. Its rate rises with turn (5% → 15%), `ignored_count`, `user_patience == 0`, and on relationship threads (13% vs 7–8%) | Sales pressure on cold or relationship threads destroys value |
| `OFFER_SCHEDULING` closes ~50% when the customer has voiced an objection (price, competitor, spouse) but ~11% with no signal. It returns −24 for `unhappy` customers | Offer scheduling when there is something to act on |
| `ASK_OBJECTION` surfaces an objection ~50% of the time on deal/nurture threads, but only ~18% on relationship threads | Its value is in *revealing the blocker*, so it pays off one or two steps later, never immediately |
| Given the signal, a prior `ASK_OBJECTION` does not change close rates | The multi-step value runs entirely through the revealed signal |
| `WAIT` never creates a new signal (none → none 100%) and costs ≈ 0 | Waiting is a cheap way to avoid negative-value touches |
| The hidden true track matters most: with an objection on the table, an offer sells ~47% of the time on `deal` vs ~5% on `nurture` | `track_hint`, scores and topic are the policy's main inputs |
| `ESCALATE` returns +21 for `unhappy` and ≈ −19 otherwise | Escalate narrowly, never as a fallback |
| `PARK` returns −1 when `ignored ≥ 2` or `patience == 0`, otherwise −10 | Park only cold threads |
| Averaging the noisy scores across an episode's past turns does not improve prediction (AUC 0.778 → 0.775) | Only the current observation is used. This also avoids depending on the evaluator's `history` format |

## 2. Approach

**Why not imitate or optimize one step at a time?** Behavior cloning copies the
old policy's mistakes; it scores −31.8 offline, worse than the old policy itself
because it keeps the most common actions (mostly nudges). Optimizing only
immediate reward never asks the objection question, because that pays off later.
So we optimize the *full remaining return*.

**Fitted Q-Iteration (`train.py`).** For each action we fit a gradient-boosted
regressor Q(s, a) = r + max over a' of Q(s', a'), bootstrapping from the previous
iteration. Because episodes have at most 4 steps, 4 iterations give the exact
finite-horizon backup. Features are only visible observation fields: categoricals
one-hot, numerics, and counts of `previous_actions` (`policy.featurize`, shared
by training and inference).

**Regularization is the key design choice.** Taking the max over noisy Q
estimates rewards whichever action's error happens to be positive
(maximization bias). Small trees (8 leaves), at least 100 samples per leaf and
strong L2 regularization were chosen by cross-fitted OPE (Section 3.4).

**Serving (`policy.py`).** The trees are exported to JSON and evaluated by a
40-line tree walker. It uses no numpy or sklearn, takes ~0.9 ms per call, and its
output matches sklearn to 1e-5. Layers:
0. **Input normalization.** The evaluator's observations may not be formatted
   exactly like the logs. Casing and whitespace, NaN/inf, numbers or booleans sent
   as strings, and a missing `previous_actions` (rebuilt from `history`) are
   handled; a missing number becomes its training median, never an extreme.
   This is an exact identity on all 90,298 logged observations (tested).
1. **Guardrails:** `customer_signal == "unhappy"` or `service_risk_score >= 0.8`
   → `ESCALATE_TO_HUMAN`.
2. **argmax of Q(s, a) over the actions the product rules allow:** no proactive
   touch when patience is exhausted and the homeowner has said nothing; no
   membership touch to a non-member. Rules were adopted only after the same
   cross-fitted evaluation as the model (Section 3.5).
3. If the model is unavailable or anything throws, `rule_policy()`; if that also fails, `WAIT`.

The offline evaluator calls the same `choose()` function as `act()`, so the
numbers in Q3 are for exactly the code that ships.

## Q1. When does the policy do what? (product language)

Profiled by running the shipped `act()` on all 90,298 logged states:

![Action mix by situation](results/figures/action_mix.png)


| Action | When the policy uses it |
|---|---|
| **ESCALATE_TO_HUMAN** (≈5%) | Always when the customer is unhappy or the service-risk score is ≥ 0.8 (hard rules). Below that line the model escalates by itself as risk rises (37% at 0.6–0.7, 66% at 0.7–0.8), and on 31% of `service_issue` threads. Almost never on sales threads |
| **OFFER_SCHEDULING** (≈23%) | When a homeowner with an open estimate has voiced something concrete (price, competitor, spouse, or positive interest): ~75% of such deal-track states and ~50% on nurture. Also as a last-turn move on warm sales threads, since at the final step only a close has positive value |
| **ASK_OBJECTION** (≈8%) | On sales threads (open estimate, aging equipment, repair-vs-replace) with **no signal yet**, about a third of the time, to find out what is blocking the decision. Almost never on relationship threads, where it rarely surfaces anything and raises opt-outs |
| **ESTIMATE_NUDGE** (≈2%) | Rarely: a blind nudge is the weakest way to get a signal, with the highest opt-out cost. Kept for some high-value deal threads early in the episode |
| **MEMBERSHIP_TOUCH** (≈20%) | For members (active, expiring, lapsed) on maintenance, plan-visit, renewal and weather-tip threads: 36% of member states. Never for non-members (product rule) |
| **CHECK_IN** (≈7%) | Early in service threads with no estimate and no membership angle (maintenance check-ins, install warranty, weather tips): "is the system running OK?" |
| **WAIT** (≈32%) | Whenever another touch is expected to cost more than it earns: cold threads with no signal, low patience, or after the useful touch has already happened. Peaks at turn 2 (45%) |
| **PARK_THREAD** (≈4%) | Only from turn 2 on, mostly the last turn (19% of final decisions), for threads that have gone cold. A homeowner who is out of patience and silent never gets another touch: WAIT 48%, PARK 45%, escalate 7% |

A depth-4 decision tree reproduces 65% of the policy's decisions
(`results/policy_explained_tree_depth4.txt`) and reads as: on sales-type threads,
offer when a signal is on the table, ask the objection when there is none and
patience remains, wait when patience is low, and make a closing offer on the final
turn. On relationship threads: membership touch for members (1–2 touches, then
wait), check-in on cold low-value threads, otherwise wait. Unhappy → human everywhere.

In short: **care for relationship customers, find the blocker for sales
customers, close when there is something to close, escalate unhappy customers,
and otherwise stay quiet.**

## Q2. Baselines

All are evaluated with the same protocol:

* `always_check_in`, `always_estimate_nudge`, `always_escalate`: trivial floors.
* `simple_rule`: the provided hand-coded policy.
* `behavior_cloning`: a gradient-boosted classifier imitating the old policy (argmax).
* **Old (logged) policy**: its actual average return in the logs (on-policy, exact).
* `rule_policy`: my own interpretable rule policy (also the production fallback).
* `fqi_policy (model only)`: the learned model with no guardrails or product
  rules, the reference for measuring what each rule adds (Section 3.5).

## Q3. Performance

### 3.1 Evaluation protocol

4-fold **cross-fitting** over all 29,000 train+valid episodes. For each fold:
(1) the learned policies are trained on the other 3 folds; (2) **Fitted
Q-Evaluation (FQE)** of each policy is trained on the held-out fold only, so the
value model is independent of the data the policy was optimized on; (3) three
estimators are computed on the held-out fold:

* **PDWIS**: per-decision weighted importance sampling with the logged
  `action_prob`. Model-free, but uses only episodes whose actions agree with the
  target policy, so its effective sample size (ESS) is small.
* **DM**: average FQE value of the start states. Low variance, but biased if the value model is wrong.
* **WDR**: weighted doubly robust. It combines both and is accurate if either the weights or the model are right. This is the headline metric.

**Why no learned simulator?** The task allows one, but a simulator learned from
these same logs inherits the same model bias as FQE (it *is* a value model,
unrolled), so agreeing with DM would not be independent evidence. The
model-free PDWIS and the doubly-robust WDR are the independent checks.
As a second protocol, every policy is also trained on `train_logs` only and
scored on `valid_logs` only, the split the task provides (Section 3.2).

CIs come from bootstrapping episodes within folds. Differences between policies
are **paired** (same folds, same resamples). Full tables: `results/ope_results.md`.

**Does the evaluator work on this data?** The synthetic tests (Reproducibility)
show the estimators are *implemented* correctly. A separate question is whether
the value model behind DM and WDR is *accurate* on these logs. One policy's true
value is known exactly: the old policy's, from its logged returns. So I fitted the
same value model on 3 folds to evaluate the old policy, and asked it to predict
returns on the 4th fold it had never seen (stricter than in the main protocol,
where FQE is fitted on the scored fold). `results/evaluator_check.md`:

| Check | Predicted | Actual | Bias [95% CI] |
|---|---:|---:|---|
| Old policy, overall | −12.3 | −13.6 | +1.3 [+0.8, +1.7] |
| Worst-predicted slice (topic, estimate value, track, first signal) | | | within ±3.9 |
| Lowest 10% of predicted values | −34.9 | −38.7 | +3.9 |
| Highest 10% of predicted values | 25.5 | 28.1 | −2.6 |
| Rare actions (ESCALATE, PARK) | −15.6 / −5.5 | −15.6 / −5.5 | ≈ 0 |

Three conclusions. (1) The error is about 1 point, against a 37-point policy
gain; even the worst slice error (≈ 4) would not change any ranking in this
report. (2) The model **shrinks toward the middle**: it under-predicts the
best states by ~3 points. That is the cost of strong regularization, and it
explains why DM (21.4) sits slightly *below* WDR (23.2) for our policy, whose
value comes from high-value states: the importance-weighted correction in WDR
moves the estimate in the direction this check predicts. DM is therefore, if
anything, conservative for us. (3) What this cannot check: accuracy for
action sequences the old policy rarely chose. That is why the adoption rule also
requires agreement from PDWIS, which uses no model at all.

### 3.2 Overall (expected episode return; higher is better)

| Policy | WDR [95% CI] | PDWIS [95% CI] | DM | WDR gain vs old |
|---|---|---|---:|---|
| always_estimate_nudge | −49.6 [−52.3, −46.9] | −45.5 | −45.6 | −36.0 |
| behavior_cloning | −31.8 [−33.4, −30.1] | −32.0 | −29.6 | −18.1 |
| always_check_in | −30.9 [−34.9, −26.9] | −26.6 | −27.0 | −17.3 |
| always_escalate | −19.9 [−20.3, −19.5] | −20.0 | −19.3 | −6.3 |
| **old policy (logged)** | **−13.6** [−14.1, −13.1] | | | 0 |
| simple_rule | −5.9 [−10.7, −1.2] | −6.0 | −1.7 | +7.7 [+3.0, +12.4] |
| rule_policy (ours) | 15.8 [13.7, 17.9] | 14.8 | 14.5 | +29.4 [+27.4, +31.5] |
| FQI, model only | 22.7 [19.5, 25.9] | 19.2 [15.1, 23.2] | 21.4 | +36.4 [+33.2, +39.5] |
| **FQI + guardrails + product rules (submitted)** | **23.2 [19.9, 26.4]** | **19.1 [15.0, 23.2]** | **21.4** | **+36.8 [+33.5, +40.0]** |

The submitted policy beats every baseline on all three estimators. Against the
model alone, the paired difference is WDR +0.4 [−0.2, +1.0], PDWIS −0.04,
DM −0.00: the rules cost nothing measurable (Section 3.5).

Business outcomes per episode (cross-fitted PDWIS; `results/outcome_rates.json`):

| | Old policy | simple_rule | rule_policy | **Submitted** |
|---|---:|---:|---:|---:|
| Opt-out | 24.6% | 22.5% | 4.0% | **2.6%** |
| Estimate sold | 5.7% | 5.4% | 9.2% | **12.4%** |
| Appointment booked | 8.1% | 5.9% | 9.4% | **12.2%** |
| Membership converted | 2.2% | 13.1% | 7.9% | 8.3% |
| Positive review | 4.5% | 5.4% | 3.9% | **1.2%** |
| Escalated | 7.5% | 6.4% | 6.8% | 5.1% |
| Proactive messages | 2.77 | 2.36 | 1.23 | 1.56 |

**Second protocol: the provided split** (train on `train_logs` only, score on
`valid_logs` only, 5,000 episodes; `results/holdout_valid.md`):

| Policy | WDR [95% CI] | PDWIS | DM | WDR gain vs old |
|---|---|---:|---:|---|
| old policy (logged) | −13.5 [−14.7, −12.2] | | | 0 |
| behavior_cloning | −34.1 | −36.7 | −28.9 | −20.6 |
| simple_rule | −6.0 | −5.3 | −2.8 | +7.5 [+0.8, +14.2] |
| rule_policy (ours) | 15.8 [11.2, 20.5] | 13.4 | 15.3 | +29.3 [+24.6, +34.0] |
| FQI, model only | 26.7 [15.8, 37.6] | 12.0 | 23.1 | +40.2 [+29.4, +51.0] |
| **submitted** | **26.2 [15.9, 36.5]** | **12.1** | **23.1** | **+39.6 [+29.4, +49.8]** |

This confirms the cross-fitted result on data the model never saw, with one
honest caveat: on this single split, PDWIS rates the learned policy (12.1) about
the same as the rule policy (13.4). With one 5,000-episode fold, PDWIS rests on
few matching episodes and is the noisiest estimator. WDR, DM and the four-times
larger cross-fit all put the learned policy clearly ahead. The rules vs model-only
difference here is −0.6 [−1.4, +0.2] (PDWIS +0.06, DM +0.02): a tie again.

### 3.3 Slices (WDR; old policy = actual logged return)

| Slice | n | Old | simple_rule | rule_policy | **Submitted** |
|---|---:|---:|---:|---:|---:|
| track = deal | 7,286 | 3.8 | −0.5 | 38.9 | **59.7** |
| track = nurture | 8,338 | −14.5 | −11.7 | 13.2 | **19.3** |
| track = relationship | 13,376 | −22.6 | −5.2 | 4.6 | **7.5** |
| topic = open_estimate | 9,775 | 1.3 | −1.2 | 33.3 | **49.1** |
| topic = maintenance_checkin | 5,206 | −25.2 | −13.9 | −0.3 | **4.3** |
| topic = service_issue | 812 | −23.0 | −5.2 | 3.6 | **14.7** |
| topic = repair_vs_replace | 1,063 | −14.6 | −12.0 | **13.2** | 10.0 |
| first signal = none | 14,696 | −19.7 | −10.0 | 6.3 | **12.4** |
| first signal = price_objection | 3,077 | 3.2 | −2.1 | 35.6 | **56.6** |
| first signal = unhappy | 1,467 | −25.0 | 17.6 | 17.6 | 17.6 |
| estimate = high | 5,608 | 2.5 | 3.9 | 32.6 | **48.1** |
| estimate = none | 9,184 | −20.9 | −8.5 | 3.3 | **3.7** |

The submitted policy is best or tied on nearly every slice. Its weakest areas are relationship /
no-estimate threads: positive but small gains, because the value there comes
mostly from avoiding opt-outs rather than from conversions.
`repair_vs_replace` and `install_warranty` are statistical ties with the rule
policy. Unhappy-first episodes are identical across our policies (all escalate
immediately).

### 3.4 Model selection and experiments that did *not* help

Compared on the same cross-fitted protocol. Every round is reproducible with
`python experiments.py <round>`; outputs are in `results/` (`model_selection.*`,
`improvement_experiments.*`, `innovation_experiments.*`, `final_round.*`):

| Variant | WDR | Paired WDR gain vs chosen [95% CI] | Verdict |
|---|---:|---|---|
| **chosen: FQI, strong regularization** | 23.2¹ | — | best and most consistent across estimators |
| FQI, default regularization | 18.9 | | weaker, wider CI |
| FQI, medium regularization | 25.2 | | similar WDR, but PDWIS rests on ESS = 12 |
| + interaction features (signal × track, ...) | 13.7 | **−9.5 [−16.7, −2.3]** | worse: more capacity, more over-fitting |
| even stronger regularization | 15.6 | −7.6 [−15.5, +0.3] | worse |
| bagged mean of 5 FQIs | 17.3 | −5.9 [−15.0, +3.1] | no gain at 5× cost |
| bagged, pessimistic (mean − 0.5·sd) | 16.2 | | worse |
| trust region: follow rules unless Q gain > 3 | 22.5 | −0.7 [−4.3, +3.0] | tie; a good, more conservative rollout option |
| xreg + interactions | 24.5 | +1.3 [−9.7, +12.2] | PDWIS looked like +19.6, but ESS = 4: **noise, rejected** |
| force PARK when cold | 23.6 | (vs mid) −1.5 | WAIT is slightly cheaper than PARK in the logs; not forced |
| *second round (`results/innovation_experiments.*`):* | | | |
| outcome-decomposed Q: P(outcome) × value + P(continue) × future | 15.6 | −7.2 [−20.3, +6.0] | worse. Looked like **+8.4 on a 3k-episode smoke test**, a reminder that small OPE samples mislead |
| pooled-action Q (one model, action as a feature) | 21.9 | −0.9 [−4.4, +2.7] | tie |
| monotonic priors (touch value ↓ in ignored_count, ↑ in patience) | 22.4 | −0.4 [−3.6, +2.9] | tie; a robustness option for production |
| ensemble: chosen FQI + outcome-decomposed Q | 14.3 | −8.5 [−17.1, +0.2] | worse |
| *third round (`results/final_round.*`), rules fixed before running:* | | | |
| exact final turn (dedicated one-step model at turn 3) | 20.9 | −1.8 [−6.4, +2.7] | fails non-inferiority (CI lower bound < −1) |
| separate model per turn (exact backward induction) | 20.0 | −2.7 [−7.3, +1.9] | worse: pooling across turns shares data |
| DR policy tree, depth 6 (fit directly to doubly-robust scores) | 18.6 | **−4.2 [−8.0, −0.3]** | worse |
| distilled tree, depth 6 (imitates the chosen policy) | 18.6 | −4.1 [−9.7, +1.5] | **the price of full interpretability is about 4 points** |
| 300 boosting iterations / 12 leaves | 17.6 / 18.5 | −5.2 / −4.2 | worse (300 iterations looked like +4.5 on a smoke test) |

¹ 23.2 here vs 22.7 for "FQI, model only" in 3.2: the experiment's FQE also saw
the extra interaction columns, so its value model differs slightly. Comparisons
within a table share one FQE. All variants in this section are compared as
models alone (no product rules), so the rules cannot mask a model difference.

Across three rounds, 15 variants were tested and none beat the chosen policy.
Three different model families (per-action, pooled, monotonic) converge on ≈ 22–23,
which suggests the policy is near the ceiling the *visible* state allows: the remaining
gap is the hidden customer type. Further offline tuning would mostly fit noise.

Selection rule: adopt a change only if its paired WDR gain has a CI above zero
*and* PDWIS and DM agree. With ~10 configurations compared on the same data,
the chosen policy's reported value is still slightly optimistic (winner's
curse). The gap to the next-best baseline is far larger than that effect.

### 3.5 Product rules and stress tests (`results/robustness.*`, `results/reward_sensitivity.json`)

**Each product rule was tested on its own**, as a mask on the model's argmax,
with the same cross-fitted protocol and paired against the model alone. The
rules were proposed from a behaviour audit of the model-only policy: it still
sent a proactive touch in 10% of states where the homeowner had run out of
patience and said nothing (459 of 4,512), where every kind of logged touch
loses 10–18 points on average. A rule ships only if it is **non-inferior**: paired WDR CI lower
bound > −1, with PDWIS and DM not contradicting it.

| Rule (on top of the model) | Paired WDR [95% CI] | PDWIS | DM | Decision |
|---|---|---:|---:|---|
| `risk`: escalate when service risk ≥ 0.8 | +0.18 [−0.15, +0.52] | +0.00 | −0.02 | **kept** |
| `p0`: no touch when patience = 0 and the homeowner is silent | +0.55 [+0.06, +1.05] | −0.04 | −0.01 | **kept** |
| `nonmember`: no membership touch to a non-member | +0.36 [−0.00, +0.72] | +0.00 | −0.00 | **kept** |
| **all three (submitted)** | **+0.43 [−0.16, +1.02]** | −0.04 | −0.00 | **submitted** |
| `repeat`: no repeated ask/nudge; repeat offer only if engaged | −0.13 [−0.97, +0.71] | +0.72 | −0.13 | rejected: WDR and DM say it costs value; ESS drops 32 → 26 |
| `cold`: no sales touch once `ignored ≥ 2` | −0.34 [−1.30, +0.62] | +0.12 | −0.20 | rejected: fails non-inferiority |

The kept rules are **value-neutral, not value-adding**: only `p0` has a WDR CI
above zero, and PDWIS and DM do not confirm it. They are there because each one
is a promise a business would want guaranteed rather than learned: never pester
someone who has gone quiet and run out of patience, never pitch a membership to
someone who has none, and always put a person on a high-risk service case. The
evidence says they cost nothing to keep. The two rejected rules sounded
sensible but measurably got in the model's way. They remain available as
switches (`policy.blocked_actions`).

**Escalation precision.** In the logs, 1,739 of the old policy's escalations had
a negative reward (a CSR called someone who did not need it). The submitted
policy would have made **none** of them. All 275 logged escalations it agrees
with paid off. This is why doubling the cost of an unneeded escalation (below)
leaves its value unchanged.

**Noisy observations.** The held-out evaluator may observe customers less
cleanly than the logs. To test this, re-score the policy on logged states
after corrupting only what it *sees*: (a) `hint30`: 30% of `track_hint` values
re-drawn at random; (b) `scores15`: N(0, 0.15) noise on all four scores;
(c) both. Logged actions and rewards are unchanged, so OPE stays valid. The noise
is seeded per (case, turn), so every estimator sees the same corruption.

| Scenario | Submitted: DM | Submitted: WDR [95% CI] | rule_policy: DM | rule_policy: WDR |
|---|---:|---|---:|---:|
| clean | 21.4 | 23.2 [19.9, 26.4] | 14.5 | 15.8 |
| `hint30` | 21.2 | 21.4 [18.5, 24.2] | 14.0 | 15.5 |
| `scores15` | 19.9 | 23.8 [14.9, 32.6] | 14.3 | 16.0 |
| both | 19.8 | 24.4 [13.7, 35.1] | 13.8 | 15.5 |

Under noise, matching episodes become rarer (ESS 33 → 13), so WDR and PDWIS
widen sharply; DM is the stable reading. On DM, a scrambled hint costs 0.2,
noisy scores about 1.5, and the gap to the rule policy stays about 6 points.
The policy does not hinge on `track_hint` being right.

**Harsher stress test** (`python experiments.py stress`, `results/stress.*`). The
same method, pushed further on the submitted policy: more score noise, a 40%
scrambled hint, and 10% of non-safety signals missed (an unhappy signal is never
hidden). DM change is relative to the clean submitted policy.

| Scenario | DM | DM change | Decisions changed |
|---|---:|---:|---:|
| clean | 21.4 | — | — |
| scores σ = 0.15 / 0.20 / 0.25 | 19.9 / 18.9 / 17.3 | −1.4 / −2.5 / −4.1 | 24% / 28% / 32% |
| `track_hint` 40% scrambled | 21.1 | −0.3 | 5% |
| 10% of signals missed | 21.1 | −0.3 | 2% |
| combined (30% hint, σ = 0.15, 10% signals) | 19.6 | −1.8 | 27% |
| rule_policy: clean / scores σ = 0.20 | 14.5 / 14.1 | | |

Value degrades gracefully and in the expected direction: steadily with score noise,
barely with a scrambled hint or missed signals. Even at σ = 0.25 the policy (17.3)
stays above the rule policy on clean inputs (14.5). Score noise flips up to a third
of decisions but costs little value, because many of those states are near-ties
between actions. **The noisy scores are the input to watch** (Q7 monitoring).

*A lesson in reading these numbers.* An earlier run of this test, on the model
before the product rules and with a different noise draw, gave a WDR change of
**−9.5 [−17.8, −1.2]** at σ = 0.2: apparently significant. Here the same scenario
gives **+1.8 [−7.9, +11.4]**. Under input noise, the importance-weighted
estimates depend on which few episodes still match the logged actions, so they
swing with the noise draw (ESS falls from 33 to 13–29). Only DM moves
consistently, which is why it is the reading used above.

**A different reward.** If the business values outcomes differently, does the
ranking survive? The *same* policies are re-scored (cross-fitted PDWIS, not
retrained) with logged rewards rescaled by outcome:

| Reward variant | Old policy | simple_rule | rule_policy | **Submitted** |
|---|---:|---:|---:|---:|
| as given | −13.6 | −6.0 | 14.8 | **19.1** |
| opt-out 1.5× as costly | −21.3 | −13.2 | 13.6 | **18.3** |
| positive review 3× as valuable | −12.8 | −5.1 | 15.7 | **19.4** |
| unneeded escalation 2× as costly | −15.0 | −6.0 | 14.8 | **19.1** |
| sales and bookings worth half | −18.3 | −10.2 | 7.6 | **9.7** |

The submitted policy ranks first in every variant without retraining. Even with
reviews worth three times as much, the review trade-off in Q6 does not flip the
ranking. Halving the value of sales hurts the most, as expected for a policy
whose gains come mostly from closing; retraining under such a reward would
shift it toward care actions.

### 3.6 The review trade-off as a business menu (`results/review_tradeoff.md`)

The submitted policy gives up positive reviews (4.5% → 1.2%) because the given
reward prices a review at about +11 and an opt-out at −61. That price is a
business decision, not a fact in the data, so I retrained the same policy
(same features, rules and settings) with reviews worth 2×, 3×, 5× and 8×, and
scored every version under the **original** reward. The business can then pick a
point on the curve instead of accepting mine.

![Review rate vs return as the review weight grows](results/figures/review_tradeoff.png)

| Review worth | Positive reviews | Return, DM | Return, WDR [95% CI] | Paired WDR vs submitted |
|---|---:|---:|---|---|
| 1× (submitted) | 1.2% | 21.4 | 23.2 [19.9, 26.4] | — |
| 2× | 2.1% | 21.0 | 20.0 [13.8, 26.2] | −3.1 [−9.2, +3.0] |
| **3×** | **4.6%** | **20.5** | 21.1 [15.8, 26.4] | −2.1 [−7.3, +3.2] |
| 5× | 5.5% | 19.5 | 19.3 [14.8, 23.9] | −3.8 [−8.7, +1.1] |
| 8× | 6.9% | 18.8 | 21.0 [17.3, 24.6] | −2.2 [−6.2, +1.9] |
| old policy | 4.5% | | −13.6 | |

**Reading it:** at 3× the review rate is back to the old policy's level for
about 1 point of return on DM (0.8), the stable estimator; WDR puts it at
−2.1 with an interval that includes zero. Every version stays more than 30
points above the old policy. The return falls steadily on DM, and WDR and
PDWIS agree within their intervals; their point estimates are not monotone
because each retrained policy matches fewer logged episodes (ESS 18–24 vs 33).
The per-version opt-out and booking rates in the results file rest on the same
small ESS and should be read as directions, not measurements.

**Recommendation:** ship the 1× policy if the reward is right. If the business
says reviews matter more than +11 (for local search ranking, say), the 3×
version is the natural choice. It needs only a retrain with one changed
weight; nothing else in the pipeline changes.

## Q4. Limits of learning from old logs

1. **Counterfactuals are missing.** We see the outcome only for the action the
   old policy took. Everything else is inferred, through importance weights
   (unbiased but high-variance: a deterministic policy agrees with a 4-step logged
   episode rarely, so ESS is 8–40 per fold of ~7,000 episodes) or through a value
   model (low variance but biased if the model is wrong).
2. **Overlap is thin where it matters.** The old policy escalated or parked in
   only 2–4% of states, so Q-values for those actions in unusual states are
   extrapolations. Regularization and the escalation guardrails limit the damage,
   but cannot remove it.
3. **OPE assumptions.** We assume (a) the logged `action_prob` is correct,
   (b) the old policy chose actions only from what is in the observation
   (no hidden confounders), and (c) the held-out evaluator has the same
   dynamics and rewards as the logs. If (c) fails, e.g. a different reward on
   positive reviews or noisier `track_hint`, the offline ranking may not hold.
4. **Hidden state.** The true customer type is only partly visible through noisy
   hints. A Markov model on observations treats it as noise, which caps how well
   any policy can do.
5. **Uncertainty of DM is understated.** Its CI does not include refitting the
   FQE model. That is why WDR and PDWIS, not DM, are used for decisions.
6. **The reward is the business objective only as far as it was designed to be.**
   Anything the reward does not price (long-term brand, CSR workload, review
   value) the policy will not protect. Section 3.5 checks how the ranking moves
   when outcome values change.
7. **What the stress tests cannot show.** Section 3.5 perturbs what the policy
   *sees* (noisier hints and scores) on logged states. It cannot reproduce a
   simulator whose *dynamics* differ, for example customers who opt out faster
   after an offer. Only the held-out evaluator or a controlled live test can.

## Q5. Visible fields vs. leakage

**Used (visible at decision time):** every field of the current `observation`:
`turn, day, topic, equipment_type, season, weather_extreme, track_hint, heat,
estimate_value_bucket, membership_status, customer_signal, ignored_count,
touch_count, user_patience, days_since_last_inbound/outbound, last_action,
previous_actions`, and the noisy scores (`urgency, price_sensitivity,
service_risk, relationship`). Prior observations in `history` would also be
legitimate, but tested as useless and are not used as features. `history` is
read only for the *names* of past actions, and only when the observation lacks
`previous_actions` (the same information, so no new signal).

**Leakage (never used as policy inputs):** `next_observation`, `reward`, `done`,
`info.outcome`, `info.cost_cents`, `info.latency_ms`, the episode's final
outcome or return, and any hidden simulator state (true track, true urgency).
Also `action_prob`: it is the *old* policy's probability, used only as an
importance weight in training and evaluation, never as a feature. `case_id` and
`episode_id` are visible but identifiers, so they are excluded to avoid
memorization. `next_observation` and `reward` are used only as *training
targets* in the Bellman backup, which is their legitimate role.

## Q6. Three most likely failure modes

1. **Evaluator or world shift.** The policy relies heavily on `track_hint` and
   `customer_signal`. If the held-out simulator (or production) has noisier
   hints, a different signal mix, or different reward weights, the learned
   values are miscalibrated. The worst case: *offers to relationship customers
   mislabelled as deals*, which drives opt-outs back up. **Measured:** Section 3.5
   re-scores the policy with 30% of `track_hint` values re-drawn at random and
   with noise on every score; it degrades gracefully and stays far above every
   baseline. Mitigations: the rule fallback; the product rules; monitoring
   opt-outs by `track_hint`.
2. **Over-quiet on relationship care.** The policy WAITs a third of the time and
   rarely sends check-ins, so positive reviews drop from 4.5% to 1.2%. The
   reward (+11 per review) says that is the right trade-off. A real business may
   value reviews, retention, or a service-quality check after every repair more
   than that. This is a reward-specification risk, not a modelling one.
   Section 3.5 shows that even at 3× the review value the policy still ranks
   first, and Section 3.6 shows that retraining with reviews worth 3× restores
   the old review rate for about 1 point. Mitigation: choose the review weight
   with the business, or add a minimum-care rule (one check-in after a completed
   repair).
3. **Wrong extrapolation in rare states.** Where the old policy almost never
   tried an action, Q-values are guesses. The max operator will occasionally
   pick an action because its error is optimistic. Examples: escalating
   high-risk-score customers who are actually fine (CSR cost), or a final-turn
   OFFER to a fragile thread. On logged data the escalation side looks clean
   (none of the 1,739 costly logged escalations would be repeated; Section 3.5),
   but that is only where the old policy tried. Mitigations: strong
   regularization; escalation guardrails; monitoring escalation volume and
   per-action outcome rates against the offline estimates.

**A failure mode found and fixed during this work:** the evaluator's
observations may be formatted differently from the logs. Fuzz-testing `act()`
showed that `customer_signal = "Unhappy"` (capitalized) bypassed the unhappy
guardrail and received `OFFER_SCHEDULING`, and that `previous_actions` given only
through `history` was ignored. Input normalization fixes both, and tests now
assert the *right* action for re-formatted inputs, not just *a* valid action.

## Q7. Rolling out to 5% of production traffic

**Before the 5%:** run in shadow mode for 1–2 weeks (decide, don't send) and
compare decisions with the current system. Have a human review a sample of
escalations, offers to `relationship` threads, and every case where the
policy did *not* escalate a high-risk customer.

**During the 5%:** randomize at the **homeowner** level with a concurrent
control. Log the policy's decision, its Q-values, which product rule fired, and
a propensity, so later offline evaluation is possible.

**Safer alternatives to exploring on real customers.** The policy is greedy, so
on its own it generates no data about the actions it does not take.
1. Keep learning from the *current* system's logs, which already have
   propensities (this whole report is that).
2. Where new data is needed, randomize only among actions that are safe in that
   state and close in Q-value (e.g. WAIT vs CHECK_IN on a cold relationship
   thread), with a floor propensity so the next round of OPE has overlap. Never
   randomize escalation, or offers to unhappy or exhausted customers.
3. Change the policy conservatively: retrain on the new logs and adopt a change
   only if it passes the same paired, pre-registered test as in Section 3.4.

Each product rule is a named switch (`policy.GUARD_RULES`), so one rule can be
turned off without retraining or touching the model.

**Monitor** (daily, by track / topic / estimate value):

| Type | Metric | Expectation from offline |
|---|---|---|
| Trust guardrail | opt-out / STOP rate, complaints | far below control |
| Safety guardrail | unhappy or safety threads not escalated, time to human | 0 unhappy missed |
| Ops guardrail | escalations per day vs CSR capacity | ≤ control |
| Primary | estimates sold, appointments booked, revenue per thread | above control |
| Secondary | membership conversions, positive reviews / CSAT, messages per homeowner | reviews may dip: watch |
| Health | fallback-path rate, action mix drift, latency, errors | fallback ≈ 0% |
| Input drift | distributions of the four scores and `track_hint` vs. training (e.g. PSI) | stable; score noise σ = 0.25 costs ~4 pts on DM (3.5) |

**How long until we know?** Two kinds of check, with sample sizes from the
logs (two-sided α = 0.05, power 0.8; episode-return SD = 44.5; at 5% traffic
the control arm is 19× larger, so the treated arm is the bottleneck):

| Check | Question | Treated threads needed |
|---|---|---:|
| vs. control | Opt-out below control (offline: 2.6% vs 24.6%) | ~6 |
| vs. control | Return above control by ≥ 10 / ≥ 5 points (offline: +36) | 164 / 655 |
| vs. offline forecast | Opt-out above the forecast 2.6% by 2 pp / 1 pp | 596 / 2,197 |
| vs. offline forecast | Sales + bookings below the forecast 24.6% by 4 pp | 877 |
| vs. offline forecast | Escalations above the forecast 5.0% by 2.5 pp | 674 |

Formulas: vs. control, n_t = (z_α + z_β)² (σ_t² + σ_c²/19) / Δ²; vs. forecast (one-sample),
n_t = (z_α √(p₀q₀) + z_β √(p₁q₁))² / (p₁ − p₀)², with z_α = 1.96 and z_β = 0.84.

The comparison with control answers "is it better?" and resolves within days,
because the predicted effect is large. The comparison with **our own offline
forecast** answers "were the offline estimates right?". That is the real risk
of a policy learned from old logs, and it takes longer. The forecast checks
are the ones that gate expansion. At, say, 1,000 new threads a day (50 treated),
the 2-pp opt-out check needs about two weeks, and the 1-pp check about six.

**Roll back immediately** if any unhappy or safety-flagged customer is not
escalated, or if the fallback/error rate spikes. **Roll back after a
pre-registered sequential test** (e.g. O'Brien–Fleming boundaries, looks every
~200 treated threads) if the opt-out rate rises **2 pp above the offline
forecast**, escalations exceed CSR capacity, or bookings plus sales fall 4 pp
below the forecast. A trigger relative to *control* alone (e.g. "+1 pp over
control") would be far too loose here: control opts out at 24.6%, so the
policy could be ten times worse than forecast and never trip it. If
reviews or CSAT drop more than the business accepts, add the minimum-care rule
rather than roll back. Then expand to 25% and 50% only if the guardrails hold.

## Reproducibility

See `README.md`. `python train.py --include-valid` rebuilds the submitted model
(seeded), `python evaluate.py` reproduces the tables in `results/`,
`python evaluate.py --holdout` the train→valid protocol, and
`python experiments.py <round>` each experiment round (including `robustness`,
`rewards`, `outcomes`, `explain`, `calibration` and `tradeoff`), and
`python make_figures.py` redraws the figures from the archived results. The 35
tests run in about 15 seconds.

**Tests** (`tests/`): besides policy behaviour and robustness (including a seeded
fuzz test of `act()` on mangled inputs; `FUZZ_N=80000` for a long run), the estimators are
checked against a synthetic problem with a *known* true value. PDWIS and WDR
recover it, WDR stays correct when the value model is deliberately wrong
(double robustness), and an injected weighting bug makes these tests fail. FQI is
checked to prefer a delayed reward over an immediate one, the JSON export to
match sklearn, and the features to ignore post-decision (leakage) fields.
The evaluator-check helpers (next logged action, return-to-go) have their own
tests, including one that rejects unsorted or truncated logs.
