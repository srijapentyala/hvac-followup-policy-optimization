# HVAC Follow-up Next-Action Policy — Report

## TL;DR

* **Policy:** one guardrail (unhappy → human) plus a learned long-term value model:
  Fitted Q-Iteration with gradient-boosted trees, trained on all 29,000 logged
  episodes and served as stdlib-only Python. A hand-written rule policy is the fallback.
* **Offline result** (4-fold cross-fitted, doubly-robust): expected episode return
  **+22.7** vs **−13.6** for the old policy, a gain of **+36.4 [95% CI +33.2, +39.5]**.
  It is the best of all baselines on all three estimators, and it beats the old policy on every slice examined.
* **What changes for customers** (importance-weighted estimates): opt-outs
  **24.6% → 2.6%**, estimates sold **5.7% → 12.4%**, appointments booked
  **8.1% → 12.2%**, proactive messages per thread **2.8 → 1.6**. The cost is
  **fewer positive reviews (4.5% → 1.2%)**: the policy sends fewer relationship check-ins.
* **Caveat:** every number here is an *offline estimate from old logs*. It shows
  the policy is better *in the environment that produced the logs*. It does not
  prove the same gain on a different simulator or on real customers (Section 4).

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
strong L2 regularization were chosen by cross-fitted OPE (Section 3.3).

**Serving (`policy.py`).** The trees are exported to JSON and evaluated by a
40-line tree walker. It uses no numpy or sklearn, takes ~0.7 ms per call, and its
output matches sklearn to 1e-5. Layers:
1. Guardrail: `customer_signal == "unhappy"` → `ESCALATE_TO_HUMAN`.
2. argmax over the 8 actions of Q(s, a).
3. If the model is unavailable or anything throws, `rule_policy()`; if that also fails, `WAIT`.

## Q1. When does the policy do what? (product language)

Profiled over all logged validation states:

| Action | When the policy uses it |
|---|---|
| **ESCALATE_TO_HUMAN** (≈5%) | Always when the customer is unhappy (hard rule). It also learned on its own to escalate ~90% of cases with high service risk (score > 0.78) and a third of `service_issue` threads. Almost never otherwise |
| **OFFER_SCHEDULING** (≈23%) | When a homeowner with an open estimate has voiced something concrete (price, competitor, spouse, or positive interest): ~75% of such deal-track states and ~60% on nurture. Also as a last-turn move on warm sales threads, since at the final step only a close has positive value |
| **ASK_OBJECTION** (≈8%) | On sales threads (open estimate, aging equipment, repair-vs-replace) with **no signal yet**, about a third of the time, to find out what is blocking the decision. Almost never on relationship threads, where it rarely surfaces anything and raises opt-outs |
| **ESTIMATE_NUDGE** (≈2%) | Rarely: a blind nudge is the weakest way to get a signal, with the highest opt-out cost. Kept for some high-value deal threads early in the episode |
| **MEMBERSHIP_TOUCH** (≈20%) | For members (active, expiring, lapsed) on maintenance, plan-visit, renewal and weather-tip threads. Never for non-members |
| **CHECK_IN** (≈7%) | Early in service threads with no estimate and no membership angle (maintenance check-ins, install warranty, weather tips): "is the system running OK?" |
| **WAIT** (≈33%) | Whenever another touch is expected to cost more than it earns: cold threads with no signal, low patience, or after the useful touch has already happened |
| **PARK_THREAD** (≈4%) | Mostly on the last turn for threads that have gone cold (`ignored_count ≥ 2` or no patience left) |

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

CIs come from bootstrapping episodes within folds. Differences between policies
are **paired** (same folds, same resamples). Full tables: `results/ope_results.md`.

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
| **FQI policy (submitted)** | **22.7 [19.5, 25.9]** | **19.2 [15.1, 23.2]** | **21.4** | **+36.4 [+33.2, +39.5]** |

Business outcomes per episode (cross-fitted PDWIS; `results/outcome_rates.json`):

| | Old policy | simple_rule | rule_policy | **FQI** |
|---|---:|---:|---:|---:|
| Opt-out | 24.6% | 22.5% | 4.0% | **2.6%** |
| Estimate sold | 5.7% | 5.4% | 9.2% | **12.4%** |
| Appointment booked | 8.1% | 5.9% | 9.4% | **12.2%** |
| Membership converted | 2.2% | 13.1% | 7.9% | 8.3% |
| Positive review | 4.5% | 5.4% | 3.9% | **1.2%** |
| Escalated | 7.5% | 6.4% | 6.8% | 5.0% |
| Proactive messages | 2.77 | 2.36 | 1.23 | 1.56 |

### 3.3 Slices (WDR; old policy = actual logged return)

| Slice | n | Old | simple_rule | rule_policy | **FQI** |
|---|---:|---:|---:|---:|---:|
| track = deal | 7,286 | 3.8 | −0.5 | 38.9 | **59.1** |
| track = nurture | 8,338 | −14.5 | −11.7 | 13.2 | **18.5** |
| track = relationship | 13,376 | −22.6 | −5.2 | 4.6 | **7.7** |
| topic = open_estimate | 9,775 | 1.3 | −1.2 | 33.2 | **48.2** |
| topic = maintenance_checkin | 5,206 | −25.2 | −13.9 | −0.2 | **4.2** |
| topic = service_issue | 812 | −23.0 | −5.2 | 3.6 | **14.6** |
| topic = repair_vs_replace | 1,063 | −14.6 | −12.0 | **13.0** | 10.7 |
| first signal = none | 14,696 | −19.7 | −10.0 | 6.3 | **12.5** |
| first signal = price_objection | 3,077 | 3.2 | −2.1 | 35.7 | **56.5** |
| first signal = unhappy | 1,467 | −25.0 | 17.6 | 17.6 | 17.6 |
| estimate = high | 5,608 | 2.5 | 3.9 | 32.5 | **48.1** |
| estimate = none | 9,184 | −20.9 | −8.5 | 3.3 | **4.0** |

FQI is best or tied on nearly every slice. Its weakest areas are relationship /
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

¹ 23.2 here vs 22.7 in 3.2: the experiment's FQE also saw the extra interaction
columns, so its value model differs slightly. Comparisons within a table share one FQE.

Across three rounds, 15 variants were tested and none beat the chosen policy.
Three different model families (per-action, pooled, monotonic) converge on ≈ 22–23,
which suggests the policy is near the ceiling the *visible* state allows: the remaining
gap is the hidden customer type. Further offline tuning would mostly fit noise.

Selection rule: adopt a change only if its paired WDR gain has a CI above zero
*and* PDWIS and DM agree. With ~10 configurations compared on the same data,
the chosen policy's reported value is still slightly optimistic (winner's
curse). The gap to the next-best baseline is far larger than that effect.

## Q4. Limits of learning from old logs

1. **Counterfactuals are missing.** We see the outcome only for the action the
   old policy took. Everything else is inferred, through importance weights
   (unbiased but high-variance: a deterministic policy agrees with a 4-step logged
   episode rarely, so ESS is 8–40 per fold of ~7,000 episodes) or through a value
   model (low variance but biased if the model is wrong).
2. **Overlap is thin where it matters.** The old policy escalated or parked in
   only 2–4% of states, so Q-values for those actions in unusual states are
   extrapolations. Regularization and the unhappy guardrail limit the damage,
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
   value) the policy will not protect.

## Q5. Visible fields vs. leakage

**Used (visible at decision time):** every field of the current `observation`:
`turn, day, topic, equipment_type, season, weather_extreme, track_hint, heat,
estimate_value_bucket, membership_status, customer_signal, ignored_count,
touch_count, user_patience, days_since_last_inbound/outbound, last_action,
previous_actions`, and the noisy scores (`urgency, price_sensitivity,
service_risk, relationship`). Prior observations in `history` would also be
legitimate, but tested as useless and are not used.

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
   mislabelled as deals*, which drives opt-outs back up. Mitigations: the rule
   fallback; the trust-region variant; monitoring opt-outs by `track_hint`.
2. **Over-quiet on relationship care.** The policy WAITs a third of the time and
   rarely sends check-ins, so positive reviews drop from 4.5% to 1.2%. The
   reward (+11 per review) says that is the right trade-off. A real business may
   value reviews, retention, or a service-quality check after every repair more
   than that. This is a reward-specification risk, not a modelling one.
   Mitigation: a minimum-care rule (one check-in after a completed repair), or a
   higher review weight, decided with the business.
3. **Wrong extrapolation in rare states.** Where the old policy almost never
   tried an action, Q-values are guesses. The max operator will occasionally
   pick an action because its error is optimistic. Examples: escalating
   high-risk-score customers who are actually fine (CSR cost), or a final-turn
   OFFER to a fragile thread. Mitigations: strong regularization; escalation
   guardrails; monitoring escalation volume and per-action outcome rates
   against the offline estimates.

(Also handled by tests: malformed or missing observation fields never crash the policy.)

## Q7. Rolling out to 5% of production traffic

**Before the 5%:** run in shadow mode for 1–2 weeks (decide, don't send) and
compare decisions with the current system. Have a human review a sample of
escalations, offers to `relationship` threads, and every case where the
policy did *not* escalate a high-risk customer.

**During the 5%:** randomize at the **homeowner** level with a concurrent
control. Log the policy's decision, its Q-values, and a propensity, so later
offline evaluation is possible. Rather than exploring on real customers, add
small randomization *only among safe actions* (e.g. WAIT vs CHECK_IN),
never for escalation or offers on unhappy customers.

**Monitor** (daily, by track / topic / estimate value):

| Type | Metric | Expectation from offline |
|---|---|---|
| Trust guardrail | opt-out / STOP rate, complaints | far below control |
| Safety guardrail | unhappy or safety threads not escalated, time to human | 0 unhappy missed |
| Ops guardrail | escalations per day vs CSR capacity | ≤ control |
| Primary | estimates sold, appointments booked, revenue per thread | above control |
| Secondary | membership conversions, positive reviews / CSAT, messages per homeowner | reviews may dip: watch |
| Health | fallback-path rate, action mix drift, latency, errors | fallback ≈ 0% |

**Roll back immediately** if any unhappy or safety-flagged customer is not
escalated, or if the fallback/error rate spikes. **Roll back after a
pre-registered sequential test** if the opt-out rate exceeds control by a set
margin (e.g. +1 pp absolute), escalations exceed CSR capacity, or bookings
plus sales are significantly below control after the planned sample size. If
reviews or CSAT drop more than the business accepts, add the minimum-care rule
rather than roll back. Then expand to 25% and 50% only if the guardrails hold.

## Reproducibility

See `README.md`. `python train.py --include-valid` rebuilds the submitted model
(seeded), `python evaluate.py` reproduces the tables in `results/`, and
`python experiments.py <round>` reproduces each experiment round.

**Tests** (`tests/`): besides policy behaviour and robustness, the estimators are
checked against a synthetic problem with a *known* true value. PDWIS and WDR
recover it, WDR stays correct when the value model is deliberately wrong
(double robustness), and an injected weighting bug makes these tests fail. FQI is
checked to prefer a delayed reward over an immediate one, the JSON export to
match sklearn, and the features to ignore post-decision (leakage) fields.
