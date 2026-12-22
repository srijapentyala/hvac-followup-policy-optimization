# HVAC Follow-up Next-Action Policy

Offline reinforcement learning for an AI follow-up assistant used by HVAC
contractors. After a technician's visit, the assistant decides the **next
action** for each homeowner conversation: wait, check in, nudge an estimate,
ask what is blocking the decision, offer scheduling, touch a membership, park
the thread, or escalate to a human. The goal is not to send more messages. It
is to balance sales and bookings against customer trust, cost and opt-outs.

The assignment is in [TASK.md](TASK.md). The full write-up, which answers the
seven questions the task asks, is [submission/report.md](submission/report.md).

**In one line:** a learned long-term value model, wrapped in tested guardrails,
turns the old policy's **−13.6** points per conversation into **+23.2**, a gain
of **+36.8 (95% CI +33.5 to +40.0)**. Opt-outs fall from 25% to 3% and sales
roughly double.

![Expected return per conversation for every policy](submission/results/figures/policy_value.png)

---

## Contents

1. [The problem](#1-the-problem)
2. [Why it is hard](#2-why-it-is-hard)
3. [What the logs showed](#3-what-the-logs-showed)
4. [Approach](#4-approach)
5. [How the policy was evaluated](#5-how-the-policy-was-evaluated)
6. [Results](#6-results)
7. [What was tried and rejected](#7-what-was-tried-and-rejected)
8. [Robustness and trade-offs](#8-robustness-and-trade-offs)
9. [Limitations and failure modes](#9-limitations-and-failure-modes)
10. [Rolling out to 5% of traffic](#10-rolling-out-to-5-of-traffic)
11. [Repository map](#11-repository-map)
12. [Running it](#12-running-it)
13. [Engineering and tests](#13-engineering-and-tests)

---

## 1. The problem

Each homeowner conversation is an **episode of at most 4 decisions**. At each
step the policy sees an `observation` (topic, equipment, season, customer
signal, patience, noisy scores, previous actions and so on) and returns one of
eight actions:

| Action | Ends the episode? | Meaning |
|---|:---:|---|
| `WAIT` | No | Do nothing this step |
| `CHECK_IN` | No | Relationship check-in: "is the AC running OK?" |
| `ESTIMATE_NUDGE` | No | Light reminder about an open quote |
| `ASK_OBJECTION` | No | Ask what is blocking the decision |
| `OFFER_SCHEDULING` | Sometimes | Move toward booking or a decision |
| `MEMBERSHIP_TOUCH` | Sometimes | Renewal, win-back or plan-visit reminder |
| `PARK_THREAD` | Yes | Politely stop nudging |
| `ESCALATE_TO_HUMAN` | Yes | Hand off to a technician or CSR |

The deliverable is `submission/policy.py`, which exposes
`act(observation, history) -> action`. The company scores it on a held-out
simulator that we never see.

## 2. Why it is hard

* **Only one outcome is observed per decision.** The logs come from an older
  policy. When it sent a nudge, we never see what a check-in would have done.
  Both learning and evaluation have to reason about actions that were not taken.
* **Payoffs are delayed.** `ASK_OBJECTION` earns nothing immediately, but
  surfacing the blocker makes a later offer close far more often. A one-step
  model never learns to ask.
* **Imitation copies old mistakes.** The old policy loses value on average
  (−13.6 per conversation), so cloning it is not an option.
* **The inputs are noisy.** `track_hint` can be wrong, and the four scores are
  noisy estimates of hidden customer traits.
* **There is no simulator.** Every number has to come from logged data, and the
  evaluation itself has to be checked.

## 3. What the logs showed

Exploratory analysis of the training logs ([report §1](submission/report.md#1-what-the-logs-taught-us)) shaped the design:

| Finding | What it means for the policy |
|---|---|
| An opt-out costs −61, the largest loss. It becomes more likely with each turn, with ignored touches, with zero patience and on relationship threads | Sales pressure on cold or relationship threads destroys value |
| `OFFER_SCHEDULING` closes ~50% of the time after a voiced objection, but only ~11% with no signal | Offer when there is something to act on |
| `ASK_OBJECTION` surfaces an objection ~50% of the time on deal and nurture threads, but ~18% on relationship threads | Its value is revealing the blocker, so it pays off one or two steps later |
| `WAIT` costs about 0 and never creates a signal | Waiting is the cheap way to avoid a bad touch |
| `ESCALATE` returns +21 for unhappy customers and about −19 otherwise | Escalate narrowly, never as a fallback |
| The old policy gave every action a non-zero probability in every logged state | Importance-weighted learning and evaluation are possible |

## 4. Approach

### 4.1 Why reinforcement learning

Behaviour cloning scores **−31.8** offline, worse than the old policy itself.
Optimizing only the immediate reward never asks the objection question. So
the policy optimizes the **full remaining return of the conversation**.

### 4.2 Fitted Q-Iteration ([`train.py`](submission/train.py))

For each action we learn Q(state, action): the expected total reward from
this step to the end of the conversation, if we take that action now and act
well afterwards.

* One gradient-boosted regressor per action (scikit-learn
  `HistGradientBoostingRegressor`).
* Training works backwards: Q = reward + the best Q at the next state. Episodes
  have at most 4 steps, so **4 iterations give the exact finite-horizon
  answer**.
* Features use only fields visible at decision time ([`policy.featurize`](submission/policy.py)):
  numeric fields, one-hot categories, and counts of previous actions. Training
  and inference share this single function.

### 4.3 Regularization: the key design choice

Taking the max over eight noisy estimates rewards whichever action happens to
be **overestimated** (maximization bias), usually one with little data behind
it. The fix is deliberately simple trees: at most 8 leaves, at least 100
samples per leaf, strong L2 and a small learning rate. These settings were
chosen with the cross-fitted evaluation below. Bigger models consistently
scored worse ([§7](#7-what-was-tried-and-rejected)).

### 4.4 How `act()` decides ([`policy.py`](submission/policy.py))

```text
observation ──► 0. normalize ──► 1. guardrails ──► 2. best allowed Q ──► action
                                     │                     │
                                     └── forced escalation └── 3. fallback: rule_policy, then WAIT
```

0. **Normalize the input.** The evaluator's observations may be formatted
   differently from the logs. Casing (`"Unhappy"`), whitespace, NaN and inf,
   numbers or booleans sent as strings, missing fields (filled with the
   training median, never an extreme), and a trail of actions given only in
   `history` are all handled. On all 90,298 logged observations this step
   changes nothing (tested).
1. **Guardrails.** An unhappy customer, or `service_risk_score >= 0.8`, always
   goes to `ESCALATE_TO_HUMAN`.
2. **Learned value within product rules.** Otherwise the policy picks the
   action with the highest Q among the actions the product rules allow. Ties
   go to `WAIT`, the least intrusive action.
3. **Fallback.** If the model file is missing or anything fails, a readable
   hand-written `rule_policy` decides (it scores +15.8 on its own). If even
   that fails, the policy returns `WAIT`. **`act()` never raises.**

### 4.5 Product rules, each tested before shipping

Every rule had to be **non-inferior** under the same evaluation as the model:
the lower bound of the paired 95% CI had to stay above −1.

| Rule | Paired gain vs model alone | Decision |
|---|---|---|
| `risk`: service risk ≥ 0.8 → human | +0.18 [−0.15, +0.52] | kept |
| `p0`: no proactive touch when patience is 0 and the homeowner is silent | +0.55 [+0.06, +1.05] | kept |
| `nonmember`: no membership pitch to a non-member | +0.36 [−0.00, +0.72] | kept |
| `repeat`: no repeated ask or nudge | −0.13 [−0.97, +0.71] | **rejected** |
| `cold`: no sales touch once 2 touches were ignored | −0.34 [−1.30, +0.62] | **rejected** |

The kept rules are **value-neutral, not value-adding**. They are there because
each one is a promise a business would want guaranteed rather than learned.
Each is a named switch (`policy.GUARD_RULES`), so any rule can be turned off
without retraining.

### 4.6 What the policy does, in product language

Profiled by running the shipped `act()` on all 90,298 logged states ([report Q1](submission/report.md#q1-when-does-the-policy-do-what-product-language)):

| Action | Share | When |
|---|---:|---|
| `WAIT` | ≈32% | Another touch would cost more than it earns: cold threads, low patience, or after the useful touch has already happened |
| `OFFER_SCHEDULING` | ≈23% | An open estimate plus a concrete signal (price, competitor, spouse, positive). Also a closing offer on the last turn of warm sales threads |
| `MEMBERSHIP_TOUCH` | ≈20% | Members on maintenance, renewal and plan-visit threads. Never non-members |
| `ASK_OBJECTION` | ≈8% | Sales threads with no signal yet, to learn the blocker. Almost never on relationship threads |
| `CHECK_IN` | ≈7% | Early in service threads with no estimate and no membership angle |
| `ESCALATE_TO_HUMAN` | ≈5% | Always for unhappy or high-risk customers. Increasingly as the risk score rises |
| `PARK_THREAD` | ≈4% | Mostly on the last turn, for threads that have gone cold |
| `ESTIMATE_NUDGE` | ≈2% | Rarely: a blind nudge is the weakest way to get a signal and has the highest opt-out cost |

**In short:** care for relationship customers, find the blocker for sales
customers, close when there is something to close, escalate unhappy customers,
and otherwise stay quiet.

![Action mix by situation](submission/results/figures/action_mix.png)

## 5. How the policy was evaluated

Scoring a new policy on logs from an old one is called **off-policy evaluation
(OPE)**. We used three estimators because they fail in different ways:

| Estimator | Idea | Weakness |
|---|---|---|
| **PDWIS** (per-decision weighted importance sampling) | Reweight logged episodes where the old policy happened to act like ours | Model-free but noisy: few episodes match |
| **DM** (Fitted Q-Evaluation) | Train a value model for our policy and average it over start states | Low variance, biased if the model is wrong |
| **WDR** (weighted doubly robust), the headline | Model prediction plus an importance-weighted correction for its errors | Accurate if either part is right |

**Protocol** ([report §3.1](submission/report.md#31-evaluation-protocol)):

* **4-fold cross-fitting over 29,000 episodes.** Policies train on 3 folds.
  The value model used for evaluation is trained on the held-out fold, and the
  estimators run on that fold. No policy is scored on data it was trained on.
* **A second protocol on the provided split:** train on `train_logs` only,
  score on `valid_logs` only.
* **Bootstrap 95% CIs**, and **paired** differences (same folds, same
  resamples), which give much tighter comparisons than separate scores.
* **Effective sample size** reported, so noisy importance-weighted numbers are
  visible as such.
* **Adoption rule, fixed in advance:** a change ships only if its paired WDR
  gain has a CI above zero *and* PDWIS and DM agree.

**The evaluator was checked against a value we know.** The old policy's true
return is in the logs. A value model fitted on 3 folds predicted it on the
unseen 4th fold at −12.3 vs the actual −13.6. That is a 1.3-point error,
against a 37-point gain. The estimators are also unit-tested on a synthetic
problem with a known true value ([§13](#13-engineering-and-tests)).

## 6. Results

### Overall (expected return per conversation; higher is better)

| Policy | WDR [95% CI] | PDWIS | DM | Gain vs old |
|---|---|---:|---:|---|
| always_estimate_nudge | −49.6 | −45.5 | −45.6 | −36.0 |
| behavior_cloning | −31.8 | −32.0 | −29.6 | −18.1 |
| always_check_in | −30.9 | −26.6 | −27.0 | −17.3 |
| always_escalate | −19.9 | −20.0 | −19.3 | −6.3 |
| **old policy (logged, exact)** | **−13.6** | | | 0 |
| simple_rule (provided) | −5.9 | −6.0 | −1.7 | +7.7 |
| rule_policy (ours, also the fallback) | 15.8 | 14.8 | 14.5 | +29.4 |
| FQI, model only | 22.7 | 19.2 | 21.4 | +36.4 |
| **FQI + guardrails + rules (submitted)** | **23.2 [19.9, 26.4]** | **19.1** | **21.4** | **+36.8 [+33.5, +40.0]** |

The submitted policy beats every baseline on **all three** estimators.

### Customer outcomes per conversation

![Customer outcomes, old vs submitted policy](submission/results/figures/customer_outcomes.png)

| | Old policy | **Submitted** |
|---|---:|---:|
| Opt-out | 24.6% | **2.6%** |
| Estimate sold | 5.7% | **12.4%** |
| Appointment booked | 8.1% | **12.2%** |
| Membership converted | 2.2% | 8.3% |
| Escalated | 7.5% | 5.1% |
| Proactive messages | 2.77 | 1.56 |
| Positive review (the trade-off, [§8](#8-robustness-and-trade-offs)) | 4.5% | 1.2% |

Of the old policy's 1,739 escalations that lost money (a CSR called someone who
did not need it), the submitted policy would have made **none**.

### Provided split (train → valid, data the model never saw)

Old −13.5, rule_policy 15.8, **submitted +26.2** (gain **+39.6 [+29.4, +49.8]**).
One caveat, stated in the report: on this single 5,000-episode split, PDWIS
alone rates the learned policy about level with the rule policy. WDR, DM and
the four-times-larger cross-fit put it clearly ahead.

### Slices (WDR)

| Slice | Old | rule_policy | **Submitted** |
|---|---:|---:|---:|
| track = deal | 3.8 | 38.9 | **59.7** |
| track = nurture | −14.5 | 13.2 | **19.3** |
| track = relationship | −22.6 | 4.6 | **7.5** |
| topic = open_estimate | 1.3 | 33.3 | **49.1** |
| topic = service_issue | −23.0 | 3.6 | **14.7** |
| first signal = price_objection | 3.2 | 35.6 | **56.6** |
| first signal = unhappy | −25.0 | 17.6 | 17.6 |
| estimate = high | 2.5 | 32.6 | **48.1** |

The policy is best or tied on nearly every slice. The gains are smallest on
relationship threads, where the value comes from avoiding opt-outs rather than
from sales. All slices: [report §3.3](submission/report.md#33-slices-wdr-old-policy--actual-logged-return).

## 7. What was tried and rejected

**15 variants across three pre-planned rounds were tested, and none beat the
chosen model** ([report §3.4](submission/report.md#34-model-selection-and-experiments-that-did-not-help)). Highlights:

| Variant | Paired WDR vs chosen | Lesson |
|---|---|---|
| Interaction features (signal × track …) | −9.5 [−16.7, −2.3] | More capacity, more over-fitting |
| Bagged mean of 5 models | −5.9 | No gain at 5× the cost |
| Outcome-decomposed Q ([`structured_q.py`](submission/structured_q.py)) | −7.2 | Looked like +8.4 on a small smoke test: small OPE samples mislead |
| Separate model per turn | −2.7 | Pooling across turns shares data |
| Distilled depth-6 decision tree | −4.1 | Full interpretability costs about 4 points |
| 300 boosting iterations / 12 leaves | −5.2 / −4.2 | Bigger is worse |
| Pooled-action model, monotonic constraints | −0.9 / −0.4 | Ties, with three model families converging at ≈22–23 |

Several model families land at the same value. This suggests the policy is
close to what the *visible* state allows, with the remaining gap down to the
hidden customer type. Further offline tuning would mostly fit noise, so it
stopped here.

## 8. Robustness and trade-offs

**Noisy inputs** ([report §3.5](submission/report.md#35-product-rules-and-stress-tests-resultsrobustness-resultsreward_sensitivityjson)).
The policy was re-scored after corrupting only what it *sees*. Logged actions
and rewards are unchanged, so the evaluation stays valid. DM is the stable
reading:

| Scenario | DM | Change |
|---|---:|---:|
| clean | 21.4 | — |
| score noise σ = 0.15 / 0.20 / 0.25 | 19.9 / 18.9 / 17.3 | −1.4 / −2.5 / −4.1 |
| `track_hint` 40% scrambled | 21.1 | −0.3 |
| 10% of customer signals missed | 21.1 | −0.3 |
| all combined | 19.6 | −1.8 |

Even at the heaviest noise, the policy (17.3) stays above the rule policy on
clean inputs (14.5). One honest note: an earlier run seemed to show a
significant −9.5 drop under noise. It **did not replicate**, because the
importance-weighted estimates swing with the noise draw. The report documents
this and relies on DM for the stress test.

**Different reward weights.** Re-scored without retraining, the submitted
policy ranks first when opt-outs cost 1.5× as much, when reviews are worth 3×,
when unneeded escalations cost 2×, and when sales are worth half.

**The review trade-off.** Positive reviews fall from 4.5% to 1.2%, because the
reward prices a review at +11 and an opt-out at −61. That price is a business
choice, so the policy was retrained with reviews worth 2×, 3×, 5× and 8×.
**At 3×, reviews return to the old level (4.6%) for about 1 point of return.**
The business can pick a point on the curve ([report §3.6](submission/report.md#36-the-review-trade-off-as-a-business-menu-resultsreview_tradeoffmd)).

![Review rate vs return as the review weight grows](submission/results/figures/review_tradeoff.png)

## 9. Limitations and failure modes

These are offline estimates from old logs, not a live A/B test. The main limits
([report Q4](submission/report.md#q4-limits-of-learning-from-old-logs)):

* **Counterfactuals are inferred, never observed.** Importance weights are
  unbiased but noisy. Value models are stable but can be biased.
* **Thin overlap.** The old policy rarely escalated or parked, so values for
  those actions in unusual states are extrapolations.
* **Assumptions:** the logged action probabilities are correct, the old policy
  used no hidden information, and the held-out simulator behaves like the logs.
* **The reward is the objective.** Anything it does not price, the policy will
  not protect.

**Leakage** ([report Q5](submission/report.md#q5-visible-fields-vs-leakage)): only the current observation
and the names of past actions are used. `reward`, `next_observation`, `done`,
`info`, final outcomes, hidden state and `action_prob` are never inputs. A unit
test checks this.

**The three most likely failure modes** ([report Q6](submission/report.md#q6-three-most-likely-failure-modes)):

1. **Evaluator or world shift**, for example noisier hints that send offers to
   mislabelled relationship customers.
2. **Too quiet on relationship care**, which is the review trade-off above.
3. **Wrong extrapolation in rare states**, where the max picks an action whose
   error happens to be optimistic.

A fourth was **found and fixed**: fuzz testing showed that a capitalized
`"Unhappy"` bypassed the escalation guardrail. Input normalization fixed it,
and tests now assert the *right* action for re-formatted inputs.

## 10. Rolling out to 5% of traffic

([report Q7](submission/report.md#q7-rolling-out-to-5-of-production-traffic))

* **Before:** 1–2 weeks in shadow mode (decide, don't send), with a human
  reviewing a sample of escalations and offers.
* **During:** randomize at the homeowner level against a concurrent control.
  Log decisions, Q-values, the rule that fired and propensities.
* **Monitor daily:**
  * opt-outs
  * unhappy customers not escalated (target 0)
  * escalations against CSR capacity
  * sales and bookings
  * reviews
  * fallback rate
  * input drift in the four scores and `track_hint`
* **How long until we know:** beating control is quick, about 6 treated
  threads for opt-outs and 164 for a 10-point return gain. Confirming the
  *offline forecast* takes longer: about 600 threads to catch opt-outs 2 pp
  above forecast, and about 880 for sales and bookings 4 pp below.
* **Roll back** immediately on any missed safety escalation or a fallback
  spike. Roll back after a pre-registered sequential test (O'Brien–Fleming) if
  opt-outs run 2 pp above the forecast, or if sales and bookings fall 4 pp
  below it. Triggers are set against the forecast, not just control: control
  opts out at 24.6%, so a control-only trigger would miss a policy ten times
  worse than forecast.
* **Safe exploration:** no random exploration on real customers. Randomize
  only between safe, near-tied actions, and never randomize escalation.

## 11. Repository map

```text
README.md                 this page
TASK.md                   the original assignment
ruff.toml                 lint configuration
starter/                  the provided starter code and policy checker
data/manifest.json        data description (the logs themselves are not included: size limit)
submission/
  README.md               submission-level guide, with the full results file index
  report.md               the full write-up: answers Q1–Q7
  policy.py               act(): normalize → guardrails → Q-model within product rules → fallback
  train.py                Fitted Q-Iteration; exports models/fqi_model.json
  evaluate.py             cross-fitted OPE (PDWIS, WDR, FQE), slices, train→valid hold-out
  experiments.py          every experiment round: selection, ablations, robustness, stress,
                          reward sensitivity, outcomes, evaluator check, review trade-off
  structured_q.py         outcome-decomposed Q model (evaluated, not adopted)
  make_figures.py         redraws the report figures from the archived results
  models/fqi_model.json   the trained model: 8 tree ensembles, ~0.5 MB of JSON
  results/                every table and figure in the report, as .json / .md / .log
  tests/                  34 unit tests
  requirements.txt        pinned numpy + scikit-learn (training and evaluation only)
```

## 12. Running it

```bash
# Check the submitted policy: no dependencies needed (needs the logs in data/)
python starter/check_policy.py --policy submission/policy.py

cd submission
pip install -r requirements.txt            # only for training, evaluation and the full tests
python -m unittest discover -s tests       # 34 tests, ~10 s
python train.py --include-valid            # rebuild the model, ~1 min, bit-identical
python evaluate.py                         # cross-fitted evaluation tables, ~45 min
python evaluate.py --holdout               # train_logs → valid_logs protocol, ~5 min
python experiments.py <round>              # selection | improvement | innovation | final |
                                           # robustness | stress | outcomes | rewards |
                                           # explain | calibration | tradeoff
python make_figures.py                     # report figures (needs matplotlib)
```

**Data:** the company-provided logs (`data/*.jsonl`, 111 MB) are not included:
they exceed the 20 MB upload limit and are the company's own files. Put
`train_logs.jsonl` and `valid_logs.jsonl` back in `data/` to retrain,
re-evaluate or run `starter/check_policy.py` (it reads the logs). The policy and
model need no data at all. Without the logs, the 4 tests that replay logged
observations are skipped and the other 30 run.

**Reproducibility:** all randomness is seeded. Retraining reproduces the model
file byte for byte, and the exported model matches scikit-learn to about 1e-5.
The versions are pinned (scikit-learn 1.8.0, numpy 2.4.2, Python 3.12) because
the export reads scikit-learn's internal tree arrays. Inference itself does
not use scikit-learn.

## 13. Engineering and tests

* **Inference is pure Python standard library.** The trees are exported to
  JSON and evaluated by a ~40-line tree walker. It needs no numpy or sklearn,
  works offline, and takes under 1 ms per decision.
* **It never crashes.** About 78,000 fuzzed observations (deleted fields,
  NaN/inf, wrong types, odd casing, junk history) produced zero exceptions and
  zero invalid actions. Unhappy customers were escalated in every casing.
* **The code you evaluate is the code that ships.** The offline evaluator calls
  the same `choose()` function as `act()`.
* **34 tests** in [`submission/tests/`](submission/tests/):
  * `test_policy.py`: behaviour, product rules, and malformed or re-formatted
    inputs. It runs with only the standard library.
  * `test_ope.py`: the estimators recover a **known** true value on a
    synthetic problem, and WDR stays correct with a deliberately wrong value
    model. An injected weighting bug makes these tests fail (mutation-tested).
  * `test_train.py`: FQI prefers a delayed reward over an immediate one, the
    JSON export equals scikit-learn, and no leakage fields reach the features.
  * `test_stress.py`: stress-test corruption is deterministic, earlier
    scenarios are unchanged, and an unhappy signal is never hidden.
* **Lint:** `ruff check .` at the repo root is clean.
