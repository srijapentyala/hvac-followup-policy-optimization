# HVAC Follow-up Next-Action Policy

Offline reinforcement learning for an AI follow-up assistant used by HVAC
contractors. After a technician's visit, the system decides the **next action**
for each homeowner thread: wait, check in, nudge an estimate, ask what is
blocking the decision, offer scheduling, touch a membership, park the thread, or
escalate to a human. It balances conversion against customer trust and opt-out
risk. The assignment is in [TASK.md](TASK.md).

## Result (offline, 4-fold cross-fitted over 29,000 logged episodes)

| | Old (logged) policy | **This policy** |
|---|---:|---:|
| Expected return per episode | −13.6 | **+23.2** (gain +36.8, 95% CI [+33.5, +40.0]) |
| Opt-out rate | 24.6% | **2.6%** |
| Estimates sold | 5.7% | **12.4%** |
| Appointments booked | 8.1% | **12.2%** |
| Proactive messages per thread | 2.8 | **1.6** |
| Positive reviews (the trade-off) | 4.5% | 1.2% |

It beats every baseline (always-X, the provided rule, behaviour cloning, and a
hand-written rule policy) on all three off-policy estimators. Trained on
`train_logs` only and scored on `valid_logs` only, it scores +26.2 vs −13.5
(gain +39.6 [+29.4, +49.8]). It stays ahead when 30% of `track_hint` values are
scrambled, when every score is noisier, and under four alternative reward
weightings. The evaluator was itself checked against a value we know: it
predicts the old policy's actual return within 1.3 points. These are estimates
from historical logs, not a live A/B test: see the report's limitations section.

![Expected return per conversation for every policy](submission/results/figures/policy_value.png)

## How it works

0. **Input normalization:** tolerates re-formatted observations (casing, NaN,
   numbers as strings, missing fields, action trail only in `history`).
1. **Guardrails:** an unhappy customer, or a service-risk score ≥ 0.8, always
   goes to a human.
2. **Learned long-term value:** Fitted Q-Iteration with gradient-boosted trees
   over the 4-step horizon. It credits actions whose payoff comes later (asking
   about the objection surfaces the blocker, and the offer then closes ~5× more often).
   It picks the best action among those that two product rules allow: no touch to
   an exhausted, silent homeowner, and no membership pitch to a non-member. Each
   rule was tested on its own and is value-neutral. Rules that cost value were rejected.
3. **Fallback:** a readable rule policy if the model cannot load, then `WAIT`. `act()` never raises.

Inference is pure Python standard library (the model is exported to JSON),
offline, and takes ~0.9 ms per decision.

## Where to look

| | |
|---|---|
| [submission/report.md](submission/report.md) | Strategy, evaluation, slices, limitations, leakage, failure modes, rollout plan |
| [submission/policy.py](submission/policy.py) | `act(observation, history)`: the submitted policy |
| [submission/train.py](submission/train.py) | Fitted Q-Iteration and JSON export |
| [submission/evaluate.py](submission/evaluate.py) | Cross-fitted PDWIS / doubly-robust / FQE evaluation, plus the train→valid hold-out |
| [submission/experiments.py](submission/experiments.py) | All model-selection and ablation rounds (15 variants; none beat the chosen model), rule ablations, noise stress tests, reward sensitivity |
| [submission/tests/](submission/tests/) | Policy behaviour on clean and malformed inputs, estimator correctness against known ground truth, export parity, no leakage |

## Quick start

```bash
python starter/check_policy.py --policy submission/policy.py   # no dependencies needed

cd submission
pip install -r requirements.txt            # only for training / evaluation / full tests
python -m unittest discover -s tests       # 34 tests
python train.py --include-valid            # rebuild the model (bit-identical)
python evaluate.py                         # cross-fitted evaluation tables (~45 min)
python evaluate.py --holdout               # train_logs -> valid_logs protocol
python experiments.py robustness           # rule ablations + noise stress tests
python experiments.py stress               # harsher noise on the submitted policy
python experiments.py calibration          # check the evaluator against a known value
python make_figures.py                     # report figures (needs matplotlib)
```

The company-provided logs (`data/*.jsonl`) are not redistributed. Place them in
`data/` to retrain or re-evaluate.
