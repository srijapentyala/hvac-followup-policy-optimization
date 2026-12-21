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
| Expected return per episode | −13.6 | **+22.7** (gain +36.4, 95% CI [+33.2, +39.5]) |
| Opt-out rate | 24.6% | **2.6%** |
| Estimates sold | 5.7% | **12.4%** |
| Appointments booked | 8.1% | **12.2%** |
| Proactive messages per thread | 2.8 | **1.6** |
| Positive reviews (the trade-off) | 4.5% | 1.2% |

It beats every baseline (always-X, the provided rule, behaviour cloning, and a
hand-written rule policy) on all three off-policy estimators. These are
estimates from historical logs, not a live A/B test: see the report's
limitations section.

## How it works

1. **Guardrail:** an unhappy customer always goes to a human.
2. **Learned long-term value:** Fitted Q-Iteration with gradient-boosted trees
   over the 4-step horizon. It credits actions whose payoff comes later (asking
   about the objection surfaces the blocker, and the offer then closes ~5× more often).
3. **Fallback:** a readable rule policy if the model cannot load.

Inference is pure Python standard library (the model is exported to JSON),
offline, and takes ~0.7 ms per decision.

## Where to look

| | |
|---|---|
| [submission/report.md](submission/report.md) | Strategy, evaluation, slices, limitations, leakage, failure modes, rollout plan |
| [submission/policy.py](submission/policy.py) | `act(observation, history)`: the submitted policy |
| [submission/train.py](submission/train.py) | Fitted Q-Iteration and JSON export |
| [submission/evaluate.py](submission/evaluate.py) | Cross-fitted PDWIS / doubly-robust / FQE evaluation |
| [submission/experiments.py](submission/experiments.py) | All model-selection and ablation rounds (15 variants; none beat the chosen model) |
| [submission/tests/](submission/tests/) | Policy behaviour, estimator correctness against known ground truth, export parity, no leakage |

## Quick start

```bash
python starter/check_policy.py --policy submission/policy.py   # no dependencies needed

cd submission
pip install -r requirements.txt            # only for training / evaluation / full tests
python -m unittest discover -s tests       # 16 tests
python train.py --include-valid            # rebuild the model (bit-identical)
python evaluate.py                         # reproduce the evaluation tables (~15 min)
```

The company-provided logs (`data/*.jsonl`) are not redistributed. Place them in
`data/` to retrain or re-evaluate.
