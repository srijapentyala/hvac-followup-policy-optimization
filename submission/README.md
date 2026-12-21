# HVAC Follow-up Next-Action Policy — Submission

`policy.py` exposes `act(observation, history) -> action`. Inference is **pure
Python standard library**: no numpy, no sklearn, no network, ~0.7 ms per call.

Full write-up: **[report.md](report.md)**. Offline evaluation tables: [results/ope_results.md](results/ope_results.md).

## How the policy decides

1. **Guardrail.** `customer_signal == "unhappy"` always goes to `ESCALATE_TO_HUMAN`.
2. **Learned long-term value.** Otherwise the policy picks the action that
   maximizes Q(s, a), the expected *remaining episode return* learned by Fitted
   Q-Iteration (gradient-boosted trees, one per action). The model is stored in
   `models/fqi_model.json` and evaluated with a small tree walker in `policy.py`.
3. **Fallback.** If the model file is missing or anything throws, the policy uses
   `rule_policy()`, a hand-written policy that encodes the same product logic
   (and itself scores well above the baselines). If that ever fails, it returns `WAIT`.

Only fields of the current `observation` are used, including
`previous_actions`. `history` is accepted but not needed.

## Layout

```text
submission/
  README.md                 this file
  report.md                 strategy, evaluation, limitations, rollout plan
  policy.py                 act(): guardrail + Q-model + rule fallback (stdlib only)
  train.py                  Fitted Q-Iteration; exports models/fqi_model.json
  evaluate.py               cross-fitted off-policy evaluation of all policies
  models/fqi_model.json     trained model (8 tree ensembles, ~0.5 MB)
  results/                  evaluation outputs:
    ope_results.md/.json      main cross-fitted comparison + slices (from evaluate.py)
    outcome_rates.*           opt-out / sales / bookings / reviews per policy
    model_selection.*         hyperparameter selection run (script, log, json)
    improvement_experiments.* variants tried after selection (none adopted)
    innovation_experiments.*  structured / pooled / monotonic / ensemble Q (none adopted)
    final_round.*             exact last turn, per-turn, policy trees, hparams (none adopted)
    policy_explained_tree_depth4.txt  readable approximation of the policy (65% agreement)
  tests/test_policy.py      behavioural + robustness tests (stdlib unittest)
  requirements.txt          numpy + scikit-learn, for training/evaluation only
```

## Reproduce

From inside `submission/`, with the repo's `data/` directory one level up:

```bash
pip install -r requirements.txt          # only needed for train/evaluate

python train.py --include-valid          # ~1 min: rebuilds models/fqi_model.json
                                         #   on train+valid logs (the submitted model)
python evaluate.py                       # ~15-30 min: 4-fold cross-fitted OPE of
                                         #   baselines and our policies -> results/
python -m unittest discover -s tests     # behavioural tests
cd .. && python starter/check_policy.py --policy submission/policy.py
```

`train.py` without `--include-valid` trains on `train_logs.jsonl` only. All
randomness is seeded (`random_state=0`, fold seed 0), so reruns reproduce the
model and the tables. Training checks that the exported pure-Python model
matches sklearn's predictions (max abs diff ~1e-5).

The model is produced with **scikit-learn 1.8.0 / numpy 2.4.2 / Python 3.12**.
The JSON export reads sklearn's internal tree arrays (`_predictors`), so use a
recent sklearn to retrain. Inference does not depend on sklearn at all.
