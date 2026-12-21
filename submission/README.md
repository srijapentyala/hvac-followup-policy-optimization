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
  README.md               this file
  report.md               strategy, evaluation, limitations, rollout plan
  policy.py               act(): guardrail + Q-model + rule fallback (stdlib only)
  train.py                Fitted Q-Iteration; exports models/fqi_model.json
  evaluate.py             cross-fitted off-policy evaluation (PDWIS, WDR, FQE)
  experiments.py          model selection + ablation rounds, business outcome rates
  structured_q.py         outcome-decomposed Q model (evaluated, not adopted)
  models/fqi_model.json   trained model (8 tree ensembles, ~0.5 MB)
  results/
    ope_results.md/.json          main comparison + slices        (evaluate.py)
    outcome_rates.json            opt-out / sales / reviews ...   (experiments.py outcomes)
    model_selection.*             hyperparameter selection        (experiments.py selection)
    improvement_experiments.*     features, bagging, trust region (experiments.py improvement)
    innovation_experiments.*      structured / pooled / monotonic (experiments.py innovation)
    final_round.*                 last turn, per-turn, trees      (experiments.py final)
    policy_explained_tree_depth4.txt  readable approximation of the policy (65% agreement)
  tests/
    test_policy.py   behaviour + robustness of act()           (stdlib only)
    test_ope.py      estimators recover a KNOWN true value; WDR stays correct with a wrong model
    test_train.py    FQI prefers a delayed reward; JSON export == sklearn; no leakage fields
  requirements.txt  pinned numpy + scikit-learn, for training / evaluation / full tests only
```

## Reproduce

From inside `submission/`, with the company's logs in `../data/`:

```bash
pip install -r requirements.txt          # only needed for train / evaluate / full tests

python -m unittest discover -s tests     # 16 tests (~10 s); test_policy runs without numpy
python train.py --include-valid          # ~1 min: rebuilds models/fqi_model.json bit-identically
python evaluate.py                       # ~15 min: cross-fitted OPE of baselines + ours -> results/
python experiments.py final              # any round: selection | improvement | innovation | final | outcomes
python experiments.py final --smoke      # 1-minute wiring check on 2k episodes
cd .. && python starter/check_policy.py --policy submission/policy.py
```

`train.py` without `--include-valid` trains on `train_logs.jsonl` only. All
randomness is seeded (`random_state=0`, fold seed 0), so reruns reproduce the
model and the tables. Training checks that the exported pure-Python model
matches sklearn (max abs diff ~1e-5), and `tests/test_train.py` guards it.

The model is produced with **scikit-learn 1.8.0 / numpy 2.4.2 / Python 3.12**
(pinned in `requirements.txt`). The JSON export reads sklearn's internal tree
arrays (`_predictors`), which is why the version is pinned. Inference does not
depend on sklearn at all. Code style: `ruff check .` at the repo root (config in `ruff.toml`).
