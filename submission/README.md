# HVAC Follow-up Next-Action Policy — Submission

`policy.py` exposes `act(observation, history) -> action`. Inference is **pure
Python standard library**: no numpy, no sklearn, no network, ~0.9 ms per call.

Full write-up: **[report.md](report.md)**. Offline evaluation tables: [results/ope_results.md](results/ope_results.md).

## How the policy decides

0. **Normalize the input.** Casing and whitespace (`"Unhappy"`), NaN/inf, numbers
   and booleans sent as strings, and a missing `previous_actions` (rebuilt from
   `history`) are all handled. On well-formed observations this is an exact identity.
1. **Guardrails.** An unhappy customer, or `service_risk_score >= 0.8`, goes to
   `ESCALATE_TO_HUMAN`.
2. **Learned long-term value, within product rules.** Otherwise the policy picks
   the action that maximizes Q(s, a), the expected *remaining episode return*
   learned by Fitted Q-Iteration (gradient-boosted trees, one per action), among
   the actions the product rules allow: no proactive touch when the homeowner's
   patience is exhausted and they have said nothing, and no membership touch to a
   non-member. Each rule was kept only because cross-fitted off-policy evaluation
   showed it does not cost value (report Section 3.5); two other plausible rules
   were tested and rejected.
3. **Fallback.** If the model file is missing or anything throws, the policy uses
   `rule_policy()`, a hand-written policy that encodes the same product logic
   (and itself scores well above the baselines). If that ever fails, it returns `WAIT`.

Only fields visible at decision time are used: the current `observation`
(including `previous_actions`), and `history` only for its action names.

## Layout

```text
submission/
  README.md               this file
  report.md               strategy, evaluation, limitations, rollout plan
  policy.py               act(): normalize -> guardrails -> Q-model within product rules -> fallback
  train.py                Fitted Q-Iteration; exports models/fqi_model.json
  evaluate.py             cross-fitted off-policy evaluation (PDWIS, WDR, FQE)
  experiments.py          model selection, ablations, robustness, outcome rates, policy profile,
                          evaluator check, review-value trade-off
  make_figures.py         redraws results/figures/*.png from the archived JSON (needs matplotlib)
  structured_q.py         outcome-decomposed Q model (evaluated, not adopted)
  models/fqi_model.json   trained model (8 tree ensembles, ~0.5 MB)
  results/
    ope_results.md/.json          main comparison + slices        (evaluate.py)
    holdout_valid.md/.json        same, on the provided split: train_logs -> valid_logs (evaluate.py --holdout)
    robustness.json               product rules, noisy-evaluator stress tests (experiments.py robustness)
    stress.json                   harsher noise on the submitted policy, decision changes (experiments.py stress)
    reward_sensitivity.json       ranking under re-weighted rewards (experiments.py rewards)
    outcome_rates.json            opt-out / sales / reviews ...   (experiments.py outcomes)
    policy_profile.json           action mix of the shipped act() by context (experiments.py explain)
    evaluator_check.md/.json      FQE predicts the old policy's KNOWN return out of fold (experiments.py calibration)
    review_tradeoff.md/.json      policy retrained with reviews worth 1-8x: the business menu (experiments.py tradeoff)
    figures/*.png                 report figures                  (make_figures.py)
    model_selection.*             hyperparameter selection        (experiments.py selection)
    improvement_experiments.*     features, bagging, trust region (experiments.py improvement)
    innovation_experiments.*      structured / pooled / monotonic (experiments.py innovation)
    final_round.*                 last turn, per-turn, trees      (experiments.py final)
    policy_explained_tree_depth4.txt  readable approximation of the policy (experiments.py explain)
  tests/
    test_policy.py   behaviour, product rules, malformed / re-formatted inputs  (stdlib only)
    test_ope.py      estimators recover a KNOWN true value; WDR stays correct with a wrong model;
                     evaluator-check helpers
    test_train.py    FQI prefers a delayed reward; JSON export == sklearn; no leakage fields
    test_stress.py   stress-test corruption: deterministic, old scenarios unchanged, unhappy never hidden
  requirements.txt  pinned numpy + scikit-learn, for training / evaluation / full tests only
```

## Reproduce

From inside `submission/`, with the company's logs in `../data/`. The logs
(111 MB) are not included in this package because of the upload size limit. Without them,
the policy and model still work, and the 4 tests that replay logged observations are skipped.

```bash
pip install -r requirements.txt          # only needed for train / evaluate / full tests

python -m unittest discover -s tests     # 35 tests (~15 s); test_policy runs without numpy
python train.py --include-valid          # ~1 min: rebuilds models/fqi_model.json bit-identically
python evaluate.py                       # ~45 min: cross-fitted OPE of baselines + ours -> results/
python evaluate.py --holdout             # ~5 min: the provided split, train_logs -> valid_logs
python experiments.py robustness         # any round: selection | improvement | innovation | final |
                                         #   robustness | stress | outcomes | rewards | explain |
                                         #   calibration | tradeoff
python make_figures.py                   # redraw the report figures (pip install matplotlib)
python experiments.py final --smoke      # quick wiring check on 2k episodes (numbers too noisy to use)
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
