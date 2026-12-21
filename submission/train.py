"""Train the HVAC follow-up policy offline from logged data.

Method: Fitted Q-Iteration (FQI) with gradient-boosted trees, one regressor per
action, pooled over turns. Episodes last at most 4 decision steps, so 4 FQI
iterations give the exact finite-horizon backup (Q at turn 3 is a one-step
reward model, Q at turn 2 bootstraps from it, ...). This optimizes the
*multi-step* return, so actions with short-term cost but long-term value
(e.g. ASK_OBJECTION) are credited correctly.

Usage (from inside submission/):
    python train.py                       # trains on data/train_logs.jsonl
    python train.py --include-valid       # final model on train + valid

Writes models/fqi_model.json, which policy.py reads with pure-stdlib code.
Requires numpy + scikit-learn at TRAINING time only (see requirements.txt).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy as P  # noqa: E402  (single source of truth for features)

ACTIONS = P.ACTIONS
A_IDX = {a: i for i, a in enumerate(ACTIONS)}
DEFAULT_DATA = HERE.parent / "data"

# Hyperparameters chosen by 4-fold cross-fitted off-policy evaluation over
# train+valid (see report.md, "Model selection"). Strong regularization won:
# the max over noisy Q estimates rewards over-fitting (maximization bias), and
# small trees / large leaves / L2 shrink that bias.
Q_PARAMS = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=8,
                min_samples_leaf=100, l2_regularization=5.0, random_state=0)
N_FQI_ITERS = 4


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

class Logs:
    """Column-oriented view of logged transitions."""

    def __init__(self, rows: List[dict]):
        self.rows = rows
        self.obs = [r["observation"] for r in rows]
        # terminal rows may carry next_observation=None; their bootstrap value is
        # zeroed via `done`, so any placeholder observation works.
        self.next_obs = [r["next_observation"] or r["observation"] for r in rows]
        self.X = np.array([P.featurize(o) for o in self.obs], dtype=np.float64)
        self.Xn = np.array([P.featurize(o) for o in self.next_obs], dtype=np.float64)
        self.a = np.array([A_IDX[r["action"]] for r in rows], dtype=np.int64)
        self.p = np.array([r["action_prob"] for r in rows], dtype=np.float64)
        self.r = np.array([r["reward"] for r in rows], dtype=np.float64)
        self.done = np.array([bool(r["done"]) for r in rows])
        self.step = np.array([r["step"] for r in rows], dtype=np.int64)
        self.episode = np.array([r["episode_id"] for r in rows])
        self.outcome = np.array([r["info"]["outcome"] for r in rows])

    def __len__(self) -> int:
        return len(self.rows)

    def subset(self, mask: np.ndarray) -> Logs:
        """Row subset (use whole-episode masks to keep episodes intact)."""
        sub = Logs.__new__(Logs)
        idx = np.flatnonzero(mask)
        sub.rows = [self.rows[i] for i in idx]
        sub.obs = [self.obs[i] for i in idx]
        sub.next_obs = [self.next_obs[i] for i in idx]
        for f in ("X", "Xn", "a", "p", "r", "done", "step", "episode", "outcome"):
            setattr(sub, f, getattr(self, f)[idx])
        return sub


def load_logs(paths: Sequence[Path]) -> Logs:
    rows: List[dict] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh if line.strip())
    rows.sort(key=lambda r: (r["episode_id"], r["step"]))
    return Logs(rows)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def fit_fqi(logs: Logs, params: Dict = None, n_iters: int = N_FQI_ITERS,
            target_policy=None, verbose: bool = True):
    """Fitted Q-Iteration (target_policy=None) or Fitted Q-Evaluation.

    target_policy: optional callable(Xn, next_obs) -> action indices; if given,
    the backup uses Q(s', pi(s')) instead of max_a Q(s', a)  (=FQE).
    Returns list of per-action fitted regressors.
    """
    params = params or Q_PARAMS
    models = [None] * len(ACTIONS)
    next_q = np.zeros((len(logs), len(ACTIONS)))
    pi_next = None
    if target_policy is not None:
        pi_next = np.asarray(target_policy(logs.Xn, logs.next_obs))
    for it in range(n_iters):
        if target_policy is None:  # noqa: SIM108  (FQI: bootstrap from the best next action)
            v_next = next_q.max(axis=1)
        else:                       # FQE: bootstrap from the evaluated policy's action
            v_next = next_q[np.arange(len(logs)), pi_next]
        y = logs.r + np.where(logs.done, 0.0, v_next)
        for ai in range(len(ACTIONS)):
            m = logs.a == ai
            reg = HistGradientBoostingRegressor(**params)
            reg.fit(logs.X[m], y[m])
            models[ai] = reg
        next_q = predict_q(models, logs.Xn)
        if verbose:
            print(f"  iter {it + 1}/{n_iters}: mean target {y.mean():.3f}")
    return models


def predict_q(models, X: np.ndarray) -> np.ndarray:
    return np.column_stack([m.predict(X) for m in models])


def fit_behavior(logs: Logs) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                         max_leaf_nodes=31, random_state=0)
    clf.fit(logs.X, logs.a)
    return clf


# --------------------------------------------------------------------------
# Export sklearn HistGradientBoostingRegressor -> JSON for policy.py
# --------------------------------------------------------------------------

def export_hgb(reg: HistGradientBoostingRegressor) -> Dict:
    trees = []
    for (pred,) in reg._predictors:
        nodes = pred.nodes
        left = [int(v) if not leaf else -1 for v, leaf in zip(nodes["left"], nodes["is_leaf"])]
        right = [int(v) if not leaf else -1 for v, leaf in zip(nodes["right"], nodes["is_leaf"])]
        trees.append({
            "f": [int(v) for v in nodes["feature_idx"]],
            "t": [round(float(v), 6) for v in nodes["num_threshold"]],
            "l": left,
            "r": right,
            "v": [round(float(v), 6) for v in nodes["value"]],
        })
    base = float(np.ravel(reg._baseline_prediction)[0])
    return {"base": base, "lr": 1.0, "trees": trees}


def export_model(models, out_path: Path, meta: Dict) -> None:
    spec = {
        "meta": meta,
        "feature_names": P.feature_names(),
        "actions": ACTIONS,
        "q": {a: export_hgb(models[i]) for i, a in enumerate(ACTIONS)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, separators=(",", ":"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--include-valid", action="store_true",
                    help="train the final model on train + valid logs")
    ap.add_argument("--out", default=str(HERE / "models" / "fqi_model.json"))
    args = ap.parse_args()

    data = Path(args.data_dir)
    paths = [data / "train_logs.jsonl"]
    if args.include_valid:
        paths.append(data / "valid_logs.jsonl")
    print(f"Loading {[p.name for p in paths]} ...")
    logs = load_logs(paths)
    print(f"  {len(logs)} transitions")
    print("Fitting FQI ...")
    models = fit_fqi(logs)
    export_model(models, Path(args.out), meta={
        "method": "fitted_q_iteration", "iterations": N_FQI_ITERS,
        "params": Q_PARAMS, "train_files": [p.name for p in paths],
        "n_transitions": len(logs),
    })
    # verify the pure-python port matches sklearn
    P._MODEL_LOADED = False
    P.MODEL_PATH = Path(args.out)
    q_sk = predict_q(models, logs.X[:500])
    q_py = np.array([[P.q_values(o)[a] for a in ACTIONS] for o in logs.obs[:500]])
    print(f"Export check: max |sklearn - python| = {np.abs(q_sk - q_py).max():.2e}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
