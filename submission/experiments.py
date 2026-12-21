"""Model-selection and ablation experiments behind report.md, Section 3.4.

Every round runs the same cross-fitted off-policy evaluation as evaluate.py
(4 folds over all 29k train+valid episodes). Rounds after selection report
PAIRED differences against the chosen policy (`fqi_reg`), with the adoption
rule fixed before running: a variant is adopted only if its paired WDR gain
has a 95% CI above zero and PDWIS and DM agree. None was adopted.

    python experiments.py selection     # hyperparameters, park guardrail, pessimism (~60 min)
    python experiments.py improvement   # interaction features, bagging, trust region (~25 min)
    python experiments.py innovation    # structured / pooled / monotonic Q, ensemble (~15 min)
    python experiments.py final         # exact last turn, per-turn, policy trees (~17 min)
    python experiments.py outcomes      # opt-out / sales / bookings / reviews per policy (~3 min)
    python experiments.py final --smoke # 2k episodes, 2 folds: a quick wiring check only

Results are written to results/<round>.json. The archived JSON/log files in
results/ come from the original runs of these configurations (same seeds).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402
import policy as P  # noqa: E402
from structured_q import StructuredQ  # noqa: E402
import train as T  # noqa: E402

N_ACTIONS = len(T.ACTIONS)
QFn = Callable[[np.ndarray], np.ndarray]            # X -> Q matrix (n x A)
TOUCH_ACTIONS = [T.A_IDX[a] for a in
                 ("CHECK_IN", "ESTIMATE_NUDGE", "ASK_OBJECTION", "OFFER_SCHEDULING", "MEMBERSHIP_TOUCH")]
FEATURES = P.feature_names()

# Hyperparameter settings compared in the selection round.
DEFAULT = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
               l2_regularization=1.0, random_state=0)
MID = dict(DEFAULT, max_iter=400, min_samples_leaf=80)
REG = dict(T.Q_PARAMS)                               # chosen: 8 leaves, >=100 per leaf, L2 = 5
XREG = dict(REG, max_iter=300, max_leaf_nodes=6, min_samples_leaf=200, l2_regularization=10.0)
OUTCOME_CLF = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=100,
                   l2_regularization=5.0, random_state=0)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------

class FitCache:
    """Reuse a fitted model across variants trained on the same fold."""

    def __init__(self) -> None:
        self._store: Dict[Tuple, QFn] = {}

    def get(self, key: str, logs: T.Logs, fit: Callable[[T.Logs], QFn]) -> QFn:
        k = (key, len(logs), logs.episode[0], logs.episode[-1])
        if k not in self._store:
            self._store[k] = fit(logs)
        return self._store[k]


def fit_fqi(params: Dict, n_cols: int = None) -> Callable[[T.Logs], QFn]:
    """Standard per-action FQI, optionally on the first n_cols feature columns."""
    def fit(logs: T.Logs) -> QFn:
        models = T.fit_fqi(with_columns(logs, n_cols), params=params, verbose=False)
        return lambda X: T.predict_q(models, X[:, :n_cols] if n_cols else X)
    return fit


def with_columns(logs: T.Logs, n_cols: int = None) -> T.Logs:
    if n_cols is None:
        return logs
    view = copy.copy(logs)
    view.X, view.Xn = logs.X[:, :n_cols], logs.Xn[:, :n_cols]
    return view


def subsample_episodes(logs: T.Logs, frac: float, rng: np.random.Generator) -> T.Logs:
    episodes = np.unique(logs.episode)
    keep = rng.choice(episodes, int(frac * len(episodes)), replace=False)
    return logs.subset(np.isin(logs.episode, keep))


def predict_or_floor(models: List, X: np.ndarray) -> np.ndarray:
    """Q matrix from per-action models; actions without a model are never chosen."""
    return np.column_stack([m.predict(X) if m is not None else np.full(len(X), -1e9) for m in models])


def fit_if_enough(X: np.ndarray, y: np.ndarray, params: Dict = REG, min_rows: int = 50):
    return HistGradientBoostingRegressor(**params).fit(X, y) if len(y) >= min_rows else None


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------

def park_when_cold(params: Dict) -> E.Builder:
    """FQI, but force PARK_THREAD once a thread is cold (ignored >= 2 or no patience)."""
    def build(logs: T.Logs) -> E.PolicyFn:
        base = E.greedy(fit_fqi(params)(logs))

        def policy(X: np.ndarray, obs: List[dict]) -> np.ndarray:
            actions = base(X, obs)
            for i, o in enumerate(obs):
                cold = o["ignored_count"] >= 2 or o["user_patience"] <= 0
                if o["customer_signal"] != "unhappy" and cold:
                    actions[i] = T.A_IDX["PARK_THREAD"]
            return actions
        return policy
    return build


def bagged(params: Dict, n_bags: int, frac: float, seed: int, kappa: float = 0.0,
           n_cols: int = None, vary_seed: bool = False) -> Callable[[T.Logs], QFn]:
    """Episode-bootstrap ensemble of FQIs; score = mean - kappa * std (kappa>0: pessimism)."""
    def fit(logs: T.Logs) -> QFn:
        rng = np.random.default_rng(seed)
        fits = [fit_fqi(dict(params, random_state=b) if vary_seed else params, n_cols)(
                    subsample_episodes(logs, frac, rng)) for b in range(n_bags)]

        def q(X: np.ndarray) -> np.ndarray:
            qs = np.stack([f(X) for f in fits])
            return qs.mean(axis=0) - kappa * qs.std(axis=0)
        return q
    return fit


def trust_region(q_fit: Callable[[T.Logs], QFn], margin: float) -> E.Builder:
    """Follow rule_policy unless Q says another action is better by > margin."""
    def build(logs: T.Logs) -> E.PolicyFn:
        q_fn = q_fit(logs)

        def policy(X: np.ndarray, obs: List[dict]) -> np.ndarray:
            q = q_fn(X)
            best = q.argmax(axis=1)
            rule = np.array([T.A_IDX[P.rule_policy(o)] for o in obs])
            rows = np.arange(len(q))
            chosen = np.where(q[rows, best] - q[rows, rule] > margin, best, rule)
            return E.apply_guardrail(chosen, obs)
        return policy
    return build


def fit_pooled(params: Dict) -> Callable[[T.Logs], QFn]:
    """One regressor for all actions, with the action one-hot as extra features."""
    def fit(logs: T.Logs) -> QFn:
        eye = np.eye(N_ACTIONS)

        def augment(X: np.ndarray, a: int) -> np.ndarray:
            return np.hstack([X, np.repeat(eye[[a]], len(X), axis=0)])

        X_aug = np.hstack([logs.X, eye[logs.a]])
        v_next = np.zeros(len(logs))
        model = None
        for _ in range(T.N_FQI_ITERS):
            target = logs.r + np.where(logs.done, 0.0, v_next)
            model = HistGradientBoostingRegressor(**params).fit(X_aug, target)
            v_next = np.max([model.predict(augment(logs.Xn, a)) for a in range(N_ACTIONS)], axis=0)
        return lambda X: np.column_stack([model.predict(augment(X, a)) for a in range(N_ACTIONS)])
    return fit


def fit_monotonic(params: Dict) -> Callable[[T.Logs], QFn]:
    """Per-action FQI where touch actions' value must fall with ignored_count and rise with patience."""
    ignored, patience = FEATURES.index("ignored_count"), FEATURES.index("user_patience")

    def fit(logs: T.Logs) -> QFn:
        models: List = [None] * N_ACTIONS
        next_q = np.zeros((len(logs), N_ACTIONS))
        for _ in range(T.N_FQI_ITERS):
            target = logs.r + np.where(logs.done, 0.0, next_q.max(axis=1))
            for a in range(N_ACTIONS):
                cst = np.zeros(logs.X.shape[1], dtype=int)
                if a in TOUCH_ACTIONS:
                    cst[ignored], cst[patience] = -1, 1
                rows = logs.a == a
                models[a] = HistGradientBoostingRegressor(**params, monotonic_cst=cst).fit(
                    logs.X[rows], target[rows])
            next_q = T.predict_q(models, logs.Xn)
        return lambda X: T.predict_q(models, X)
    return fit


def fit_structured(logs: T.Logs) -> QFn:
    return StructuredQ(N_ACTIONS, REG, OUTCOME_CLF).fit(logs).predict_q


def fit_last_turn_exact(logs: T.Logs) -> QFn:
    """Dedicated one-step reward model for turn 3; earlier turns bootstrap from it."""
    turn = FEATURES.index("turn")
    last = logs.X[:, turn] == 3
    last_models = [fit_if_enough(logs.X[last & (logs.a == a)], logs.r[last & (logs.a == a)])
                   for a in range(N_ACTIONS)]
    next_last = logs.Xn[:, turn] == 3
    v_next = np.zeros(len(logs))
    v_next[next_last] = predict_or_floor(last_models, logs.Xn[next_last]).max(axis=1)
    early_models: List = [None] * N_ACTIONS
    for _ in range(3):
        target = logs.r + np.where(logs.done, 0.0, v_next)
        early_models = [fit_if_enough(logs.X[~last & (logs.a == a)], target[~last & (logs.a == a)])
                        for a in range(N_ACTIONS)]
        v_next[~next_last] = predict_or_floor(early_models, logs.Xn[~next_last]).max(axis=1)

    def q(X: np.ndarray) -> np.ndarray:
        out = predict_or_floor(early_models, X)
        rows = X[:, turn] == 3
        if rows.any():
            out[rows] = predict_or_floor(last_models, X[rows])
        return out
    return q


def fit_per_turn(logs: T.Logs) -> QFn:
    """Exact backward induction: separate models per turn, t = 3, 2, 1, 0."""
    turn = FEATURES.index("turn")
    models: Dict[int, List] = {}
    v_next = np.zeros(len(logs))
    for t in (3, 2, 1, 0):
        nxt = (logs.Xn[:, turn] == t + 1) & ~logs.done
        if t < 3 and nxt.any():
            v_next[nxt] = predict_or_floor(models[t + 1], logs.Xn[nxt]).max(axis=1)
        target = logs.r + np.where(logs.done, 0.0, v_next)
        rows_t = logs.X[:, turn] == t
        models[t] = [fit_if_enough(logs.X[rows_t & (logs.a == a)], target[rows_t & (logs.a == a)])
                     for a in range(N_ACTIONS)]

    def q(X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), N_ACTIONS))
        for t in range(4):
            rows = X[:, turn] == t
            if rows.any():
                out[rows] = predict_or_floor(models[t], X[rows])
        return out
    return q


def dr_policy_tree(cache: FitCache, depth: int = 6) -> E.Builder:
    """Shallow tree fit to doubly-robust per-action scores (direct policy learning)."""
    def build(logs: T.Logs) -> E.PolicyFn:
        q_fn = cache.get("reg", logs, fit_fqi(REG))
        q = q_fn(logs.X)
        v_next = np.where(logs.done, 0.0, q_fn(logs.Xn).max(axis=1))
        rows = np.arange(len(logs))
        scores = q.copy()
        weight = np.minimum(1.0 / logs.p, 20.0)          # clipped importance weight
        scores[rows, logs.a] += weight * (logs.r + v_next - q[rows, logs.a])
        tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=200, random_state=0)
        tree.fit(logs.X, scores)
        return lambda X, obs: E.apply_guardrail(tree.predict(X).argmax(axis=1), obs)
    return build


def distilled_tree(cache: FitCache, depth: int = 6) -> E.Builder:
    """Shallow tree imitating the chosen FQI policy (price of interpretability)."""
    def build(logs: T.Logs) -> E.PolicyFn:
        teacher = E.greedy(cache.get("reg", logs, fit_fqi(REG)))
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=100, random_state=0)
        tree.fit(logs.X, teacher(logs.X, logs.obs))
        return lambda X, obs: E.apply_guardrail(tree.predict(X), obs)
    return build


# --------------------------------------------------------------------------
# Interaction features (improvement round)
# --------------------------------------------------------------------------

def interaction_features(o: dict) -> List[float]:
    """Signal x track, signal x estimate value and a few derived counters."""
    signal, track = o.get("customer_signal"), o.get("track_hint")
    value = {"none": 0, "low": 1, "medium": 2, "high": 3}.get(o.get("estimate_value_bucket"), 0)
    objection = 1.0 if signal in P.OBJECTION_SIGNALS else 0.0
    positive = 1.0 if signal == "positive" else 0.0
    rel = o.get("relationship_score", 0)
    feats: List[float] = []
    for t in ("deal", "nurture", "relationship"):
        is_t = 1.0 if track == t else 0.0
        feats += [objection * is_t, positive * is_t, value * is_t]
    feats += [objection * value, positive * value, objection * rel, objection * (1 - rel),
              3 - o.get("turn", 0), o.get("user_patience", 0) - o.get("ignored_count", 0),
              1.0 if o.get("membership_status") in ("expiring", "lapsed") else 0.0]
    return feats


def add_interactions(logs: T.Logs) -> int:
    """Append interaction columns in place; returns the number of BASE columns."""
    n_base = logs.X.shape[1]
    logs.X = np.hstack([logs.X, np.array([interaction_features(o) for o in logs.obs])])
    logs.Xn = np.hstack([logs.Xn, np.array([interaction_features(o) for o in logs.next_obs])])
    return n_base


# --------------------------------------------------------------------------
# Rounds
# --------------------------------------------------------------------------

def round_selection(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    return {
        "simple_rule": E.fixed(E.B.simple_rule),
        "rule_policy": E.fixed(P.rule_policy),
        "fqi_default": E.fqi_builder(DEFAULT),
        "fqi_reg": E.fqi_builder(REG),
        "fqi_mid": E.fqi_builder(MID),
        "fqi_mid_parkguard": park_when_cold(MID),
        "fqi_mid_bag3_pess": lambda lg: E.greedy(bagged(MID, 3, 0.7, seed=7, kappa=0.5)(lg)),
    }, None


def round_improvement(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    n_base = add_interactions(logs)   # FQE sees all columns, identically for every variant
    q = lambda fit: (lambda lg: E.greedy(fit(lg)))  # noqa: E731
    return {
        "fqi_reg": q(fit_fqi(REG, n_base)),
        "fqi_xreg": q(fit_fqi(XREG, n_base)),
        "fqi_reg_inter": q(fit_fqi(REG)),
        "fqi_xreg_inter": q(fit_fqi(XREG)),
        "fqi_reg_bag5": q(bagged(REG, 5, 0.8, seed=11, n_cols=n_base, vary_seed=True)),
        "fqi_reg_trust3": trust_region(fit_fqi(REG, n_base), margin=3.0),
    }, "fqi_reg"


def round_innovation(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    cache = FitCache()
    reg = lambda lg: cache.get("reg", lg, fit_fqi(REG))  # noqa: E731
    struct = lambda lg: cache.get("struct", lg, fit_structured)  # noqa: E731
    return {
        "fqi_reg": lambda lg: E.greedy(reg(lg)),
        "struct_q": lambda lg: E.greedy(struct(lg)),
        "pooled_q": lambda lg: E.greedy(fit_pooled(dict(REG, max_leaf_nodes=15, max_iter=300))(lg)),
        "mono_q": lambda lg: E.greedy(fit_monotonic(REG)(lg)),
        "ens_reg_struct": lambda lg: E.greedy(
            (lambda f, g: (lambda X: 0.5 * f(X) + 0.5 * g(X)))(reg(lg), struct(lg))),
    }, "fqi_reg"


def round_final(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    cache = FitCache()
    return {
        "fqi_reg": lambda lg: E.greedy(cache.get("reg", lg, fit_fqi(REG))),
        "last_exact": lambda lg: E.greedy(fit_last_turn_exact(lg)),
        "perturn": lambda lg: E.greedy(fit_per_turn(lg)),
        "dr_tree_d6": dr_policy_tree(cache),
        "distill_tree_d6": distilled_tree(cache),
        "reg_iter300": E.fqi_builder(dict(REG, max_iter=300)),
        "reg_leaf12": E.fqi_builder(dict(REG, max_leaf_nodes=12)),
    }, "fqi_reg"


ROUNDS = {
    "selection": (round_selection, "model_selection"),
    "improvement": (round_improvement, "improvement_experiments"),
    "innovation": (round_innovation, "innovation_experiments"),
    "final": (round_final, "final_round"),
}


# --------------------------------------------------------------------------
# Business outcome rates (report Section 3.2)
# --------------------------------------------------------------------------

OUTCOME_LABELS = {"opted_out": "opt-out", "sold_estimate": "sold estimate",
                  "booked_appointment": "booked appt", "membership_converted": "membership converted",
                  "positive_review": "positive review", "escalated": "escalated", "parked": "parked"}


def outcome_rates(logs: T.Logs, k: int = 4, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Cross-fitted PDWIS estimates of per-episode outcome rates and messages sent."""
    builders = {"simple_rule": E.fixed(E.B.simple_rule), "rule_policy": E.fixed(P.rule_policy),
                "fqi_policy": E.fqi_builder(REG)}
    keys = list(OUTCOME_LABELS.values()) + ["messages/episode", "return"]
    acc = {name: {key: [] for key in keys} for name in ["old_policy", *builders]}
    row_fold = E.assign_folds(logs.episode, k, seed)
    for f in range(k):
        train, test = logs.subset(row_fold != f), logs.subset(row_fold == f)
        ep = E.Episodes(test)
        rows = ep.row[ep.valid]
        indicators = {}
        for outcome, label in OUTCOME_LABELS.items():
            indicators[label] = np.zeros((ep.n, E.H))
            indicators[label][ep.valid] = test.outcome[rows] == outcome
        logged_touch = np.zeros((ep.n, E.H))
        logged_touch[ep.valid] = np.isin(test.a[rows], TOUCH_ACTIONS)
        for label in OUTCOME_LABELS.values():
            acc["old_policy"][label].append(indicators[label].sum(axis=1).mean())
        acc["old_policy"]["messages/episode"].append(logged_touch.sum(axis=1).mean())
        acc["old_policy"]["return"].append(ep.returns.mean())
        for name, build in builders.items():
            pi = np.asarray(build(train)(test.X, test.obs))
            terms = E.OPETerms(ep, pi, np.zeros((len(test), N_ACTIONS)))
            wn = terms.w / terms.w.sum(axis=0, keepdims=True)
            for label in OUTCOME_LABELS.values():
                acc[name][label].append((wn * indicators[label]).sum())
            # a message is sent at step t if pi's own action is a touch; weight = P(reach t)
            wp = terms.w_prev / terms.w_prev.sum(axis=0, keepdims=True)
            pi_touch = np.zeros((ep.n, E.H))
            pi_touch[ep.valid] = np.isin(pi[rows], TOUCH_ACTIONS)
            acc[name]["messages/episode"].append((wp * pi_touch).sum())
            acc[name]["return"].append((wn * ep.r).sum())
        print(f"  fold {f + 1}/{k} done", flush=True)
    return {name: {key: float(np.mean(v)) for key, v in metrics.items()} for name, metrics in acc.items()}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Run one experiment round (see module docstring).")
    ap.add_argument("round", choices=[*ROUNDS, "outcomes"])
    ap.add_argument("--smoke", action="store_true", help="2k episodes, 2 folds: wiring check only")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    logs = E.load_all_logs()
    k = 4
    if args.smoke:
        logs = logs.subset(np.isin(logs.episode, np.unique(logs.episode)[:2000]))
        k = 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.round == "outcomes":
        results = outcome_rates(logs, k=k)
        name = "outcome_rates"
    else:
        make_round, name = ROUNDS[args.round]
        builders, reference = make_round(logs)
        results = E.crossfit(logs, builders, k=k, reference=reference)
    if args.smoke:
        print("(smoke run: results not written)")
        return
    with (out_dir / f"{name}.json").open("w") as fh:
        json.dump(results, fh, indent=1)
    print(f"Wrote {out_dir / (name + '.json')}")


if __name__ == "__main__":
    main()
