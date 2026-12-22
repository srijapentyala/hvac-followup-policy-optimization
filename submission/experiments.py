"""Model-selection and ablation experiments behind report.md, Section 3.4.

Every round runs the same cross-fitted off-policy evaluation as evaluate.py
(4 folds over all 29k train+valid episodes). Rounds after selection report
PAIRED differences against the chosen policy (`fqi_reg`), with the adoption
rule fixed before running: a variant is adopted only if its paired WDR gain
has a 95% CI above zero and PDWIS and DM agree. None of the model variants
was adopted; the robustness round adopted product rules (report Section 3.5).

    python experiments.py selection     # hyperparameters, park guardrail, pessimism (~60 min)
    python experiments.py improvement   # interaction features, bagging, trust region (~25 min)
    python experiments.py innovation    # structured / pooled / monotonic Q, ensemble (~15 min)
    python experiments.py final         # exact last turn, per-turn, policy trees (~17 min)
    python experiments.py robustness    # product rules + noisy-evaluator stress tests (~60 min)
    python experiments.py stress        # harsher noise on the submitted policy + decision-change rates
    python experiments.py outcomes      # opt-out / sales / bookings / reviews per policy (~3 min)
    python experiments.py rewards       # ranking under re-weighted rewards (~3 min)
    python experiments.py explain       # action profile + readable tree of the shipped act() (~2 min)
    python experiments.py tradeoff      # retrain with reviews worth 1-8x: the business menu (~40 min)
    python experiments.py calibration   # does the value model predict the old policy's KNOWN return? (~3 min)
    python experiments.py final --smoke # 2k episodes, 2 folds: a quick wiring check only

Results are written to results/<round>.json. The archived JSON/log files in
results/ come from the original runs of these configurations (same seeds).
"""

from __future__ import annotations

import argparse
import copy
from functools import partial
import json
from pathlib import Path
import random
import sys
from typing import Callable, Dict, List, Tuple
import zlib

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
# The archived rounds ran before the product masks of policy.GUARD_RULES existed:
# they used the unhappy -> human guardrail only. Pin that so they still reproduce.
LEGACY_RULES: frozenset = frozenset()
greedy = partial(E.greedy, rules=LEGACY_RULES)
apply_guardrail = partial(E.apply_guardrail, rules=LEGACY_RULES)
fqi_builder = partial(E.fqi_builder, rules=LEGACY_RULES)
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
        base = greedy(fit_fqi(params)(logs))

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
            return apply_guardrail(chosen, obs)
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
        return lambda X, obs: apply_guardrail(tree.predict(X).argmax(axis=1), obs)
    return build


def distilled_tree(cache: FitCache, depth: int = 6) -> E.Builder:
    """Shallow tree imitating the chosen FQI policy (price of interpretability)."""
    def build(logs: T.Logs) -> E.PolicyFn:
        teacher = greedy(cache.get("reg", logs, fit_fqi(REG)))
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=100, random_state=0)
        tree.fit(logs.X, teacher(logs.X, logs.obs))
        return lambda X, obs: apply_guardrail(tree.predict(X), obs)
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
        "fqi_default": fqi_builder(DEFAULT),
        "fqi_reg": fqi_builder(REG),
        "fqi_mid": fqi_builder(MID),
        "fqi_mid_parkguard": park_when_cold(MID),
        "fqi_mid_bag3_pess": lambda lg: greedy(bagged(MID, 3, 0.7, seed=7, kappa=0.5)(lg)),
    }, None


def round_improvement(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    n_base = add_interactions(logs)   # FQE sees all columns, identically for every variant
    q = lambda fit: (lambda lg: greedy(fit(lg)))  # noqa: E731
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
        "fqi_reg": lambda lg: greedy(reg(lg)),
        "struct_q": lambda lg: greedy(struct(lg)),
        "pooled_q": lambda lg: greedy(fit_pooled(dict(REG, max_leaf_nodes=15, max_iter=300))(lg)),
        "mono_q": lambda lg: greedy(fit_monotonic(REG)(lg)),
        "ens_reg_struct": lambda lg: greedy(
            (lambda f, g: (lambda X: 0.5 * f(X) + 0.5 * g(X)))(reg(lg), struct(lg))),
    }, "fqi_reg"


def round_final(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    cache = FitCache()
    return {
        "fqi_reg": lambda lg: greedy(cache.get("reg", lg, fit_fqi(REG))),
        "last_exact": lambda lg: greedy(fit_last_turn_exact(lg)),
        "perturn": lambda lg: greedy(fit_per_turn(lg)),
        "dr_tree_d6": dr_policy_tree(cache),
        "distill_tree_d6": distilled_tree(cache),
        "reg_iter300": fqi_builder(dict(REG, max_iter=300)),
        "reg_leaf12": fqi_builder(dict(REG, max_leaf_nodes=12)),
    }, "fqi_reg"


# --------------------------------------------------------------------------
# Robustness round: product rules on top of FQI, and stress scenarios
# --------------------------------------------------------------------------

def cold_rule(o: dict) -> set:
    """Wider variant of the 'p0' rule: also block touches once ignored_count >= 2 (no signal)."""
    cold = o["user_patience"] <= 0 or o["ignored_count"] >= 2
    return set(P.TOUCH_ACTIONS) if cold and o["customer_signal"] == "none" else set()


def guarded(q_fn: QFn, rules: frozenset, extra_block: Callable[[dict], set] = None) -> E.PolicyFn:
    """policy.choose() semantics with a chosen rule subset (and an optional extra mask)."""
    base = E.greedy(q_fn, rules)
    if extra_block is None:
        return base

    def policy(X: np.ndarray, obs: List[dict]) -> np.ndarray:
        q = np.array(q_fn(X), dtype=np.float64, copy=True)
        for i, o in enumerate(obs):
            for a in P.blocked_actions(o, rules) | extra_block(o):
                q[i, T.A_IDX[a]] = -np.inf
        return E.apply_guardrail(q.argmax(axis=1), obs, rules)
    return policy


SAFETY_SIGNAL = "unhappy"


def corrupt(o: dict, hint_p: float, score_sd: float, signal_miss: float = 0.0) -> dict:
    """Noisier evaluator: track_hint re-drawn with prob hint_p, scores + N(0, score_sd),
    and (optionally) a non-safety customer signal missed with prob signal_miss.

    Seeded by (case_id, turn) so a state is corrupted the same way wherever it
    appears (as pi's input and as FQE's next state), which keeps OPE valid.
    The signal draw happens last and only when signal_miss > 0, so scenarios
    without it reproduce exactly. An unhappy signal is never hidden: escalation
    is a guardrail, and missing it is a question for the upstream classifier.
    """
    rng = random.Random(zlib.crc32(f"{o.get('case_id')}|{o.get('turn')}".encode()))
    o = dict(o)
    if rng.random() < hint_p:
        o["track_hint"] = rng.choice(["relationship", "nurture", "deal"])
    if score_sd:
        for key in P.SCORES:
            o[key] = min(1.0, max(0.0, float(o[key]) + rng.gauss(0, score_sd)))
    # short-circuit: the random draw only happens for a non-safety signal
    if (signal_miss and o.get("customer_signal") not in ("none", SAFETY_SIGNAL)
            and rng.random() < signal_miss):
        o["customer_signal"] = "none"
    return o


def noisy(pol: E.PolicyFn, hint_p: float, score_sd: float, signal_miss: float = 0.0) -> E.PolicyFn:
    def policy(X: np.ndarray, obs: List[dict]) -> np.ndarray:
        seen = [corrupt(o, hint_p, score_sd, signal_miss) for o in obs]
        return pol(np.array([P.featurize(o) for o in seen]), seen)
    return policy


NOISE_SCENARIOS = {"hint30": (0.3, 0.0), "scores15": (0.0, 0.15), "both": (0.3, 0.15)}
ALL_RULES = P.GUARD_RULES


def robustness_policies(q_fn: QFn) -> Dict[str, E.PolicyFn]:
    """Each rule alone, the adopted set, and the adopted set plus the rejected rules."""
    base = {
        "fqi_reg": guarded(q_fn, frozenset()),
        "+p0": guarded(q_fn, frozenset({"p0"})),
        "+cold": guarded(q_fn, frozenset(), cold_rule),
        "+repeat": guarded(q_fn, frozenset({"repeat"})),
        "+risk": guarded(q_fn, frozenset({"risk"})),
        "+nonmember": guarded(q_fn, frozenset({"nonmember"})),
        "guarded (submitted)": guarded(q_fn, ALL_RULES),
        "guarded+repeat": guarded(q_fn, ALL_RULES | {"repeat"}),
        "guarded+cold": guarded(q_fn, ALL_RULES, cold_rule),
        "rule_policy": E.from_act(P.rule_policy),
    }
    out = dict(base)
    for scenario, (hint_p, score_sd) in NOISE_SCENARIOS.items():
        for name in ("fqi_reg", "guarded (submitted)", "rule_policy"):
            out[f"{name}@{scenario}"] = noisy(base[name], hint_p, score_sd)
    return out


def round_robustness(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    cache = FitCache()
    names = list(robustness_policies(lambda X: np.zeros((len(X), N_ACTIONS))))
    return {name: (lambda n: lambda lg: robustness_policies(cache.get("reg", lg, fit_fqi(REG)))[n])(name)
            for name in names}, "fqi_reg"


# Harsher scenarios than the robustness round, on the submitted policy only:
# (hint_p, score_sd, signal_miss). "scores15" bridges to the robustness table.
STRESS_SCENARIOS = {
    "scores15": (0.0, 0.15, 0.0),
    "scores20": (0.0, 0.20, 0.0),
    "scores25": (0.0, 0.25, 0.0),
    "hint40": (0.4, 0.0, 0.0),
    "signals10": (0.0, 0.0, 0.1),
    "combined": (0.3, 0.15, 0.1),
}


def stress_policies(q_fn: QFn) -> Dict[str, E.PolicyFn]:
    submitted = guarded(q_fn, ALL_RULES)
    out = {"submitted": submitted, "rule_policy": E.from_act(P.rule_policy)}
    for name, args in STRESS_SCENARIOS.items():
        out[f"submitted@{name}"] = noisy(submitted, *args)
    out["rule_policy@scores20"] = noisy(out["rule_policy"], *STRESS_SCENARIOS["scores20"])
    return out


def round_stress(logs: T.Logs) -> Tuple[Dict[str, E.Builder], str]:
    cache = FitCache()
    names = list(stress_policies(lambda X: np.zeros((len(X), N_ACTIONS))))
    return {name: (lambda n: lambda lg: stress_policies(cache.get("reg", lg, fit_fqi(REG)))[n])(name)
            for name in names}, "submitted"


def decision_change_rates(logs: T.Logs) -> Dict[str, float]:
    """Share of logged states where the corrupted input changes the submitted policy's action."""
    submitted = guarded(fit_fqi(REG)(logs), ALL_RULES)
    clean = submitted(logs.X, logs.obs)
    scenarios = {**{k: (*v, 0.0) for k, v in NOISE_SCENARIOS.items()}, **STRESS_SCENARIOS}
    return {name: float((noisy(submitted, *args)(logs.X, logs.obs) != clean).mean())
            for name, args in scenarios.items()}


ROUNDS = {
    "selection": (round_selection, "model_selection"),
    "improvement": (round_improvement, "improvement_experiments"),
    "innovation": (round_innovation, "innovation_experiments"),
    "final": (round_final, "final_round"),
    "robustness": (round_robustness, "robustness"),
    "stress": (round_stress, "stress"),
}


# --------------------------------------------------------------------------
# Business outcome rates (report Section 3.2)
# --------------------------------------------------------------------------

OUTCOME_LABELS = {"opted_out": "opt-out", "sold_estimate": "sold estimate",
                  "booked_appointment": "booked appt", "membership_converted": "membership converted",
                  "positive_review": "positive review", "escalated": "escalated", "parked": "parked"}


def outcome_rates(logs: T.Logs, k: int = 4, seed: int = 0,
                  builders: Dict[str, E.Builder] = None) -> Dict[str, Dict[str, float]]:
    """Cross-fitted PDWIS estimates of per-episode outcome rates and messages sent."""
    builders = builders or {
        "simple_rule": E.fixed(E.B.simple_rule), "rule_policy": E.fixed(P.rule_policy),
        "fqi_policy": fqi_builder(REG),                  # original submission
        "fqi_guarded": E.fqi_builder(REG, ALL_RULES)}    # with product rules (submitted)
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
# Reward re-specification (report Section 3.5): PDWIS with re-weighted outcomes
# --------------------------------------------------------------------------

REWARD_VARIANTS: Dict[str, Dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    "base": {},
    "optout_x1.5": {"opted_out": lambda r: 1.5 * r},
    "review_x3": {"positive_review": lambda r: 3 * r},
    "escalate_cost_x2": {"escalated": lambda r: np.where(r < 0, 2 * r, r)},
    "sales_x0.5": {"sold_estimate": lambda r: 0.5 * r, "booked_appointment": lambda r: 0.5 * r},
}


def reward_sensitivity(logs: T.Logs, k: int = 4, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Would the ranking survive a different reward? Logged rewards are rescaled by outcome."""
    cache = FitCache()
    builders = {
        "fqi_reg": lambda lg: guarded(cache.get("reg", lg, fit_fqi(REG)), frozenset()),
        "fqi_guarded": lambda lg: guarded(cache.get("reg", lg, fit_fqi(REG)), ALL_RULES),
        "rule_policy": E.fixed(P.rule_policy),
        "simple_rule": E.fixed(E.B.simple_rule),
    }
    acc: Dict[str, Dict[str, List[float]]] = {
        n: {v: [] for v in REWARD_VARIANTS} for n in ["old_policy", *builders]}
    row_fold = E.assign_folds(logs.episode, k, seed)
    for f in range(k):
        train, test = logs.subset(row_fold != f), logs.subset(row_fold == f)
        ep = E.Episodes(test)
        pis = {n: np.asarray(b(train)(test.X, test.obs)) for n, b in builders.items()}
        for variant, spec in REWARD_VARIANTS.items():
            r = test.r.copy()
            for outcome, fn in spec.items():
                m = test.outcome == outcome
                r[m] = fn(r[m])
            ep.r = np.zeros((ep.n, E.H))
            ep.r[ep.valid] = r[ep.row[ep.valid]]
            acc["old_policy"][variant].append(float(ep.r.sum(axis=1).mean()))
            for n, pi in pis.items():
                terms = E.OPETerms(ep, pi, np.zeros((len(test), N_ACTIONS)))
                acc[n][variant].append(float(terms.estimate(np.arange(ep.n))[0]))
        print(f"  fold {f + 1}/{k} done", flush=True)
    return {n: {v: float(np.mean(x)) for v, x in d.items()} for n, d in acc.items()}


# --------------------------------------------------------------------------
# Business trade-off menu (report Section 3.6): what is a positive review worth?
# --------------------------------------------------------------------------
# The submitted policy trades reviews for fewer opt-outs and more sales because
# the given reward prices a review at about +11. That price is a business
# decision, not a fact in the data. Retrain the same policy with reviews worth
# w times more, then score every version under the ORIGINAL reward, so the
# business sees what each extra review costs in return.

REVIEW_WEIGHTS = (1, 2, 3, 5, 8)


def reweighted_fit(outcome: str, w: float, params: Dict = REG) -> Callable[[T.Logs], QFn]:
    """FQI trained with the reward of every `outcome` row multiplied by w."""
    def fit(logs: T.Logs) -> QFn:
        view = copy.copy(logs)
        view.r = np.where(logs.outcome == outcome, w * logs.r, logs.r)
        return fit_fqi(params)(view)
    return fit


def review_tradeoff(logs: T.Logs, k: int = 4, seed: int = 0) -> Dict:
    cache = FitCache()

    def builder(w: float) -> E.Builder:
        fit = reweighted_fit("positive_review", w)
        return lambda lg: guarded(cache.get(f"review{w}", lg, fit), ALL_RULES)

    builders = {f"review x{w}": builder(w) for w in REVIEW_WEIGHTS}
    ope = E.crossfit(logs, builders, k=k, seed=seed, reference="review x1")
    return {"ope": ope, "outcomes": outcome_rates(logs, k=k, seed=seed, builders=builders)}


def write_tradeoff_md(res: Dict, path: Path) -> None:
    lines = ["Review-value trade-off: the submitted policy retrained with positive reviews "
             "worth w times the given reward, every version scored under the ORIGINAL reward "
             "(4-fold cross-fit). Paired = vs the submitted policy (w = 1).", "",
             "| review weight | WDR [95% CI] | paired WDR vs w=1 [95% CI] | PDWIS | DM | "
             "positive review | opt-out | sold | booked | membership | messages |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in res["ope"]:
        if not name.startswith("review x"):
            continue
        r, o = res["ope"][name], res["outcomes"][name]
        lines.append(
            f"| {name[8:]}x | {r['WDR']:.1f} [{r['WDR_lo']:.1f}, {r['WDR_hi']:.1f}] | "
            f"{r['WDR_vs_ref']:+.1f} [{r['WDR_vs_ref_lo']:+.1f}, {r['WDR_vs_ref_hi']:+.1f}] | "
            f"{r['PDWIS']:.1f} | {r['DM']:.1f} | {o['positive review']:.1%} | {o['opt-out']:.1%} | "
            f"{o['sold estimate']:.1%} | {o['booked appt']:.1%} | "
            f"{o['membership converted']:.1%} | {o['messages/episode']:.2f} |")
    o = res["outcomes"]["old_policy"]
    lines.append(f"| old policy | {res['ope']['logged_policy']['value']:.1f} | | | | "
                 f"{o['positive review']:.1%} | {o['opt-out']:.1%} | {o['sold estimate']:.1%} | "
                 f"{o['booked appt']:.1%} | {o['membership converted']:.1%} | "
                 f"{o['messages/episode']:.2f} |")
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Evaluator check: can the value model predict a return we actually know?
# --------------------------------------------------------------------------
# The DM/WDR numbers rest on a fitted value model (FQE). The one policy whose
# true value is known is the old one: its logged returns. So fit the same
# model class on 3 folds, evaluating the old policy (backing up from the action
# it actually took next), and ask it to predict returns on the 4th fold. This is
# stricter than evaluate.py, which fits FQE on the scored fold itself.

def logged_next_action(logs: T.Logs) -> np.ndarray:
    """The action the old policy took at the next step (0 where the episode ended)."""
    same = (logs.episode[1:] == logs.episode[:-1]) & (logs.step[1:] == logs.step[:-1] + 1)
    if not same[~logs.done[:-1]].all() or not logs.done[-1]:
        raise ValueError("logs must be sorted by (episode, step) with complete episodes")
    nxt = np.zeros(len(logs), dtype=np.int64)
    nxt[:-1][same] = logs.a[1:][same]
    return nxt


def return_to_go(logs: T.Logs) -> np.ndarray:
    """Realized reward from each row to the end of its episode."""
    ep = E.Episodes(logs)
    rtg = np.cumsum(ep.r[:, ::-1], axis=1)[:, ::-1]
    out = np.empty(len(logs))
    out[ep.row[ep.valid]] = rtg[ep.valid]
    return out


def _calib_row(pred: np.ndarray, actual: np.ndarray, groups: np.ndarray,
               rng: np.random.Generator, n_boot: int) -> Dict[str, float]:
    """Mean predicted vs actual, with a 95% CI on the bias from resampling episodes."""
    bias = pred - actual
    uniq, inv = np.unique(groups, return_inverse=True)
    per_group = np.bincount(inv, weights=bias), np.bincount(inv)
    boots = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        boots.append((w * per_group[0]).sum() / max((w * per_group[1]).sum(), 1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": int(len(pred)), "predicted": float(pred.mean()), "actual": float(actual.mean()),
            "bias": float(bias.mean()), "bias_lo": float(lo), "bias_hi": float(hi)}


def evaluator_check(logs: T.Logs, k: int = 4, seed: int = 0, n_boot: int = 500) -> Dict:
    """Out-of-fold FQE of the old policy vs its realized returns: overall, calibration, slices."""
    rng = np.random.default_rng(seed)
    row_fold = E.assign_folds(logs.episode, k, seed)
    pred = np.empty(len(logs))
    for f in range(k):
        train, test_mask = logs.subset(row_fold != f), row_fold == f
        nxt = logged_next_action(train)
        models = T.fit_fqi(train, target_policy=lambda Xn, obs, nxt=nxt: nxt, verbose=False)
        test = logs.subset(test_mask)
        pred[test_mask] = T.predict_q(models, test.X)[np.arange(len(test)), test.a]
        print(f"  fold {f + 1}/{k} done", flush=True)

    actual = return_to_go(logs)
    start = logs.step == 0
    ep = logs.episode
    res: Dict = {"overall": _calib_row(pred[start], actual[start], ep[start], rng, n_boot)}
    ss_res = ((actual - pred) ** 2).sum()
    res["overall"]["r2_all_rows"] = float(1 - ss_res / ((actual - actual.mean()) ** 2).sum())

    deciles = np.quantile(pred[start], np.linspace(0, 1, 11))
    bins = np.clip(np.searchsorted(deciles, pred[start], side="right") - 1, 0, 9)
    res["by_predicted_decile"] = {
        str(b + 1): _calib_row(pred[start][bins == b], actual[start][bins == b],
                               ep[start][bins == b], rng, n_boot) for b in range(10)}
    res["by_action"] = {a: _calib_row(pred[logs.a == i], actual[logs.a == i], ep[logs.a == i],
                                      rng, n_boot) for i, a in enumerate(T.ACTIONS)}
    res["by_step"] = {str(s): _calib_row(pred[logs.step == s], actual[logs.step == s],
                                         ep[logs.step == s], rng, n_boot) for s in range(E.H)}
    first = [logs.obs[i] for i in np.flatnonzero(start)]
    for field in ("track_hint", "topic", "customer_signal", "estimate_value_bucket"):
        keys = np.array([o[field] for o in first])
        res[f"by_{field}"] = {
            str(v): _calib_row(pred[start][keys == v], actual[start][keys == v],
                               ep[start][keys == v], rng, n_boot) for v in np.unique(keys)}
    return res


def write_evaluator_check_md(res: Dict, path: Path) -> None:
    o = res["overall"]
    lines = [
        "Evaluator check: out-of-fold FQE of the old policy vs its realized returns "
        "(4-fold; fitted on 3 folds, scored on the 4th). Bias = predicted - actual, "
        "95% CI from resampling episodes.", "",
        f"Overall (episode start): predicted **{o['predicted']:.2f}**, actual "
        f"**{o['actual']:.2f}**, bias {o['bias']:+.2f} [{o['bias_lo']:+.2f}, {o['bias_hi']:+.2f}]. "
        f"R^2 of return-to-go over all rows: {o['r2_all_rows']:.3f}.", ""]
    for key, title in [("by_predicted_decile", "Calibration by predicted-value decile"),
                       ("by_action", "By logged action (all steps)"), ("by_step", "By step"),
                       ("by_track_hint", "By track_hint"), ("by_topic", "By topic"),
                       ("by_customer_signal", "By first customer_signal"),
                       ("by_estimate_value_bucket", "By estimate value")]:
        lines += [f"### {title}", "", "| group | n | predicted | actual | bias [95% CI] |",
                  "|---|---:|---:|---:|---|"]
        for g, r in res[key].items():
            lines.append(f"| {g} | {r['n']} | {r['predicted']:.2f} | {r['actual']:.2f} | "
                         f"{r['bias']:+.2f} [{r['bias_lo']:+.2f}, {r['bias_hi']:+.2f}] |")
        lines.append("")
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------
# Policy profile (report Q1): what the SHIPPED act() does on every logged state
# --------------------------------------------------------------------------

def policy_profile(logs: T.Logs, out_dir: Path, depth: int = 4) -> Dict:
    """Action mix overall and by context, plus a depth-limited tree that explains act()."""
    from sklearn.tree import export_text

    actions = np.array([P.act(dict(o), []) for o in logs.obs])
    signal_group = {"none": "none", "unhappy": "unhappy", "positive": "positive"}

    def mix(mask: np.ndarray) -> Dict[str, float]:
        n = int(mask.sum())
        return {"n": n, **{a: round(float((actions[mask] == a).mean()), 3) for a in T.ACTIONS}}

    by: Dict[str, Callable[[dict], str]] = {
        "track_hint": lambda o: o["track_hint"],
        "signal": lambda o: signal_group.get(o["customer_signal"], "objection"),
        "membership": lambda o: "member" if o["membership_status"] != "none" else "non-member",
        "estimate": lambda o: "has estimate" if o["estimate_value_bucket"] != "none" else "no estimate",
        "turn": lambda o: str(o["turn"]),
        "patience_0_silent": lambda o: str(o["user_patience"] <= 0 and o["customer_signal"] == "none"),
    }
    contexts = {name: [key(o) for o in logs.obs] for name, key in by.items()}
    profile: Dict = {"overall": mix(np.ones(len(actions), dtype=bool))}
    for name, keys in contexts.items():
        keys = np.array(keys)
        profile[name] = {k: mix(keys == k) for k in sorted(set(keys))}
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200, random_state=0).fit(logs.X, actions)
    agreement = float((tree.predict(logs.X) == actions).mean())
    profile["explainer_tree"] = {"depth": depth, "agreement": round(agreement, 3)}
    (out_dir / f"policy_explained_tree_depth{depth}.txt").write_text(
        f"Depth-{depth} decision tree imitating the submitted act() on all {len(actions)} logged states; "
        f"agreement {profile['explainer_tree']['agreement']:.1%}.\n\n"
        + export_text(tree, feature_names=FEATURES))
    return profile


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Run one experiment round (see module docstring).")
    ap.add_argument("round", choices=[*ROUNDS, "outcomes", "rewards", "explain", "calibration",
                                       "tradeoff"])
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
    elif args.round == "explain":
        results = policy_profile(logs, out_dir)
        name = "policy_profile"
    elif args.round == "rewards":
        results = reward_sensitivity(logs, k=k)
        name = "reward_sensitivity"
    elif args.round == "tradeoff":
        results = review_tradeoff(logs, k=k)
        name = "review_tradeoff"
        if not args.smoke:
            write_tradeoff_md(results, out_dir / f"{name}.md")
    elif args.round == "calibration":
        results = evaluator_check(logs, k=k)
        name = "evaluator_check"
        if not args.smoke:
            write_evaluator_check_md(results, out_dir / f"{name}.md")
    else:
        make_round, name = ROUNDS[args.round]
        builders, reference = make_round(logs)
        results = E.crossfit(logs, builders, k=k, reference=reference)
        if args.round == "stress":
            results["decision_change_rate"] = decision_change_rates(logs)
            print("decision change rate vs clean:",
                  {k_: round(v, 3) for k_, v in results["decision_change_rate"].items()})
    if args.smoke:
        print("(smoke run: results not written)")
        return
    with (out_dir / f"{name}.json").open("w") as fh:
        json.dump(results, fh, indent=1)
    print(f"Wrote {E._rel(out_dir / (name + '.json'))}")


if __name__ == "__main__":
    main()
