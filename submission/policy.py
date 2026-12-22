"""HVAC follow-up next-action policy.

Pure standard library (no numpy / sklearn needed at inference time).

Decision logic of act():
  0. Normalize the observation: tolerate casing, NaN/inf, string numbers and
     booleans, and rebuild the action trail from `history` if the observation
     lacks it. This is an identity on the logged data.
  1. Guardrails: an unhappy customer, or service_risk_score >= 0.8, goes to a human.
  2. Otherwise pick the action with the highest estimated long-term value
     Q(s, a) (Fitted Q-Iteration with gradient-boosted trees, see train.py),
     among the actions the product rules allow (`blocked_actions`).
  3. If the model file is missing or fails to load, use the hand-written
     `rule_policy`; if even that fails, WAIT.

Only fields visible at decision time are used: the current `observation`
(including `previous_actions`), and `history` only for its action names.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set

ACTIONS = [
    "WAIT",
    "CHECK_IN",
    "ESTIMATE_NUDGE",
    "ASK_OBJECTION",
    "OFFER_SCHEDULING",
    "MEMBERSHIP_TOUCH",
    "PARK_THREAD",
    "ESCALATE_TO_HUMAN",
]

OBJECTION_SIGNALS = ("price_objection", "competitor", "ask_spouse", "timing_delay")

# --------------------------------------------------------------------------
# Observation schema (shared with train.py / evaluate.py -- single source)
# --------------------------------------------------------------------------

CATEGORICAL = {
    "topic": [
        "open_estimate", "maintenance_checkin", "membership_renewal", "plan_visit",
        "aging_equipment", "weather_tip", "install_warranty", "competitor_quote",
        "repair_vs_replace", "service_issue",
    ],
    "equipment_type": [
        "central_ac", "furnace", "heat_pump", "mini_split", "thermostat",
        "air_quality", "boiler", "water_heater",
    ],
    "season": ["spring", "summer", "fall", "winter"],
    "track_hint": ["relationship", "nurture", "deal"],
    "heat": ["cold", "warm", "hot"],
    "estimate_value_bucket": ["none", "low", "medium", "high"],
    "membership_status": ["none", "active", "expiring", "lapsed"],
    "customer_signal": [
        "none", "positive", "price_objection", "competitor", "ask_spouse",
        "timing_delay", "unhappy",
    ],
    "last_action": [None] + ACTIONS,
}

NUMERIC = [
    "turn", "day", "days_since_last_inbound", "days_since_last_outbound",
    "ignored_count", "touch_count", "user_patience", "urgency_score",
    "price_sensitivity_score", "service_risk_score", "relationship_score",
]

_VALUE_ORD = {"none": 0, "low": 1, "medium": 2, "high": 3}

TOUCH_ACTIONS = ("CHECK_IN", "ESTIMATE_NUDGE", "ASK_OBJECTION", "OFFER_SCHEDULING", "MEMBERSHIP_TOUCH")
ACTIONABLE_SIGNALS = OBJECTION_SIGNALS + ("positive",)
SCORES = ("urgency_score", "price_sensitivity_score", "service_risk_score", "relationship_score")
# Used only when a field is missing or unreadable: the training-log median, so a
# missing value is read as "typical", never as an extreme (e.g. patience 0).
NUMERIC_DEFAULTS = {
    "day": 4.0, "days_since_last_inbound": 4.0, "days_since_last_outbound": 0.0,
    "ignored_count": 0.0, "user_patience": 2.0, "urgency_score": 0.436,
    "price_sensitivity_score": 0.505, "service_risk_score": 0.168, "relationship_score": 0.552,
}
CATEGORICAL_DEFAULTS = {
    "topic": "", "equipment_type": "", "season": "", "track_hint": "nurture", "heat": "warm",
    "estimate_value_bucket": "none", "membership_status": "none", "customer_signal": "none",
}


# --------------------------------------------------------------------------
# Input normalization: tolerate formatting differences in the evaluator
# --------------------------------------------------------------------------

_BIG = 1e6


def _as_float(value: Any, default: float) -> float:
    """Parse a number; NaN/garbage -> default, +-inf -> a large finite value (then clipped)."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if math.isnan(v):
        return default
    return max(-_BIG, min(_BIG, v))


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "t")
    return bool(value)


def _as_action(value: Any) -> Optional[str]:
    if isinstance(value, dict):
        value = value.get("action")
    if isinstance(value, str):
        v = value.strip().upper()
        if v in ACTIONS:
            return v
    return None


def _action_list(value: Any) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    try:
        items = list(value)
    except TypeError:
        return None
    return [a for a in (_as_action(v) for v in items) if a is not None]


def normalize_observation(observation: Any, history: Any = None) -> Dict[str, Any]:
    """Return a clean copy of the observation; identity on well-formed logged data.

    Strings are trimmed and lower-cased ("Unhappy" -> "unhappy"), numbers parsed
    (NaN/inf/garbage -> training median), scores clipped to [0, 1], and the
    action trail is taken from `previous_actions`, or rebuilt from `history`
    when the evaluator does not provide it. The input is never mutated.
    """
    obs: Dict[str, Any] = dict(observation) if isinstance(observation, dict) else {}
    for field, default in CATEGORICAL_DEFAULTS.items():
        v = obs.get(field)
        obs[field] = v.strip().lower() if isinstance(v, str) and v.strip() else default
    prev = _action_list(obs.get("previous_actions"))
    if prev is None:
        prev = _action_list(history) or []
    obs["previous_actions"] = prev
    last = _as_action(obs.get("last_action"))
    obs["last_action"] = last if last is not None else (prev[-1] if prev else None)
    obs["turn"] = max(0.0, _as_float(obs.get("turn"), float(len(prev))))
    obs["touch_count"] = max(0.0, _as_float(
        obs.get("touch_count"), float(sum(a in TOUCH_ACTIONS for a in prev))))
    for field, default in NUMERIC_DEFAULTS.items():
        v = _as_float(obs.get(field), default)
        obs[field] = min(1.0, max(0.0, v)) if field in SCORES else max(0.0, v)
    obs["weather_extreme"] = _as_bool(obs.get("weather_extreme"))
    return obs


# --------------------------------------------------------------------------
# Feature extraction (shared with train.py / evaluate.py -- single source)
# --------------------------------------------------------------------------

def feature_names() -> List[str]:
    names: List[str] = list(NUMERIC)
    names.append("weather_extreme")
    names.append("estimate_value_ord")
    for field, values in CATEGORICAL.items():
        for v in values:
            names.append(f"{field}={v}")
    for a in ACTIONS:
        names.append(f"prev_count={a}")
    names += ["has_asked_objection", "has_objection_signal", "n_sales_touches"]
    return names


def featurize(obs: Dict[str, Any]) -> List[float]:
    """Map an observation to a fixed-length numeric vector (visible fields only)."""
    x: List[float] = []
    for f in NUMERIC:
        try:
            x.append(float(obs.get(f) or 0.0))
        except (TypeError, ValueError):
            x.append(0.0)
    x.append(1.0 if obs.get("weather_extreme") else 0.0)
    x.append(float(_VALUE_ORD.get(obs.get("estimate_value_bucket"), 0)))
    for field, values in CATEGORICAL.items():
        cur = obs.get(field)
        for v in values:
            x.append(1.0 if cur == v else 0.0)
    prev = list(obs.get("previous_actions") or [])
    for a in ACTIONS:
        x.append(float(prev.count(a)))
    x.append(1.0 if "ASK_OBJECTION" in prev else 0.0)
    x.append(1.0 if obs.get("customer_signal") in OBJECTION_SIGNALS else 0.0)
    x.append(float(sum(prev.count(a) for a in ("ESTIMATE_NUDGE", "OFFER_SCHEDULING"))))
    return x


# --------------------------------------------------------------------------
# Product rules on top of the learned model
# --------------------------------------------------------------------------
# Each rule was tested with the same cross-fitted OPE as the model (report
# Section 3.5, results/robustness.json) and is on only if it is non-inferior
# (paired WDR 95% CI lower bound > -1). Paired WDR gain when added alone:
#   unhappy   always on: unhappy customer -> human
#   risk      service_risk_score >= 0.8 -> human (escalation pays from ~0.6 in the logs)  +0.2
#   p0        no proactive touch when patience is exhausted and the customer is silent     +0.6
#   nonmember no MEMBERSHIP_TOUCH to a homeowner without a membership                      +0.4
# Tested and left off: "repeat" (no identical touch twice in a row, -0.1) and a
# wider "cold" mask (also ignored_count >= 2, -0.3); see experiments.py.
GUARD_RULES: FrozenSet[str] = frozenset({"risk", "p0", "nonmember"})
RISK_ESCALATE = 0.8


# --------------------------------------------------------------------------
# Hand-written rule policy (fallback + interpretable reference)
# --------------------------------------------------------------------------

def rule_policy(obs: Dict[str, Any], history: Optional[List[Dict[str, Any]]] = None) -> str:
    obs = normalize_observation(obs, history)
    signal, track, topic = obs["customer_signal"], obs["track_hint"], obs["topic"]
    estimate, membership = obs["estimate_value_bucket"], obs["membership_status"]
    ignored, patience = obs["ignored_count"], obs["user_patience"]
    risk, rel = obs["service_risk_score"], obs["relationship_score"]
    prev = obs["previous_actions"]

    # 1. Unhappy / safety-sensitive -> human (same threshold as the guardrail).
    if signal == "unhappy" or risk >= RISK_ESCALATE:
        return "ESCALATE_TO_HUMAN"
    # 2. Cold thread / no patience left -> stop politely.
    if ignored >= 2 or patience <= 0:
        return "PARK_THREAD"
    # 3. A concrete objection is on the table -> move toward a decision.
    if signal in ("price_objection", "competitor", "ask_spouse") and estimate != "none":
        return "OFFER_SCHEDULING"
    if signal == "positive" and estimate != "none" and track != "relationship":
        return "OFFER_SCHEDULING"
    # 4. Membership opportunities.
    if membership in ("expiring", "lapsed") and "MEMBERSHIP_TOUCH" not in prev:
        return "MEMBERSHIP_TOUCH"
    # 5. Relationship threads: care, not sales.
    if track == "relationship" or rel > 0.65:
        if "CHECK_IN" not in prev:
            return "CHECK_IN"
        return "WAIT"
    # 6. Sales threads: learn the blocker once, then wait.
    if estimate != "none":
        if "ASK_OBJECTION" not in prev:
            return "ASK_OBJECTION"
        return "WAIT"
    if topic == "service_issue":
        return "CHECK_IN"
    return "WAIT"


# --------------------------------------------------------------------------
# Tree-ensemble inference (model exported by train.py as JSON)
# --------------------------------------------------------------------------

class _Ensemble:
    """Gradient-boosted regression trees stored as flat arrays."""

    __slots__ = ("base", "lr", "trees")

    def __init__(self, spec: Dict[str, Any]):
        self.base = float(spec["base"])
        self.lr = float(spec["lr"])
        self.trees = [
            (t["f"], t["t"], t["l"], t["r"], t["v"]) for t in spec["trees"]
        ]

    def predict(self, x: List[float]) -> float:
        total = 0.0
        for feat, thr, left, right, val in self.trees:
            node = 0
            while left[node] != -1:
                node = left[node] if x[feat[node]] <= thr[node] else right[node]
            total += val[node]
        return self.base + self.lr * total


_MODEL: Optional[Dict[str, Any]] = None
_MODEL_LOADED = False
MODEL_PATH = Path(__file__).resolve().parent / "models" / "fqi_model.json"


def _load_model() -> Optional[Dict[str, Any]]:
    global _MODEL, _MODEL_LOADED
    if _MODEL_LOADED:
        return _MODEL
    _MODEL_LOADED = True
    try:
        with MODEL_PATH.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        _MODEL = {"q": {a: _Ensemble(raw["q"][a]) for a in ACTIONS}}
    except Exception:  # pragma: no cover - fallback path
        _MODEL = None
    return _MODEL


def q_values(obs: Dict[str, Any]) -> Optional[Dict[str, float]]:
    model = _load_model()
    if model is None:
        return None
    x = featurize(obs)
    return {a: model["q"][a].predict(x) for a in ACTIONS}




# --------------------------------------------------------------------------
# Decision: guardrail, then the best allowed action by Q-value
# --------------------------------------------------------------------------

def guardrail(obs: Dict[str, Any], rules: FrozenSet[str] = GUARD_RULES) -> Optional[str]:
    """Non-negotiable rules applied before the learned model (expects a normalized observation)."""
    if obs.get("customer_signal") == "unhappy":
        return "ESCALATE_TO_HUMAN"
    if "risk" in rules and float(obs.get("service_risk_score", 0.0)) >= RISK_ESCALATE:
        return "ESCALATE_TO_HUMAN"
    return None


def blocked_actions(obs: Dict[str, Any], rules: FrozenSet[str] = GUARD_RULES) -> Set[str]:
    """Actions the learned model may not pick in this state (expects a normalized observation)."""
    out: Set[str] = set()
    signal = obs.get("customer_signal")
    if "p0" in rules and float(obs.get("user_patience", 2)) <= 0 and signal == "none":
        out.update(TOUCH_ACTIONS)
    if "repeat" in rules:
        last = obs.get("last_action")
        never_twice = last in ("ASK_OBJECTION", "ESTIMATE_NUDGE")
        twice_only_if_engaged = last in ("OFFER_SCHEDULING", "MEMBERSHIP_TOUCH")
        if never_twice or (twice_only_if_engaged and signal not in ACTIONABLE_SIGNALS):
            out.add(last)
    if "nonmember" in rules and obs.get("membership_status") == "none":
        out.add("MEMBERSHIP_TOUCH")
    return out


def choose(q: Dict[str, float], obs: Dict[str, Any], rules: FrozenSet[str] = GUARD_RULES) -> Optional[str]:
    """Guardrail, else the highest-value allowed action; None if no finite Q-value is allowed."""
    forced = guardrail(obs, rules)
    if forced is not None:
        return forced
    blocked = blocked_actions(obs, rules)
    best_a, best_v = None, -math.inf
    for a in ACTIONS:  # ties resolved by ACTIONS order (WAIT first = least intrusive)
        v = q.get(a, -math.inf)
        if a not in blocked and math.isfinite(v) and v > best_v:
            best_a, best_v = a, v
    return best_a


def act(observation: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    """Return the next action for this thread; never raises."""
    try:
        obs = normalize_observation(observation, history)
        q = q_values(obs)
        chosen = choose(q, obs) if q is not None else guardrail(obs)
        return chosen or rule_policy(obs)
    except Exception:  # never crash in production
        try:
            return rule_policy(observation, history)
        except Exception:
            return "WAIT"  # least intrusive action
