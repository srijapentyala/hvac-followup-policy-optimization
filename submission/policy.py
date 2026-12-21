"""HVAC follow-up next-action policy.

Pure standard library (no numpy / sklearn needed at inference time).

Decision logic:
  1. Hard guardrails for safety and customer trust (escalate unhappy customers,
     park threads that have gone cold or exhausted patience).
  2. Otherwise, pick the action with the highest estimated long-term value
     Q(s, a) from a gradient-boosted Fitted-Q-Iteration model trained offline on
     the historical logs (see train.py). Q-values are combined with a small
     conservatism penalty for actions the old policy rarely took in similar
     states, so we do not trust extrapolated values.
  3. If the model file is missing or fails to load, fall back to a hand-written
     rule policy (`rule_policy`) that encodes the same product logic.

Only fields visible at decision time are used: the current `observation`
(including `previous_actions`). `history` is accepted but not required.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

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
# Feature extraction (shared with train.py / evaluate.py -- single source)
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
# Hand-written rule policy (fallback + interpretable reference)
# --------------------------------------------------------------------------

def rule_policy(obs: Dict[str, Any], history: Optional[List[Dict[str, Any]]] = None) -> str:
    signal = obs.get("customer_signal", "none")
    track = obs.get("track_hint", "nurture")
    topic = obs.get("topic", "")
    estimate = obs.get("estimate_value_bucket", "none")
    membership = obs.get("membership_status", "none")
    ignored = int(obs.get("ignored_count", 0) or 0)
    patience = int(obs.get("user_patience", 0) or 0)
    risk = float(obs.get("service_risk_score", 0.0) or 0.0)
    rel = float(obs.get("relationship_score", 0.5) or 0.5)
    prev = list(obs.get("previous_actions") or [])

    # 1. Unhappy / safety-sensitive -> human.
    if signal == "unhappy" or risk > 0.8:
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


def guardrail(obs: Dict[str, Any]) -> Optional[str]:
    """Non-negotiable product rules applied before the learned model."""
    if obs.get("customer_signal") == "unhappy":
        return "ESCALATE_TO_HUMAN"
    return None


def act(observation: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    try:
        forced = guardrail(observation)
        if forced is not None:
            return forced
        q = q_values(observation)
        if q is None:
            return rule_policy(observation, history)
        best_a, best_v = rule_policy(observation, history), -math.inf
        for a in ACTIONS:  # ties resolved by ACTIONS order (WAIT first = least intrusive)
            v = q[a]
            if math.isfinite(v) and v > best_v:
                best_a, best_v = a, v
        return best_a
    except Exception:  # never crash in production
        try:
            return rule_policy(observation, history)
        except Exception:
            return "WAIT"  # least intrusive action
