"""Behavioural tests for the submitted policy (stdlib unittest, no extra deps).

Run from inside submission/:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import policy as P  # noqa: E402

DATA = HERE.parent.parent / "data" / "valid_logs.jsonl"


def base_obs(**overrides):
    obs = {
        "case_id": "t", "turn": 0, "day": 2, "topic": "open_estimate",
        "equipment_type": "central_ac", "season": "summer", "weather_extreme": False,
        "track_hint": "deal", "heat": "warm", "estimate_value_bucket": "high",
        "membership_status": "none", "customer_signal": "none", "ignored_count": 0,
        "touch_count": 0, "user_patience": 2, "urgency_score": 0.5,
        "price_sensitivity_score": 0.5, "service_risk_score": 0.2,
        "relationship_score": 0.3, "previous_actions": [], "last_action": None,
        "days_since_last_inbound": 2, "days_since_last_outbound": 99,
    }
    obs.update(overrides)
    return obs


class TestPolicy(unittest.TestCase):
    def test_model_loads(self):
        self.assertIsNotNone(P._load_model(), "models/fqi_model.json missing or unreadable")

    def test_valid_actions_on_logged_observations(self):
        with DATA.open() as fh:
            for i, line in enumerate(fh):
                if i >= 2000:
                    break
                obs = json.loads(line)["observation"]
                self.assertIn(P.act(dict(obs), []), P.ACTIONS)

    def test_unhappy_customer_is_escalated(self):
        for track in ("relationship", "nurture", "deal"):
            obs = base_obs(customer_signal="unhappy", track_hint=track)
            self.assertEqual(P.act(obs, []), "ESCALATE_TO_HUMAN")

    def test_does_not_mutate_inputs(self):
        obs = base_obs(previous_actions=["WAIT"])
        snapshot = json.dumps(obs, sort_keys=True)
        P.act(obs, [])
        self.assertEqual(json.dumps(obs, sort_keys=True), snapshot)

    def test_robust_to_missing_and_unknown_fields(self):
        cases = [
            {},
            {"customer_signal": "brand_new_signal", "topic": "unknown_topic"},
            base_obs(urgency_score=None, previous_actions=None, user_patience="2"),
            base_obs(equipment_type="geothermal"),
        ]
        for obs in cases:
            self.assertIn(P.act(obs, []), P.ACTIONS)

    def test_rule_fallback_valid(self):
        with DATA.open() as fh:
            for i, line in enumerate(fh):
                if i >= 500:
                    break
                self.assertIn(P.rule_policy(json.loads(line)["observation"]), P.ACTIONS)

    def test_feature_vector_length_matches_names(self):
        self.assertEqual(len(P.featurize(base_obs())), len(P.feature_names()))


if __name__ == "__main__":
    unittest.main()
