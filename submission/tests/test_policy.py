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
needs_logs = unittest.skipUnless(DATA.exists(), "company logs not present in data/ (not shipped: size limit)")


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

    @needs_logs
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

    @needs_logs
    def test_rule_fallback_valid(self):
        with DATA.open() as fh:
            for i, line in enumerate(fh):
                if i >= 500:
                    break
                self.assertIn(P.rule_policy(json.loads(line)["observation"]), P.ACTIONS)

    def test_feature_vector_length_matches_names(self):
        self.assertEqual(len(P.featurize(base_obs())), len(P.feature_names()))

    # --- formatting differences in the evaluator must not change safety decisions ---

    def test_unhappy_escalated_regardless_of_formatting(self):
        for signal in ("Unhappy", " unhappy ", "UNHAPPY"):
            self.assertEqual(P.act(base_obs(customer_signal=signal), []), "ESCALATE_TO_HUMAN", signal)

    def test_high_service_risk_escalated(self):
        for risk in (0.85, 1.0, float("inf"), "0.9"):
            self.assertEqual(P.act(base_obs(service_risk_score=risk), []), "ESCALATE_TO_HUMAN", risk)

    def test_unreadable_numbers_fall_back_to_typical_values(self):
        obs = P.normalize_observation(base_obs(urgency_score=float("nan"), user_patience=None,
                                               service_risk_score="n/a"))
        self.assertEqual(obs["user_patience"], P.NUMERIC_DEFAULTS["user_patience"])
        self.assertEqual(obs["urgency_score"], P.NUMERIC_DEFAULTS["urgency_score"])
        self.assertEqual(obs["service_risk_score"], P.NUMERIC_DEFAULTS["service_risk_score"])

    def test_string_booleans(self):
        self.assertFalse(P.normalize_observation(base_obs(weather_extreme="False"))["weather_extreme"])
        self.assertTrue(P.normalize_observation(base_obs(weather_extreme="true"))["weather_extreme"])

    def test_action_trail_from_history_when_observation_lacks_it(self):
        obs = base_obs(turn=2)
        del obs["previous_actions"], obs["last_action"]
        for history in ([{"action": "ASK_OBJECTION"}, {"action": "WAIT"}], ["ASK_OBJECTION", "WAIT"]):
            n = P.normalize_observation(obs, history)
            self.assertEqual(n["previous_actions"], ["ASK_OBJECTION", "WAIT"])
            self.assertEqual(n["last_action"], "WAIT")
        # the observation's own trail wins over history
        n = P.normalize_observation(base_obs(previous_actions=["CHECK_IN"]), [{"action": "WAIT"}])
        self.assertEqual(n["previous_actions"], ["CHECK_IN"])
        self.assertEqual(P.normalize_observation(base_obs(previous_actions="CHECK_IN"))["previous_actions"],
                         ["CHECK_IN"])

    @needs_logs
    def test_normalize_is_identity_on_logged_data(self):
        with DATA.open() as fh:
            for i, line in enumerate(fh):
                if i >= 2000:
                    break
                obs = json.loads(line)["observation"]
                self.assertEqual(P.normalize_observation(obs), obs)

    # --- product rules on top of the learned model ---

    def test_no_touch_when_patience_exhausted_and_silent(self):
        for turn in (1, 2, 3):
            obs = base_obs(turn=turn, user_patience=0, customer_signal="none",
                           previous_actions=["CHECK_IN"] * turn, last_action="CHECK_IN")
            self.assertNotIn(P.act(obs, []), P.TOUCH_ACTIONS)

    def test_closing_offer_still_allowed_when_customer_engaged(self):
        obs = base_obs(turn=3, user_patience=0, customer_signal="price_objection",
                       previous_actions=["ASK_OBJECTION"] * 3, last_action="ASK_OBJECTION")
        self.assertNotIn("OFFER_SCHEDULING", P.blocked_actions(P.normalize_observation(obs)))

    def test_optional_repeat_rule(self):
        # evaluated but not adopted (report 3.5); it must still work when switched on
        obs = P.normalize_observation(base_obs(turn=1, previous_actions=["ASK_OBJECTION"],
                                               last_action="ASK_OBJECTION"))
        self.assertNotIn("ASK_OBJECTION", P.blocked_actions(obs))
        self.assertIn("ASK_OBJECTION", P.blocked_actions(obs, frozenset({"repeat"})))

    def test_no_membership_touch_for_non_members(self):
        obs = P.normalize_observation(base_obs(membership_status="none"))
        self.assertIn("MEMBERSHIP_TOUCH", P.blocked_actions(obs))

    @needs_logs
    def test_choose_never_returns_blocked_action(self):
        with DATA.open() as fh:
            for i, line in enumerate(fh):
                if i >= 2000:
                    break
                obs = P.normalize_observation(json.loads(line)["observation"])
                chosen = P.choose(P.q_values(obs), obs)
                if P.guardrail(obs) is None:
                    self.assertNotIn(chosen, P.blocked_actions(obs))


if __name__ == "__main__":
    unittest.main()
