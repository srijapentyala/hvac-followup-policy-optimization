"""Tests for the stress-test observation corruption (experiments.corrupt).

Run from inside submission/:  python -m unittest tests.test_stress -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import sklearn  # noqa: F401  (experiments.py imports it)
    HAVE_SKLEARN = True
except ImportError:  # pragma: no cover
    HAVE_SKLEARN = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OBS = {"case_id": "c1", "turn": 1, "track_hint": "deal", "customer_signal": "price_objection",
       "urgency_score": 0.5, "price_sensitivity_score": 0.5, "service_risk_score": 0.5,
       "relationship_score": 0.5}


@unittest.skipUnless(HAVE_SKLEARN, "numpy + scikit-learn required")
class TestCorrupt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import experiments as X
        cls.X = X

    def test_deterministic_and_pure(self):
        snapshot = dict(OBS)
        a = self.X.corrupt(OBS, 0.5, 0.2, 0.5)
        self.assertEqual(a, self.X.corrupt(dict(OBS), 0.5, 0.2, 0.5))
        self.assertEqual(OBS, snapshot)

    def test_signal_option_off_reproduces_original_scenarios(self):
        for args in self.X.NOISE_SCENARIOS.values():
            for turn in range(4):
                o = dict(OBS, turn=turn)
                self.assertEqual(self.X.corrupt(o, *args), self.X.corrupt(o, *args, 0.0))

    def test_signal_missed_but_unhappy_never_hidden(self):
        self.assertEqual(self.X.corrupt(OBS, 0, 0, 1.0)["customer_signal"], "none")
        unhappy = dict(OBS, customer_signal="unhappy")
        self.assertEqual(self.X.corrupt(unhappy, 0, 0, 1.0)["customer_signal"], "unhappy")

    def test_scores_stay_in_range(self):
        o = self.X.corrupt(OBS, 0, 5.0)
        for key in ("urgency_score", "price_sensitivity_score", "service_risk_score", "relationship_score"):
            self.assertTrue(0.0 <= o[key] <= 1.0)


if __name__ == "__main__":
    unittest.main()
