"""Training-side tests: FQI values delayed rewards, export parity, no leakage.

Run from inside submission/:  python -m unittest tests.test_train -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:  # pragma: no cover
    HAVE_SKLEARN = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import policy as P  # noqa: E402

FAST = dict(max_iter=60, learning_rate=0.1, max_leaf_nodes=4, min_samples_leaf=20, random_state=0)


class Transitions:
    """Minimal stand-in for train.Logs with the fields fit_fqi reads."""

    def __init__(self, X, Xn, a, r, done):
        self.X, self.Xn, self.a, self.r, self.done = X, Xn, a, r, done

    def __len__(self) -> int:
        return len(self.a)


def delayed_reward_mdp(n_episodes: int = 4000, seed: int = 0) -> Transitions:
    """Step 0: action 3 ('ask') costs -1 but leads to a state where action 4 earns +10;
    action 1 earns +1 at once and leads to a dead state. Everything else earns 0.
    A one-step-greedy learner picks action 1; the multi-step optimum is action 3."""
    rng = np.random.default_rng(seed)
    X, Xn, A, R, D = [], [], [], [], []
    for _ in range(n_episodes):
        a0 = rng.integers(0, 8)
        r0 = {3: -1.0, 1: 1.0}.get(int(a0), 0.0)
        s1 = 1.0 if a0 == 3 else 2.0
        a1 = rng.integers(0, 8)
        r1 = 10.0 if (s1 == 1.0 and a1 == 4) else 0.0
        X += [[0, 0.0], [1, s1]]
        Xn += [[1, s1], [1, s1]]
        A += [a0, a1]
        R += [r0, r1]
        D += [False, True]
    return Transitions(np.array(X, float), np.array(Xn, float), np.array(A), np.array(R), np.array(D))


@unittest.skipUnless(HAVE_SKLEARN, "numpy + scikit-learn required")
class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import train as T
        cls.T = T

    def test_fqi_prefers_delayed_reward(self):
        data = delayed_reward_mdp()
        models = self.T.fit_fqi(data, params=FAST, verbose=False)
        q0 = self.T.predict_q(models, np.array([[0, 0.0]]))[0]
        self.assertEqual(int(q0.argmax()), 3, f"Q at start state: {np.round(q0, 2)}")
        self.assertAlmostEqual(q0[3], 9.0, delta=1.0)   # -1 now + 10 later

    def test_export_matches_sklearn(self):
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(0)
        X = rng.normal(size=(800, 6))
        y = X[:, 0] * 3 - X[:, 1] ** 2 + rng.normal(size=800)
        reg = HistGradientBoostingRegressor(max_iter=50, max_leaf_nodes=8, random_state=0).fit(X, y)
        ens = P._Ensemble(self.T.export_hgb(reg))
        py = np.array([ens.predict(list(row)) for row in X[:200]])
        np.testing.assert_allclose(py, reg.predict(X[:200]), atol=1e-4)


class TestNoLeakage(unittest.TestCase):
    def test_featurize_ignores_post_decision_fields(self):
        obs = {"turn": 1, "customer_signal": "positive", "track_hint": "deal",
               "previous_actions": ["WAIT"], "user_patience": 2}
        leaky = dict(obs, reward=95.0, done=True, action_prob=0.2,
                     next_observation={"customer_signal": "unhappy"},
                     info={"outcome": "sold_estimate"})
        self.assertEqual(P.featurize(obs), P.featurize(leaky))

    def test_feature_names_contain_no_outcome_fields(self):
        banned = ("reward", "outcome", "next_", "action_prob", "done", "cost", "latency")
        for name in P.feature_names():
            self.assertFalse(any(b in name for b in banned), name)


if __name__ == "__main__":
    unittest.main()
