"""Correctness of the off-policy estimators on a synthetic problem with a KNOWN answer.

Two-step episodes. The state x ~ Bernoulli(0.5) is drawn independently at each
step; a non-uniform, state-dependent behaviour policy picks one of 8 actions;
reward = mean[x, a] + N(0, 1), plus a bonus at step 1 if the step-0 action
matched the target policy. The bonus makes the problem genuinely sequential:
an estimator that drops the step-0 weight at step 1 gets the wrong answer.

The true value of the deterministic target policy is computed analytically,
then we check that PDWIS and WDR recover it (tolerance ~3 standard errors), that WDR stays correct with a
deliberately WRONG value model (double robustness), and that the naive
average of logged returns does not (so the test can actually fail).

Run from inside submission/:  python -m unittest tests.test_ope -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

N_ACTIONS, N_EPISODES, BONUS = 8, 40_000, 3.0
TARGET = {0: 2, 1: 5}                                 # pi(x)


class SyntheticLogs:
    """Minimal stand-in for train.Logs with the fields Episodes reads."""

    def __init__(self, episode, step, a, p, r):
        self.episode, self.step, self.a, self.p, self.r = episode, step, a, p, r
        self.obs = [{} for _ in range(len(a))]

    def __len__(self) -> int:
        return len(self.a)


def make_problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    mean = rng.normal(0.0, 2.0, size=(2, N_ACTIONS))
    logits = rng.normal(0.0, 1.0, size=(2, N_ACTIONS))
    behaviour = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    x = rng.integers(0, 2, size=(N_EPISODES, 2))
    a = np.empty((N_EPISODES, 2), dtype=int)
    for t in range(2):
        for s in (0, 1):
            rows = x[:, t] == s
            a[rows, t] = rng.choice(N_ACTIONS, size=rows.sum(), p=behaviour[s])
    p = behaviour[x, a]
    matched0 = a[:, 0] == np.vectorize(TARGET.get)(x[:, 0])
    r = mean[x, a] + rng.normal(0.0, 1.0, size=(N_EPISODES, 2))
    r[:, 1] += BONUS * matched0

    # true Q per logged row (used to build exact and deliberately wrong value models)
    v_step1 = 0.5 * (mean[0, TARGET[0]] + mean[1, TARGET[1]])
    q = np.zeros((N_EPISODES, 2, N_ACTIONS))
    for t in range(2):
        q[:, t, :] = mean[x[:, t]]
    q[:, 1, :] += (BONUS * matched0)[:, None]
    q[:, 0, :] += v_step1                             # continuation under pi
    q[np.arange(N_EPISODES), 0, np.vectorize(TARGET.get)(x[:, 0])] += BONUS

    # a plausible WRONG model: Markov in x, so it cannot see the history-dependent
    # bonus, plus an action-dependent offset. Only correct weights can fix it.
    q_markov = np.zeros((N_EPISODES, 2, N_ACTIONS))
    for t in range(2):
        q_markov[:, t, :] = mean[x[:, t]] + 0.5 * (np.arange(N_ACTIONS) - 3.5)
    q_markov[:, 0, :] += v_step1

    true_value = 2 * v_step1 + BONUS
    logs = SyntheticLogs(np.repeat(np.arange(N_EPISODES), 2), np.tile([0, 1], N_EPISODES),
                         a.ravel(), p.ravel(), r.ravel())
    pi_rows = np.vectorize(TARGET.get)(x.ravel())
    return (logs, pi_rows, q.reshape(-1, N_ACTIONS), q_markov.reshape(-1, N_ACTIONS),
            true_value, r.sum(axis=1).mean())


@unittest.skipUnless(HAVE_NUMPY, "numpy required")
class TestOffPolicyEstimators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import evaluate as E
        cls.E = E
        cls.logs, cls.pi, cls.q_true, cls.q_wrong, cls.truth, cls.naive = make_problem()
        cls.ep = E.Episodes(cls.logs)
        cls.all = np.arange(cls.ep.n)

    def estimates(self, q_hat):
        pdwis, wdr, dm = self.E.OPETerms(self.ep, self.pi, q_hat).estimate(self.all)
        return pdwis, wdr, dm

    def test_problem_is_nontrivial(self):
        self.assertGreater(abs(self.naive - self.truth), 2.0,
                           "logged average should be far from the target's value")

    def test_pdwis_recovers_true_value(self):
        pdwis, _, _ = self.estimates(np.zeros_like(self.q_true))
        self.assertAlmostEqual(pdwis, self.truth, delta=0.4)

    def test_wdr_with_exact_model(self):
        _, wdr, dm = self.estimates(self.q_true)
        self.assertAlmostEqual(dm, self.truth, delta=0.1)
        self.assertAlmostEqual(wdr, self.truth, delta=0.1)

    def test_wdr_is_doubly_robust_to_a_wrong_model(self):
        _, wdr, dm = self.estimates(self.q_wrong)
        self.assertGreater(abs(dm - self.truth), 2.0, "DM inherits the model's bias")
        self.assertAlmostEqual(wdr, self.truth, delta=0.4)

    def test_bootstrap_subset_estimates_are_consistent(self):
        terms = self.E.OPETerms(self.ep, self.pi, self.q_true)
        half = terms.estimate(self.all[: self.ep.n // 2])
        self.assertAlmostEqual(half[1], self.truth, delta=0.4)


@unittest.skipUnless(HAVE_NUMPY, "numpy required")
class TestEvaluatorCheckHelpers(unittest.TestCase):
    """The evaluator check backs up from the NEXT logged action and compares to return-to-go."""

    def setUp(self):
        import experiments as X
        self.X = X
        # episode 7: 3 steps; episode 9: 1 step; episode 12: 2 steps
        self.logs = SyntheticLogs(np.array([7, 7, 7, 9, 12, 12]), np.array([0, 1, 2, 0, 0, 1]),
                                  np.array([1, 4, 6, 2, 3, 5]), np.ones(6),
                                  np.array([1.0, -2.0, 10.0, 5.0, -1.0, 4.0]))
        self.logs.done = np.array([False, False, True, True, False, True])

    def test_next_action_stays_within_episode(self):
        np.testing.assert_array_equal(self.X.logged_next_action(self.logs), [4, 6, 0, 0, 5, 0])

    def test_return_to_go(self):
        np.testing.assert_allclose(self.X.return_to_go(self.logs), [9, 8, 10, 5, 3, 4])

    def test_rejects_unsorted_or_truncated_logs(self):
        self.logs.done[2] = False                     # episode 7 now runs into episode 9
        with self.assertRaises(ValueError):
            self.X.logged_next_action(self.logs)


if __name__ == "__main__":
    unittest.main()
