"""Outcome-decomposed Fitted Q-Iteration (experimental; evaluated, not adopted).

Instead of regressing directly on returns that jump between -61 (opt-out),
-1 and +117 (sale), decompose the action value by episode outcome:

    Q(s, a) = sum_{o terminal} P(o | s, a) * R_a(s, o)  +  P(continue | s, a) * C_a(s)

  P    multiclass classifier over outcomes            (fit once)
  R_a  regressor of the reward given (state, outcome)  (fit once)
  C_a  regressor of r + max_a' Q(s', a') on continue rows (refit per iteration)

See results/innovation_experiments.* for its cross-fitted evaluation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

CONTINUE = "continue"


class StructuredQ:
    def __init__(self, n_actions: int, reg_params: Dict, clf_params: Dict, n_iters: int = 4):
        self.n_actions = n_actions
        self.reg_params = reg_params
        self.clf_params = clf_params
        self.n_iters = n_iters

    # -- helpers ----------------------------------------------------------
    def _with_outcome(self, X: np.ndarray, outcome_idx: int) -> np.ndarray:
        onehot = np.zeros((len(X), len(self.outcomes)))
        onehot[:, outcome_idx] = 1.0
        return np.hstack([X, onehot])

    def _outcome_probs(self, a: int, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(X), len(self.outcomes)))
        clf = self.classifiers[a]
        if clf is None:                       # action with a single outcome (PARK, ESCALATE)
            probs[:, self.constant_outcome[a]] = 1.0
        else:
            probs[:, clf.classes_] = clf.predict_proba(X)
        return probs

    def _static_terms(self, a: int, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(expected terminal reward, probability of continuing) for action a."""
        probs = self._outcome_probs(a, X)
        terminal_value = np.zeros(len(X))
        for oi, outcome in enumerate(self.outcomes):
            if outcome == CONTINUE or probs[:, oi].max() <= 0:
                continue
            terminal_value += probs[:, oi] * self.reward_models[a].predict(self._with_outcome(X, oi))
        return terminal_value, probs[:, self.continue_idx]

    def _q_from(self, static: List[Tuple[np.ndarray, np.ndarray]], X: np.ndarray) -> np.ndarray:
        cols = []
        for a, (terminal_value, p_continue) in enumerate(static):
            cont = self.continuation[a].predict(X) if self.continuation[a] is not None else 0.0
            cols.append(terminal_value + p_continue * cont)
        return np.column_stack(cols)

    # -- API ----------------------------------------------------------------
    def fit(self, logs) -> StructuredQ:
        self.outcomes = sorted(set(logs.outcome.tolist()) | {CONTINUE})
        self.continue_idx = self.outcomes.index(CONTINUE)
        outcome_idx = np.array([self.outcomes.index(o) for o in logs.outcome])
        eye = np.eye(len(self.outcomes))
        self.classifiers: List[Optional[HistGradientBoostingClassifier]] = []
        self.constant_outcome: List[Optional[int]] = []
        self.reward_models: List[HistGradientBoostingRegressor] = []
        self.continuation: List[Optional[HistGradientBoostingRegressor]] = [None] * self.n_actions

        for a in range(self.n_actions):
            rows = logs.a == a
            classes = np.unique(outcome_idx[rows])
            if len(classes) == 1:
                self.classifiers.append(None)
                self.constant_outcome.append(int(classes[0]))
            else:
                clf = HistGradientBoostingClassifier(**self.clf_params).fit(logs.X[rows], outcome_idx[rows])
                self.classifiers.append(clf)
                self.constant_outcome.append(None)
            term = rows & logs.done
            reg = HistGradientBoostingRegressor(**self.reg_params)
            X_term = np.hstack([logs.X[term], eye[outcome_idx[term]]])
            self.reward_models.append(reg.fit(X_term, logs.r[term]))

        static_next = [self._static_terms(a, logs.Xn) for a in range(self.n_actions)]
        for it in range(self.n_iters):
            if it == 0:   # no continuation model yet: value of next state = best terminal value
                v_next = np.max([s[0] for s in static_next], axis=0)
            else:
                v_next = self._q_from(static_next, logs.Xn).max(axis=1)
            target = logs.r + v_next
            for a in range(self.n_actions):
                rows = (logs.a == a) & ~logs.done
                if rows.sum() < 50:
                    self.continuation[a] = None
                    continue
                reg = HistGradientBoostingRegressor(**self.reg_params)
                self.continuation[a] = reg.fit(logs.X[rows], target[rows])
        return self

    def predict_q(self, X: np.ndarray) -> np.ndarray:
        return self._q_from([self._static_terms(a, X) for a in range(self.n_actions)], X)
