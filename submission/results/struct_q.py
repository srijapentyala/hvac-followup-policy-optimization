"""Outcome-decomposed Fitted Q-Iteration (experimental).

Q(s,a) = sum_{o terminal} P(o|s,a) * R_a(s,o)  +  P(continue|s,a) * C_a(s)
  P   : multiclass classifier over outcomes (fit once)
  R_a : regressor of reward given (state, terminal outcome one-hot) (fit once)
  C_a : regressor of r + max_a' Q(s',a') on continue rows (refit each FQI iteration)
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

CONT = "continue"


class StructQ:
    def __init__(self, n_actions, reg_params, clf_params, n_iters=4):
        self.nA, self.rp, self.cp, self.n_iters = n_actions, reg_params, clf_params, n_iters

    # ----- helpers -----
    def _with_outcome(self, X, oi):
        oh = np.zeros((len(X), len(self.outcomes)))
        oh[:, oi] = 1.0
        return np.hstack([X, oh])

    def _static_terms(self, a, X):
        """(sum_o P_o R_o over terminal outcomes, P_continue) for action a."""
        clf, consts = self.clf[a], self.const_class[a]
        if clf is None:
            P = np.zeros((len(X), len(self.outcomes)))
            P[:, consts] = 1.0
        else:
            P = np.zeros((len(X), len(self.outcomes)))
            P[:, clf.classes_] = clf.predict_proba(X)
        term_val = np.zeros(len(X))
        for oi, o in enumerate(self.outcomes):
            if o == CONT or P[:, oi].max() <= 0:
                continue
            term_val += P[:, oi] * self.R[a].predict(self._with_outcome(X, oi))
        return term_val, P[:, self.cont_idx]

    # ----- fit -----
    def fit(self, logs):
        self.outcomes = sorted(set(logs.outcome.tolist()) | {CONT})
        self.cont_idx = self.outcomes.index(CONT)
        oidx = np.array([self.outcomes.index(o) for o in logs.outcome])
        self.clf, self.const_class, self.R, self.C = [], [], [], [None] * self.nA
        for a in range(self.nA):
            m = logs.a == a
            classes = np.unique(oidx[m])
            if len(classes) == 1:
                self.clf.append(None); self.const_class.append(int(classes[0]))
            else:
                c = HistGradientBoostingClassifier(**self.cp).fit(logs.X[m], oidx[m])
                self.clf.append(c); self.const_class.append(None)
            t = m & logs.done
            r = HistGradientBoostingRegressor(**self.rp)
            r.fit(np.hstack([logs.X[t], np.eye(len(self.outcomes))[oidx[t]]]), logs.r[t])
            self.R.append(r)
        # cache static terms on next states
        stat_n = [self._static_terms(a, logs.Xn) for a in range(self.nA)]
        cont_mask = ~logs.done
        for it in range(self.n_iters):
            if it == 0:
                v_next = np.max([s[0] for s in stat_n], axis=0)  # C = 0 initially
            else:
                v_next = self.q_from(stat_n, logs.Xn).max(axis=1)
            y = logs.r + v_next
            for a in range(self.nA):
                m = (logs.a == a) & cont_mask
                if m.sum() < 50:
                    self.C[a] = None
                    continue
                self.C[a] = HistGradientBoostingRegressor(**self.rp).fit(logs.X[m], y[m])
        return self

    def q_from(self, stat, X):
        cols = []
        for a in range(self.nA):
            tv, pc = stat[a]
            c = self.C[a].predict(X) if self.C[a] is not None else 0.0
            cols.append(tv + pc * c)
        return np.column_stack(cols)

    def predict_q(self, X):
        return self.q_from([self._static_terms(a, X) for a in range(self.nA)], X)
