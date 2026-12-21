"""Offline (off-policy) evaluation of candidate policies.

Protocol: K-fold CROSS-FITTING over all logged episodes (train + valid).
For each fold k:
  1. every learned policy is trained on the other K-1 folds only;
  2. Fitted Q-Evaluation (FQE) of that policy is trained on fold k only, so the
     value model is independent of the data the policy was optimized on
     (an FQI policy cannot "grade its own homework");
  3. on fold k we compute, for a deterministic target policy pi:
       * PDWIS - per-decision weighted importance sampling with the logged
                 behaviour probabilities (`action_prob`). Model-free, but only
                 uses episodes whose logged actions agree with pi.
       * DM    - direct method: mean V^pi(s0) from FQE.
       * WDR   - weighted doubly-robust (Thomas & Brunskill 2016) combining both.
Fold estimates are averaged; 95% CIs come from per-fold bootstrap over
episodes (variances pooled across folds). Paired bootstrap differences vs. the
old (logged) policy use the same resamples, which removes shared noise.

The old policy's value is its plain on-policy average return.

Usage (from inside submission/):
    python evaluate.py               # ~20 min on a laptop
    python evaluate.py --folds 2     # quicker, noisier
Writes results/ope_results.json and results/ope_results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "starter"))  # for baselines.py only
import policy as P  # noqa: E402
import train as T  # noqa: E402
import baselines as B  # noqa: E402

ACTIONS = T.ACTIONS
H = 4  # max decision steps per episode
N_BOOT = 200


# --------------------------------------------------------------------------
# Episode tensor layout
# --------------------------------------------------------------------------

class Episodes:
    def __init__(self, logs: T.Logs):
        ids, inv = np.unique(logs.episode, return_inverse=True)
        self.n = len(ids)
        self.row = np.full((self.n, H), -1, dtype=np.int64)
        self.row[inv, logs.step] = np.arange(len(logs))
        self.valid = self.row >= 0
        self.r = np.zeros((self.n, H)); self.r[inv, logs.step] = logs.r
        self.p = np.ones((self.n, H)); self.p[inv, logs.step] = logs.p
        self.a = np.full((self.n, H), -1); self.a[inv, logs.step] = logs.a
        self.returns = self.r.sum(axis=1)
        self.first_obs = [logs.obs[i] for i in self.row[:, 0]]


class OPETerms:
    """Per-episode quantities for one target policy; estimators on any subset."""

    def __init__(self, ep: Episodes, pi_act: np.ndarray, q_hat: np.ndarray):
        n, v = ep.n, ep.valid
        A = np.full((n, H), -1); A[v] = pi_act[ep.row[v]]
        match = (A == ep.a) & v
        self.match_rate = float(match[v].mean())
        ratio = np.where(v, match / ep.p, 1.0)
        self.w = np.cumprod(ratio, axis=1)       # w_t carried after episode end
        self.w_prev = np.concatenate([np.ones((n, 1)), self.w[:, :-1]], axis=1)
        self.Qsa = np.zeros((n, H)); self.Vs = np.zeros((n, H))
        rows = ep.row[v]
        self.Qsa[v] = q_hat[rows, ep.a[v]]
        self.Vs[v] = q_hat[rows, pi_act[rows]]
        self.r = ep.r

    def estimate(self, idx: np.ndarray) -> np.ndarray:
        w, wp = self.w[idx], self.w_prev[idx]
        wn = w / np.maximum(w.sum(axis=0, keepdims=True), 1e-12)
        wpn = wp / np.maximum(wp.sum(axis=0, keepdims=True), 1e-12)
        pdwis = (wn * self.r[idx]).sum()
        wdr = (wn * (self.r[idx] - self.Qsa[idx])).sum() + (wpn * self.Vs[idx]).sum()
        dm = self.Vs[idx, 0].mean()
        return np.array([pdwis, wdr, dm])

    def ess(self, idx: np.ndarray) -> float:
        wf = self.w[idx, -1]
        return float(wf.sum() ** 2 / max((wf ** 2).sum(), 1e-12))


METRICS = ("PDWIS", "WDR", "DM")


# --------------------------------------------------------------------------
# Policies. A "builder" takes training Logs and returns a batch policy
# function (X, obs_list) -> action index array.
# --------------------------------------------------------------------------

def from_act(fn: Callable) -> Callable:
    def batch(X, obs):
        return np.array([T.A_IDX[fn(dict(o), [])] for o in obs])
    return batch


def fixed(fn: Callable) -> Callable:
    pol = from_act(fn)
    return lambda train_logs: pol


def greedy_q(models) -> Callable:
    def batch(X, obs):
        act = T.predict_q(models, X).argmax(axis=1)
        for i, o in enumerate(obs):
            g = P.guardrail(o)
            if g is not None:
                act[i] = T.A_IDX[g]
        return act
    return batch


def fqi_builder(params: Dict) -> Callable:
    return lambda train_logs: greedy_q(T.fit_fqi(train_logs, params=params, verbose=False))


def bc_builder(train_logs: T.Logs) -> Callable:
    clf = T.fit_behavior(train_logs)
    return lambda X, obs: clf.classes_[clf.predict_proba(X).argmax(axis=1)]


def candidate_policies() -> Dict[str, Callable]:
    return {
        "always_check_in": fixed(B.always_check_in),
        "always_estimate_nudge": fixed(B.always_estimate_nudge),
        "always_escalate": fixed(B.always_escalate),
        "simple_rule": fixed(B.simple_rule),
        "behavior_cloning": bc_builder,
        "rule_policy (ours, fallback)": fixed(P.rule_policy),
        "fqi_policy (ours, submitted)": fqi_builder(T.Q_PARAMS),
    }


SLICES = {
    "track_hint": lambda o: o["track_hint"],
    "topic": lambda o: o["topic"],
    "initial_signal": lambda o: o["customer_signal"],
    "estimate_value": lambda o: o["estimate_value_bucket"],
    "membership": lambda o: o["membership_status"],
}


# --------------------------------------------------------------------------
# Cross-fitted evaluation
# --------------------------------------------------------------------------

def crossfit(logs: T.Logs, builders: Dict[str, Callable], k: int = 4,
             seed: int = 0, slices: Dict[str, Callable] = None,
             reference: str = None) -> Dict:
    """reference: optional builder name; adds paired differences vs. that policy
    (same folds, same bootstrap resamples) as <metric>_vs_ref[_lo|_hi]."""
    slices = slices or {}
    ids = np.unique(logs.episode)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(ids, rng.permutation(len(ids)) % k))
    row_fold = np.array([fold_of[e] for e in logs.episode])

    point = {n: [] for n in builders}          # per fold point estimates
    boots = {n: [] for n in builders}          # per fold bootstrap matrices
    diffs = {n: [] for n in builders}          # per fold bootstrap of (pi - logged)
    ess = {n: [] for n in builders}
    match = {n: [] for n in builders}
    mix = {n: np.zeros(len(ACTIONS)) for n in builders}
    slice_acc: Dict = {n: {s: {} for s in slices} for n in builders}
    logged_vals, logged_boot, sizes = [], [], []

    for f in range(k):
        t0 = time.time()
        tr, te = logs.subset(row_fold != f), logs.subset(row_fold == f)
        ep = Episodes(te)
        sizes.append(ep.n)
        brng = np.random.default_rng(1000 + f)
        bidx = [brng.integers(0, ep.n, ep.n) for _ in range(N_BOOT)]
        logged_vals.append(ep.returns.mean())
        logged_boot.append(np.array([ep.returns[b].mean() for b in bidx]))
        slice_keys = {s: np.array([fn(o) for o in ep.first_obs]) for s, fn in slices.items()}
        for name, build in builders.items():
            pol = build(tr)
            q_models = T.fit_fqi(te, target_policy=pol, verbose=False)   # FQE on held-out fold
            q_hat = T.predict_q(q_models, te.X)
            pi = np.asarray(pol(te.X, te.obs))
            terms = OPETerms(ep, pi, q_hat)
            all_idx = np.arange(ep.n)
            point[name].append(terms.estimate(all_idx))
            b = np.array([terms.estimate(i) for i in bidx])
            boots[name].append(b)
            diffs[name].append(b - logged_boot[-1][:, None])
            ess[name].append(terms.ess(all_idx))
            match[name].append(terms.match_rate)
            mix[name] += np.bincount(pi, minlength=len(ACTIONS))
            for s, keys in slice_keys.items():
                for key in np.unique(keys):
                    m = np.flatnonzero(keys == key)
                    acc = slice_acc[name][s].setdefault(str(key), {"n": 0, "sum": np.zeros(3), "logged": 0.0})
                    acc["n"] += len(m)
                    acc["sum"] += terms.estimate(m) * len(m)
                    acc["logged"] += ep.returns[m].sum()
        print(f"  fold {f + 1}/{k} done in {time.time() - t0:.0f}s", flush=True)

    def summarize(per_fold_points, per_fold_boots):
        pts = np.mean(per_fold_points, axis=0)
        # CI of the fold-average: pool bootstrap variances
        var = np.sum([b.var(axis=0) for b in per_fold_boots], axis=0) / k ** 2
        se = np.sqrt(var)
        return pts, pts - 1.96 * se, pts + 1.96 * se

    lv = float(np.mean(logged_vals))
    lse = float(np.sqrt(np.sum([b.var() for b in logged_boot]) / k ** 2))
    results = {"protocol": f"{k}-fold cross-fit over {sum(sizes)} episodes",
               "logged_policy": {"value": lv, "lo": lv - 1.96 * lse, "hi": lv + 1.96 * lse}}
    for name in builders:
        pts, lo, hi = summarize(point[name], boots[name])
        dpts = np.mean([p - l for p, l in zip(point[name], logged_vals)], axis=0)
        _, dlo, dhi = summarize([np.zeros(3)] * k, diffs[name])
        dlo, dhi = dpts + dlo, dpts + dhi
        res = {}
        for j, mname in enumerate(METRICS):
            res[mname] = float(pts[j]); res[mname + "_lo"] = float(lo[j]); res[mname + "_hi"] = float(hi[j])
            res[mname + "_vs_logged"] = float(dpts[j])
            res[mname + "_vs_logged_lo"] = float(dlo[j]); res[mname + "_vs_logged_hi"] = float(dhi[j])
        if reference is not None and reference in builders:
            rd = np.mean([p - q for p, q in zip(point[name], point[reference])], axis=0)
            _, rlo, rhi = summarize([np.zeros(3)] * k,
                                    [b - c for b, c in zip(boots[name], boots[reference])])
            for j, mname in enumerate(METRICS):
                res[mname + "_vs_ref"] = float(rd[j])
                res[mname + "_vs_ref_lo"] = float(rd[j] + rlo[j])
                res[mname + "_vs_ref_hi"] = float(rd[j] + rhi[j])
        res["ESS_per_fold"] = float(np.mean(ess[name]))
        res["match_rate"] = float(np.mean(match[name]))
        res["action_mix_on_logged_states"] = {a: float(c / mix[name].sum()) for a, c in zip(ACTIONS, mix[name])}
        res["slices"] = {
            s: {key: {"n": v["n"], "logged": v["logged"] / v["n"],
                      **{m: float(v["sum"][j] / v["n"]) for j, m in enumerate(METRICS)}}
                for key, v in sorted(d.items())}
            for s, d in slice_acc[name].items()}
        results[name] = res
        print(f"[{name}] WDR {res['WDR']:7.2f} [{res['WDR_lo']:6.2f},{res['WDR_hi']:6.2f}]  "
              f"PDWIS {res['PDWIS']:7.2f} [{res['PDWIS_lo']:6.2f},{res['PDWIS_hi']:6.2f}]  "
              f"DM {res['DM']:7.2f}  ESS/fold {res['ESS_per_fold']:.0f}")
    return results


def write_markdown(results: Dict, path: Path) -> None:
    lg = results["logged_policy"]
    L = [f"Protocol: {results['protocol']}. Value = expected episode return (higher is better).\n",
         f"Old (logged) policy, on-policy: **{lg['value']:.2f}** [{lg['lo']:.2f}, {lg['hi']:.2f}]\n",
         "| Policy | WDR | 95% CI | PDWIS | 95% CI | DM (FQE) | WDR gain vs old, 95% CI | ESS/fold |",
         "|---|---:|---|---:|---|---:|---|---:|"]
    names = [n for n in results if n not in ("protocol", "logged_policy")]
    for n in names:
        r = results[n]
        L.append(f"| {n} | {r['WDR']:.2f} | [{r['WDR_lo']:.1f}, {r['WDR_hi']:.1f}] | {r['PDWIS']:.2f} | "
                 f"[{r['PDWIS_lo']:.1f}, {r['PDWIS_hi']:.1f}] | {r['DM']:.2f} | "
                 f"{r['WDR_vs_logged']:+.1f} [{r['WDR_vs_logged_lo']:+.1f}, {r['WDR_vs_logged_hi']:+.1f}] | "
                 f"{r['ESS_per_fold']:.0f} |")
    L.append("\n### Action mix on logged states\n")
    L.append("| Policy | " + " | ".join(a for a in ACTIONS) + " |")
    L.append("|---|" + "---:|" * len(ACTIONS))
    for n in names:
        mx = results[n]["action_mix_on_logged_states"]
        L.append(f"| {n} | " + " | ".join(f"{100 * mx[a]:.0f}%" for a in ACTIONS) + " |")
    show = [n for n in names if n in ("simple_rule", "behavior_cloning") or "ours" in n]
    for s in next(iter(results[n] for n in names))["slices"]:
        L.append(f"\n### Slice: {s} (WDR / DM; old policy = on-policy return)\n")
        L.append("| value | n | old policy | " + " | ".join(show) + " |")
        L.append("|---|---:|---:|" + "---:|" * len(show))
        for key, v in results[show[0]]["slices"][s].items():
            cells = [f"{results[n]['slices'][s][key]['WDR']:.1f} / {results[n]['slices'][s][key]['DM']:.1f}" for n in show]
            L.append(f"| {key} | {v['n']} | {v['logged']:.1f} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    data = T.DEFAULT_DATA
    print("Loading train + valid logs ...")
    logs = T.load_logs([data / "train_logs.jsonl", data / "valid_logs.jsonl"])
    results = crossfit(logs, candidate_policies(), k=args.folds, slices=SLICES)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with (out / "ope_results.json").open("w") as fh:
        json.dump(results, fh, indent=2)
    write_markdown(results, out / "ope_results.md")
    print(f"Wrote {out / 'ope_results.md'}")


if __name__ == "__main__":
    main()
