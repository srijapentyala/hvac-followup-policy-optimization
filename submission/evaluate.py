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
episodes (variances pooled across folds). Paired differences (vs. the old
policy, or vs. a reference policy) reuse the same resamples, which removes
shared noise.

The old policy's value is its plain on-policy average return.

Usage (from inside submission/):
    python evaluate.py               # ~20 min on a laptop
    python evaluate.py --folds 2     # quicker, noisier
    python evaluate.py --holdout     # the provided split: train_logs -> valid_logs (~5 min)
Writes results/ope_results.{json,md} (or results/holdout_valid.{json,md}).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent


def _rel(path: Path) -> str:
    """Path relative to submission/ for logs (no machine-specific absolute paths)."""
    try:
        return str(Path(path).resolve().relative_to(HERE))
    except ValueError:
        return str(path)
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "starter"))  # for baselines.py only
import baselines as B  # noqa: E402
import policy as P  # noqa: E402
import train as T  # noqa: E402

ACTIONS = T.ACTIONS
H = 4  # max decision steps per episode
N_BOOT = 200
METRICS = ("PDWIS", "WDR", "DM")

# A batch policy maps (feature matrix, observation dicts) -> action indices.
PolicyFn = Callable[[np.ndarray, List[dict]], np.ndarray]
# A builder trains a policy on training logs (fixed policies ignore them).
Builder = Callable[[T.Logs], PolicyFn]
SliceFn = Callable[[dict], str]


# --------------------------------------------------------------------------
# Episode tensor layout and estimators
# --------------------------------------------------------------------------

class Episodes:
    """Logged transitions laid out as (episode, step) arrays, padded to H steps."""

    def __init__(self, logs: T.Logs):
        ids, inv = np.unique(logs.episode, return_inverse=True)
        self.n = len(ids)
        self.row = np.full((self.n, H), -1, dtype=np.int64)
        self.row[inv, logs.step] = np.arange(len(logs))
        self.valid = self.row >= 0
        self.r = np.zeros((self.n, H))
        self.r[inv, logs.step] = logs.r
        self.p = np.ones((self.n, H))
        self.p[inv, logs.step] = logs.p
        self.a = np.full((self.n, H), -1)
        self.a[inv, logs.step] = logs.a
        self.returns = self.r.sum(axis=1)
        self.first_obs = [logs.obs[i] for i in self.row[:, 0]]


class OPETerms:
    """Per-episode quantities for one deterministic target policy.

    `estimate(idx)` returns (PDWIS, WDR, DM) on any subset of episodes, so the
    same object serves the point estimate, bootstrap resamples and slices.
    """

    def __init__(self, ep: Episodes, pi_act: np.ndarray, q_hat: np.ndarray):
        n, v = ep.n, ep.valid
        target = np.full((n, H), -1)
        target[v] = pi_act[ep.row[v]]
        match = (target == ep.a) & v
        self.match_rate = float(match[v].mean())
        ratio = np.where(v, match / ep.p, 1.0)
        self.w = np.cumprod(ratio, axis=1)       # w_t, carried after episode end
        self.w_prev = np.concatenate([np.ones((n, 1)), self.w[:, :-1]], axis=1)
        self.q_sa = np.zeros((n, H))
        self.v_s = np.zeros((n, H))
        rows = ep.row[v]
        self.q_sa[v] = q_hat[rows, ep.a[v]]
        self.v_s[v] = q_hat[rows, pi_act[rows]]
        self.r = ep.r

    def estimate(self, idx: np.ndarray) -> np.ndarray:
        w, wp = self.w[idx], self.w_prev[idx]
        wn = w / np.maximum(w.sum(axis=0, keepdims=True), 1e-12)
        wpn = wp / np.maximum(wp.sum(axis=0, keepdims=True), 1e-12)
        pdwis = (wn * self.r[idx]).sum()
        wdr = (wn * (self.r[idx] - self.q_sa[idx])).sum() + (wpn * self.v_s[idx]).sum()
        dm = self.v_s[idx, 0].mean()
        return np.array([pdwis, wdr, dm])

    def ess(self, idx: np.ndarray) -> float:
        wf = self.w[idx, -1]
        return float(wf.sum() ** 2 / max((wf ** 2).sum(), 1e-12))


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------

def from_act(fn: Callable[[dict, list], str]) -> PolicyFn:
    """Wrap a per-observation act() function as a batch policy."""
    def batch(X: np.ndarray, obs: List[dict]) -> np.ndarray:
        return np.array([T.A_IDX[fn(dict(o), [])] for o in obs])
    return batch


def fixed(fn: Callable[[dict, list], str]) -> Builder:
    pol = from_act(fn)
    return lambda train_logs: pol


def apply_guardrail(actions: np.ndarray, obs: Sequence[dict],
                    rules: frozenset = P.GUARD_RULES) -> np.ndarray:
    """Overwrite actions where policy.guardrail() forces one (as act() does)."""
    for i, o in enumerate(obs):
        forced = P.guardrail(o, rules)
        if forced is not None:
            actions[i] = T.A_IDX[forced]
    return actions


def greedy(q_fn: Callable[[np.ndarray], np.ndarray], rules: frozenset = P.GUARD_RULES) -> PolicyFn:
    """argmax of a Q-function (n x A) over allowed actions, with the guardrail: exactly policy.choose().

    rules=frozenset() reproduces the original submission (unhappy -> human only).
    """
    def policy(X: np.ndarray, obs: List[dict]) -> np.ndarray:
        q = np.array(q_fn(X), dtype=np.float64, copy=True)
        if rules:
            for i, o in enumerate(obs):
                for a in P.blocked_actions(o, rules):
                    q[i, T.A_IDX[a]] = -np.inf
        return apply_guardrail(q.argmax(axis=1), obs, rules)
    return policy


def fqi_builder(params: Dict, rules: frozenset = P.GUARD_RULES) -> Builder:
    def build(train_logs: T.Logs) -> PolicyFn:
        models = T.fit_fqi(train_logs, params=params, verbose=False)
        return greedy(lambda X: T.predict_q(models, X), rules)
    return build


def bc_builder(train_logs: T.Logs) -> PolicyFn:
    clf = T.fit_behavior(train_logs)
    return lambda X, obs: clf.classes_[clf.predict_proba(X).argmax(axis=1)]


def candidate_policies() -> Dict[str, Builder]:
    return {
        "always_check_in": fixed(B.always_check_in),
        "always_estimate_nudge": fixed(B.always_estimate_nudge),
        "always_escalate": fixed(B.always_escalate),
        "simple_rule": fixed(B.simple_rule),
        "behavior_cloning": bc_builder,
        "rule_policy (ours, fallback)": fixed(P.rule_policy),
        "fqi_policy (ours, model only)": fqi_builder(T.Q_PARAMS, rules=frozenset()),
        "fqi_guarded (ours, submitted)": fqi_builder(T.Q_PARAMS),
    }


SLICES: Dict[str, SliceFn] = {
    "track_hint": lambda o: o["track_hint"],
    "topic": lambda o: o["topic"],
    "initial_signal": lambda o: o["customer_signal"],
    "estimate_value": lambda o: o["estimate_value_bucket"],
    "membership": lambda o: o["membership_status"],
}


# --------------------------------------------------------------------------
# Cross-fitted evaluation
# --------------------------------------------------------------------------

@dataclass
class FoldEval:
    """One policy evaluated on one held-out fold."""
    point: np.ndarray                  # (3,)  PDWIS, WDR, DM
    boot: np.ndarray                   # (N_BOOT, 3)
    ess: float
    match_rate: float
    action_counts: np.ndarray          # (A,)
    slices: Dict[str, Dict[str, Tuple[int, np.ndarray, float]]] = field(default_factory=dict)


def assign_folds(episode_ids: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold index per row, assigned at episode level so episodes stay intact."""
    ids = np.unique(episode_ids)
    perm = np.random.default_rng(seed).permutation(len(ids)) % k
    fold_of = dict(zip(ids, perm))
    return np.array([fold_of[e] for e in episode_ids])


def evaluate_on_fold(pol: PolicyFn, test: T.Logs, ep: Episodes, boot_idx: List[np.ndarray],
                     slice_keys: Dict[str, np.ndarray]) -> FoldEval:
    """FQE on the held-out fold, then PDWIS / WDR / DM with bootstrap and slices."""
    q_models = T.fit_fqi(test, target_policy=pol, verbose=False)
    q_hat = T.predict_q(q_models, test.X)
    pi = np.asarray(pol(test.X, test.obs))
    terms = OPETerms(ep, pi, q_hat)
    all_idx = np.arange(ep.n)
    out = FoldEval(point=terms.estimate(all_idx),
                   boot=np.array([terms.estimate(i) for i in boot_idx]),
                   ess=terms.ess(all_idx), match_rate=terms.match_rate,
                   action_counts=np.bincount(pi, minlength=len(ACTIONS)))
    for name, keys in slice_keys.items():
        out.slices[name] = {}
        for key in np.unique(keys):
            m = np.flatnonzero(keys == key)
            out.slices[name][str(key)] = (len(m), terms.estimate(m), float(ep.returns[m].sum()))
    return out


def pooled_interval(points: Sequence[np.ndarray], boots: Sequence[np.ndarray]
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over folds and a 95% normal interval from pooled bootstrap variances."""
    k = len(points)
    mean = np.mean(points, axis=0)
    se = np.sqrt(np.sum([b.var(axis=0) for b in boots], axis=0) / k ** 2)
    return mean, mean - 1.96 * se, mean + 1.96 * se


def _put(res: Dict, suffix: str, mean: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    for j, m in enumerate(METRICS):
        res[m + suffix] = float(mean[j])
        res[m + suffix + "_lo"] = float(lo[j])
        res[m + suffix + "_hi"] = float(hi[j])


def summarize_policy(folds: List[FoldEval], logged_points: List[float],
                     logged_boots: List[np.ndarray],
                     reference: Optional[List[FoldEval]] = None) -> Dict:
    res: Dict = {}
    _put(res, "", *pooled_interval([f.point for f in folds], [f.boot for f in folds]))
    _put(res, "_vs_logged", *pooled_interval(
        [f.point - lp for f, lp in zip(folds, logged_points)],
        [f.boot - lb[:, None] for f, lb in zip(folds, logged_boots)]))
    if reference is not None:
        _put(res, "_vs_ref", *pooled_interval(
            [f.point - g.point for f, g in zip(folds, reference)],
            [f.boot - g.boot for f, g in zip(folds, reference)]))
    counts = np.sum([f.action_counts for f in folds], axis=0)
    res["ESS_per_fold"] = float(np.mean([f.ess for f in folds]))
    res["match_rate"] = float(np.mean([f.match_rate for f in folds]))
    res["action_mix_on_logged_states"] = {a: float(c / counts.sum()) for a, c in zip(ACTIONS, counts)}
    res["slices"] = _merge_slices(folds)
    return res


def _merge_slices(folds: List[FoldEval]) -> Dict:
    """Episode-weighted average of slice estimates across folds."""
    merged: Dict = {}
    for f in folds:
        for name, by_key in f.slices.items():
            for key, (n, est, logged_sum) in by_key.items():
                acc = merged.setdefault(name, {}).setdefault(key, [0, np.zeros(3), 0.0])
                acc[0] += n
                acc[1] += est * n
                acc[2] += logged_sum
    return {name: {key: {"n": n, "logged": lsum / n, **{m: float(s[j] / n) for j, m in enumerate(METRICS)}}
                   for key, (n, s, lsum) in sorted(by_key.items())}
            for name, by_key in merged.items()}


def crossfit(logs: T.Logs, builders: Dict[str, Builder], k: int = 4, seed: int = 0,
             slices: Optional[Dict[str, SliceFn]] = None, reference: Optional[str] = None,
             verbose: bool = True) -> Dict:
    """Cross-fitted OPE of every builder; see module docstring.

    reference: optional builder name; adds paired differences vs. that policy as
    <metric>_vs_ref[_lo|_hi].
    """
    slices = slices or {}
    row_fold = assign_folds(logs.episode, k, seed)
    per_policy: Dict[str, List[FoldEval]] = {name: [] for name in builders}
    logged_points: List[float] = []
    logged_boots: List[np.ndarray] = []
    n_episodes = 0

    for f in range(k):
        t0 = time.time()
        train, test = logs.subset(row_fold != f), logs.subset(row_fold == f)
        evals, point, boot, n = _evaluate_split(train, test, builders, slices, boot_seed=1000 + f)
        n_episodes += n
        logged_points.append(point)
        logged_boots.append(boot)
        for name, fe in evals.items():
            per_policy[name].append(fe)
        if verbose:
            print(f"  fold {f + 1}/{k} done in {time.time() - t0:.0f}s", flush=True)

    return _collect(f"{k}-fold cross-fit over {n_episodes} episodes", per_policy,
                    logged_points, logged_boots, reference, verbose)


def holdout(train: T.Logs, test: T.Logs, builders: Dict[str, Builder],
            slices: Optional[Dict[str, SliceFn]] = None, reference: Optional[str] = None,
            verbose: bool = True) -> Dict:
    """The company's own split: policies trained on train_logs, everything scored on valid_logs."""
    evals, point, boot, n = _evaluate_split(train, test, builders, slices or {}, boot_seed=1000)
    return _collect(f"train_logs -> valid_logs hold-out ({n} episodes)", {k: [v] for k, v in evals.items()},
                    [point], [boot], reference, verbose)


def _evaluate_split(train: T.Logs, test: T.Logs, builders: Dict[str, Builder],
                    slices: Dict[str, SliceFn], boot_seed: int
                    ) -> Tuple[Dict[str, FoldEval], float, np.ndarray, int]:
    ep = Episodes(test)
    brng = np.random.default_rng(boot_seed)
    boot_idx = [brng.integers(0, ep.n, ep.n) for _ in range(N_BOOT)]
    logged_boot = np.array([ep.returns[b].mean() for b in boot_idx])
    slice_keys = {s: np.array([fn(o) for o in ep.first_obs]) for s, fn in slices.items()}
    evals = {name: evaluate_on_fold(build(train), test, ep, boot_idx, slice_keys)
             for name, build in builders.items()}
    return evals, float(ep.returns.mean()), logged_boot, ep.n


def _collect(protocol: str, per_policy: Dict[str, List[FoldEval]], logged_points: List[float],
             logged_boots: List[np.ndarray], reference: Optional[str], verbose: bool) -> Dict:
    lv, llo, lhi = pooled_interval([np.array([v]) for v in logged_points],
                                   [b[:, None] for b in logged_boots])
    results: Dict = {"protocol": protocol,
                     "logged_policy": {"value": float(lv[0]), "lo": float(llo[0]), "hi": float(lhi[0])}}
    ref = per_policy.get(reference) if reference else None
    for name, folds in per_policy.items():
        results[name] = summarize_policy(folds, logged_points, logged_boots, ref)
        if verbose:
            print(format_line(name, results[name]))
    return results


def format_line(name: str, r: Dict) -> str:
    line = (f"[{name}] WDR {r['WDR']:7.2f} [{r['WDR_lo']:6.2f},{r['WDR_hi']:6.2f}]  "
            f"PDWIS {r['PDWIS']:7.2f} [{r['PDWIS_lo']:6.2f},{r['PDWIS_hi']:6.2f}]  "
            f"DM {r['DM']:7.2f}  ESS/fold {r['ESS_per_fold']:.0f}")
    if "WDR_vs_ref" in r:
        parts = [f"{m} {r[m + '_vs_ref']:+.2f} [{r[m + '_vs_ref_lo']:+.2f},{r[m + '_vs_ref_hi']:+.2f}]"
                 for m in METRICS]
        line += "  | vs ref: " + " ".join(parts)
    return line


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def _paired(r: Dict) -> str:
    if "WDR_vs_ref" not in r:
        return ""
    return f"{r['WDR_vs_ref']:+.1f} [{r['WDR_vs_ref_lo']:+.1f}, {r['WDR_vs_ref_hi']:+.1f}]"


def write_markdown(results: Dict, path: Path) -> None:
    lg = results["logged_policy"]
    lines = [f"Protocol: {results['protocol']}. Value = expected episode return (higher is better).\n",
             f"Old (logged) policy, on-policy: **{lg['value']:.2f}** [{lg['lo']:.2f}, {lg['hi']:.2f}]\n",
             "| Policy | WDR | 95% CI | PDWIS | 95% CI | DM (FQE) | WDR gain vs old, 95% CI "
             "| paired WDR vs model-only FQI, 95% CI | ESS/fold |",
             "|---|---:|---|---:|---|---:|---|---|---:|"]
    names = [n for n in results if n not in ("protocol", "logged_policy")]
    for n in names:
        r = results[n]
        lines.append(f"| {n} | {r['WDR']:.2f} | [{r['WDR_lo']:.1f}, {r['WDR_hi']:.1f}] | {r['PDWIS']:.2f} | "
                     f"[{r['PDWIS_lo']:.1f}, {r['PDWIS_hi']:.1f}] | {r['DM']:.2f} | "
                     f"{r['WDR_vs_logged']:+.1f} [{r['WDR_vs_logged_lo']:+.1f}, "
                     f"{r['WDR_vs_logged_hi']:+.1f}] | {_paired(r)} | {r['ESS_per_fold']:.0f} |")
    lines += ["\n### Action mix on logged states\n",
              "| Policy | " + " | ".join(ACTIONS) + " |",
              "|---|" + "---:|" * len(ACTIONS)]
    for n in names:
        mix = results[n]["action_mix_on_logged_states"]
        lines.append(f"| {n} | " + " | ".join(f"{100 * mix[a]:.0f}%" for a in ACTIONS) + " |")
    show = [n for n in names if n in ("simple_rule", "behavior_cloning") or "ours" in n]
    for s in results[names[0]]["slices"]:
        lines += [f"\n### Slice: {s} (WDR / DM; old policy = on-policy return)\n",
                  "| value | n | old policy | " + " | ".join(show) + " |",
                  "|---|---:|---:|" + "---:|" * len(show)]
        for key, v in results[show[0]]["slices"][s].items():
            cells = [f"{results[n]['slices'][s][key]['WDR']:.1f} / {results[n]['slices'][s][key]['DM']:.1f}"
                     for n in show]
            lines.append(f"| {key} | {v['n']} | {v['logged']:.1f} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def load_all_logs() -> T.Logs:
    data = T.DEFAULT_DATA
    return T.load_logs([data / "train_logs.jsonl", data / "valid_logs.jsonl"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--holdout", action="store_true",
                    help="train on train_logs, score on valid_logs (the provided split)")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reference = "fqi_policy (ours, model only)"
    if args.holdout:
        print("Loading train and valid logs separately ...")
        train = T.load_logs([T.DEFAULT_DATA / "train_logs.jsonl"])
        valid = T.load_logs([T.DEFAULT_DATA / "valid_logs.jsonl"])
        results = holdout(train, valid, candidate_policies(), slices=SLICES, reference=reference)
        stem = "holdout_valid"
    else:
        print("Loading train + valid logs ...")
        results = crossfit(load_all_logs(), candidate_policies(), k=args.folds, slices=SLICES,
                           reference=reference)
        stem = "ope_results"
    with (out / f"{stem}.json").open("w") as fh:
        json.dump(results, fh, indent=2)
    write_markdown(results, out / f"{stem}.md")
    print(f"Wrote {_rel(out / (stem + '.md'))}")


if __name__ == "__main__":
    main()
