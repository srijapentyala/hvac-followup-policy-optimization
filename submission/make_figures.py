"""Render the report's figures from the archived results/*.json (no retraining).

    pip install matplotlib        # only needed for this script
    python make_figures.py        # writes results/figures/*.png

Figures are static images, so values are printed on the marks (no hover).
Colors: a colorblind-validated categorical palette, used in fixed slot order.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    sys.exit("make_figures.py needs matplotlib: pip install matplotlib")

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "figures"

# Validated categorical slots (light surface), in fixed order; text inks; recessive grid.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#a6a6a6"
ACTIONS = ["WAIT", "CHECK_IN", "ESTIMATE_NUDGE", "ASK_OBJECTION", "OFFER_SCHEDULING",
           "MEMBERSHIP_TOUCH", "PARK_THREAD", "ESCALATE_TO_HUMAN"]

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white"})


def load(name: str) -> Dict:
    with (RESULTS / name).open() as fh:
        return json.load(fh)


def label_ink(fill: str) -> str:
    """Dark or white text, whichever contrasts more with the fill (WCAG luminance)."""
    rgb = [int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if (1.05 / (lum + 0.05)) > ((lum + 0.05) / 0.0601) else TEXT


def clean_axes(ax, grid_axis: str = "x") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_policy_value() -> None:
    """Expected return per episode with 95% CI, every policy vs the old one."""
    ope = load("ope_results.json")
    names = {"always_estimate_nudge": "always nudge", "behavior_cloning": "behaviour cloning",
             "always_check_in": "always check in", "always_escalate": "always escalate",
             "simple_rule": "simple_rule (provided)", "rule_policy (ours, fallback)": "our rule policy",
             "fqi_policy (ours, model only)": "learned model only",
             "fqi_guarded (ours, submitted)": "submitted policy"}
    rows = sorted(names, key=lambda k: ope[k]["WDR"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, key in enumerate(rows):
        r = ope[key]
        ours = key.startswith("fqi_guarded")
        color = SLOTS[0] if ours else MUTED
        ax.plot([r["WDR_lo"], r["WDR_hi"]], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(r["WDR"], i, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.text(r["WDR_hi"] + 1.5, i, f"{r['WDR']:+.1f}", va="center", color=TEXT,
                fontweight="bold" if ours else "normal")
    old = ope["logged_policy"]["value"]
    ax.axvline(old, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(old, len(rows) - 0.4, f" old policy {old:.1f}", color=TEXT_2, va="center")
    ax.axvline(0, color=GRID, linewidth=1)
    ax.set_yticks(range(len(rows)), [names[k] for k in rows])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("expected return per conversation (doubly robust, 95% CI)")
    ax.set_title("The submitted policy beats every baseline")
    clean_axes(ax)
    fig.savefig(OUT / "policy_value.png")
    plt.close(fig)


def fig_outcomes() -> None:
    """What changes for customers: old policy vs the submitted policy."""
    rates = load("outcome_rates.json")
    labels = [("opt-out", "opted out"), ("sold estimate", "estimate sold"),
              ("booked appt", "appointment booked"), ("membership converted", "membership bought"),
              ("positive review", "positive review"), ("escalated", "sent to a human")]
    series = [("old policy", "old_policy", SLOTS[1]), ("submitted policy", "fqi_guarded", SLOTS[0])]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    h = 0.38
    for j, (legend, key, color) in enumerate(series):
        for i, (k, _) in enumerate(labels):
            v = 100 * rates[key][k]
            y = i + (j - 0.5) * (h + 0.04)
            ax.barh(y, v, height=h, color=color, label=legend if i == 0 else None)
            ax.text(v + 0.4, y, f"{v:.1f}%", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(range(len(labels)), [lab for _, lab in labels])
    ax.invert_yaxis()
    ax.set_xlabel("share of conversations (importance-weighted estimate)")
    ax.set_title("Far fewer opt-outs, more sales and bookings; fewer reviews")
    ax.legend(frameon=False, loc="lower right")
    clean_axes(ax)
    fig.savefig(OUT / "customer_outcomes.png")
    plt.close(fig)


def fig_action_mix() -> None:
    """How the shipped act() behaves by thread type (100% stacked bars)."""
    prof = load("policy_profile.json")
    groups: List = [("all states", prof["overall"])] + [
        (f"{k} track", prof["track_hint"][k]) for k in ("deal", "nurture", "relationship")]
    groups += [("customer unhappy", prof["signal"]["unhappy"]),
               ("out of patience, silent", prof["patience_0_silent"]["True"])]
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    for i, (_, mix) in enumerate(groups):
        left = 0.0
        for a, color in zip(ACTIONS, SLOTS):
            v = 100 * mix[a]
            if v <= 0:
                continue
            ax.barh(i, v, left=left, height=0.62, color=color, edgecolor="white", linewidth=2,
                    label=a if i == 0 else None)
            if v >= 9:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center",
                        color=label_ink(color), fontsize=8.5)
            left += v
    ax.set_yticks(range(len(groups)), [g for g, _ in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of decisions on logged states (%)")
    ax.set_title("What the policy does, by situation")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.2))
    clean_axes(ax)
    fig.savefig(OUT / "action_mix.png")
    plt.close(fig)


def fig_tradeoff() -> None:
    """The business menu: value a review more, keep more reviews, give up some return."""
    path = RESULTS / "review_tradeoff.json"
    if not path.exists():
        print("  (skipping trade-off figure: run `python experiments.py tradeoff` first)")
        return
    # Return on the stable DM estimate: WDR/PDWIS agree within their (wide) CIs, see the .md table.
    res = load("review_tradeoff.json")
    keys = [k for k in res["ope"] if k.startswith("review x")]
    x = [100 * res["outcomes"][k]["positive review"] for k in keys]
    y = [res["ope"][k]["DM"] for k in keys]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    old_reviews = 100 * res["outcomes"]["old_policy"]["positive review"]
    ax.axvline(old_reviews, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(old_reviews, max(y) + 0.45, f" old policy's review rate ({old_reviews:.1f}%)",
            color=TEXT_2, fontsize=9, va="bottom")
    ax.plot(x, y, "-o", color=SLOTS[0], linewidth=2, markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    for k, xi, yi in zip(keys, x, y):
        w = k.split("x")[-1]
        tag = f"review x{w}" + (" (submitted)" if w == "1" else "")
        ax.annotate(tag, (xi, yi), textcoords="offset points", xytext=(8, 6), color=TEXT, fontsize=9)
    ax.set_xlim(0, max(x) + 2.2)
    ax.set_ylim(min(y) - 0.8, max(y) + 1.3)
    ax.set_xlabel("positive reviews (% of conversations)")
    ax.set_ylabel("return under the given reward (DM)")
    ax.set_title("Reviews back to the old level for under 1 point")
    clean_axes(ax, "both")
    fig.savefig(OUT / "review_tradeoff.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (fig_policy_value, fig_outcomes, fig_action_mix, fig_tradeoff):
        fn()
    print(f"Wrote figures to {OUT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
