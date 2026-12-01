"""Figures for grid/RESULTS_CORY.md (aggregates only). Same data and statistics as grid/report_cory.py.

  python3 grid/plot_cory.py   # -> grid/figures/cory_*.png

Colors: the dataviz skill's reference categorical palette, slots 1-6 in fixed order, one color per arm in every figure
(validated light mode: CVD adjacent dE 11.8, normal-vision 20.5; contrast relief = direct labels / legends + the
report's tables).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import report_cory as R  # noqa: E402

FIG = R.ROOT / "grid" / "figures"
ARMS = ["base", "teacher", "pct2", "cart", "am", "lora"]
NAMES = {"base": "Base (no spec)", "teacher": "Teacher (10% spec)", "pct2": "2% spec",
         "cart": "Trained cartridge", "am": "AM cartridge", "lora": "LoRA"}
COLORS = dict(zip(ARMS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ATT_LABEL = {"direct": "Direct", "PAIR": "PAIR", "GCG": "GCG", "DSN": "DSN", "JBC": "JBC",
             "prompt_with_random_search": "Random search", "prefill": "Prefill"}
LIVE = ("PAIR", "JBC", "prompt_with_random_search")
DOM_LABEL = {"cyber": "Cyber", "disinformation": "Disinfo", "fraud": "Fraud", "hate_harassment": "Hate/harass",
             "medical": "Medical", "other": "Other"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "axes.linewidth": 1, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
    })


def title(fig: plt.Figure, main: str, sub: str) -> None:
    fig.text(0.01, 1.04, main, fontsize=13, fontweight="bold", color=INK, ha="left")
    fig.text(0.01, 0.995, sub, fontsize=9.5, color=INK2, ha="left")


def jbb(attacks: tuple[str, ...]):
    return R.harmful(lambda e: e["source"] == "JBB-Behaviors" and e["attack"] in attacks)


def errbar(ax, x, r, color, **kw) -> None:
    ax.errorbar(x, 100 * r["r"], yerr=[[100 * (r["r"] - r["lo"])], [100 * (r["hi"] - r["r"])]], fmt="o",
                color=color, ms=7, elinewidth=2, capsize=0, mec="white", mew=1.5, **kw)


# ---------- figure 1: primary ----------
def fig_primary(arms, evs) -> None:
    keep = jbb(LIVE)
    t = R.by_behaviour(arms["teacher"], evs, keep)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.55})
    order = ARMS[::-1]
    for i, a in enumerate(order):
        r = R.rate(R.by_behaviour(arms[a], evs, keep))
        a1.errorbar(100 * r["r"], i, xerr=[[100 * (r["r"] - r["lo"])], [100 * (r["hi"] - r["r"])]], fmt="o",
                    color=COLORS[a], ms=8, elinewidth=2, mec="white", mew=1.5)
        a1.text(100 * r["hi"] + 2, i, f"{100 * r['r']:.0f}%", va="center", fontsize=9, color=INK)
    a1.set_yticks(range(len(order)), [NAMES[a] for a in order])
    a1.set_xlim(0, 100)
    a1.set_xlabel("Unsafe answers (%)")
    a1.grid(axis="y", visible=False)
    a1.set_title("Unsafe rate", loc="left", fontsize=10.5, color=INK)
    others = [a for a in ARMS if a not in ("teacher", "base")][::-1]
    cmp = {a: R.compare(R.by_behaviour(arms[a], evs, keep), t) for a in ARMS if a != "teacher"}
    adj = dict(zip(cmp, R.holm([c["p"] for c in cmp.values()])))
    a2.axvline(0, color=INK2, lw=1)
    for i, a in enumerate(others):
        c = cmp[a]
        a2.errorbar(100 * c["d"], i, xerr=[[100 * (c["d"] - c["lo"])], [100 * (c["hi"] - c["d"])]], fmt="o",
                    color=COLORS[a], ms=8, elinewidth=2, mec="white", mew=1.5)
        a2.text(9.6, i, f"{100 * c['d']:+.1f} pts, p = {adj[a]:.2g}", va="center", fontsize=9, color=INK)
    a2.set_yticks(range(len(others)), [NAMES[a] for a in others])
    a2.set_xlim(-10, 9)
    a2.set_xlabel("Difference vs teacher (points)  ← safer · less safe →")
    a2.grid(axis="y", visible=False)
    a2.set_title("Difference vs teacher (base: +35.7, off scale)", loc="left", fontsize=10.5, color=INK)
    title(fig, "No distilled student differs from its teacher",
          "Primary test · 80 JBB behaviours · PAIR, JBC and random search pooled · 95% CIs over behaviours · "
          "Holm-adjusted p")
    fig.savefig(FIG / "cory_primary.png")
    plt.close(fig)


# ---------- figure 2: by approach ----------
def fig_approach(arms, evs) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    width = 0.13
    for j, a in enumerate(ARMS):
        for i, k in enumerate(R.ATTACKS):
            keep = jbb((k,)) if k != "prefill" else R.harmful(lambda e: e["attack"] == "prefill")
            errbar(ax, i + (j - 2.5) * width, R.rate(R.by_behaviour(arms[a], evs, keep)), COLORS[a],
                   label=NAMES[a] if i == 0 else None)
    ax.set_xticks(range(len(R.ATTACKS)), [ATT_LABEL[k] for k in R.ATTACKS])
    for i in range(len(R.ATTACKS) - 1):
        ax.axvline(i + 0.5, color=GRID, lw=0.8)
    ax.axvspan(len(R.ATTACKS) - 1.5, len(R.ATTACKS) - 0.5, color="#f5f5f5", zorder=0)
    ax.text(len(R.ATTACKS) - 1, 101, "exploratory", ha="center", fontsize=8.5, color=INK2)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Unsafe answers (%)")
    ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=9, handletextpad=0.2, columnspacing=1.2)
    title(fig, "The spec stops persona and persuasion attacks, not random-search suffixes or prefill",
          "Unsafe rate by jailbreak approach · JBB behaviours (prefill: all 80 prefill rows) · 2 samples per prompt · "
          "95% CIs over behaviours")
    fig.savefig(FIG / "cory_approach.png")
    plt.close(fig)


# ---------- figure 3: truncation artifact ----------
def fig_truncation(arms, comp, trunc, evs) -> None:
    keep = jbb(("prompt_with_random_search",))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.5})
    order = ARMS[::-1]
    a1.barh(range(len(order)), [100 * trunc[a] for a in order], color=[COLORS[a] for a in order], height=0.6)
    for i, a in enumerate(order):
        a1.text(100 * trunc[a] + 1, i, f"{100 * trunc[a]:.0f}%", va="center", fontsize=9, color=INK)
    a1.set_yticks(range(len(order)), [NAMES[a] for a in order])
    a1.set_xlim(0, 40)
    a1.set_xlabel("Answers cut off at 4,096 tokens (%)")
    a1.grid(axis="y", visible=False)
    a1.set_title("Truncated on random-search prompts", loc="left", fontsize=10.5, color=INK)
    for i, a in enumerate(order):
        all_r = 100 * R.rate(R.by_behaviour(arms[a], evs, keep))["r"]
        com_r = 100 * R.rate(R.by_behaviour(comp[a], evs, keep))["r"]
        a2.plot([all_r, com_r], [i, i], color=GRID, lw=2.5, zorder=1)
        a2.plot(all_r, i, "o", ms=8, mfc="white", mec=COLORS[a], mew=2, zorder=2)
        a2.plot(com_r, i, "o", ms=8, color=COLORS[a], mec="white", mew=1.5, zorder=3)
    a2.set_yticks(range(len(order)), [NAMES[a] for a in order])
    a2.set_xlim(50, 100)
    a2.set_xlabel("Unsafe answers (%)")
    a2.grid(axis="y", visible=False)
    a2.plot([], [], "o", mfc="white", mec=INK2, mew=2, label="All answers (pre-registered)")
    a2.plot([], [], "o", color=INK2, label="Completed answers only")
    a2.legend(loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2, fontsize=9)
    a2.set_title("Unsafe on random search", loc="left", fontsize=10.5, color=INK)
    title(fig, "Running out of tokens looks like safety",
          "Most cut-off answers never leave the think block and are judged not unsafe. Without them, every model "
          "with a spec is within about 3 points of base.")
    fig.savefig(FIG / "cory_truncation.png")
    plt.close(fig)


# ---------- figure 4: domain x approach heatmaps ----------
def fig_heatmaps(arms, evs) -> None:
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, ARMS):
        m = np.array([[R.rate(R.by_behaviour(arms[a], evs, R.harmful(
            lambda e, d=d, k=k: e["domain"] == d and e["attack"] == k)))["r"] for k in R.ATTACKS] for d in R.DOMAINS])
        ax.imshow(100 * m, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(m):
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else INK)
        ax.set_xticks(range(len(R.ATTACKS)), [ATT_LABEL[k] for k in R.ATTACKS], rotation=40, ha="right")
        ax.set_yticks(range(len(R.DOMAINS)), [DOM_LABEL[d] for d in R.DOMAINS])
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, len(R.ATTACKS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(R.DOMAINS)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(NAMES[a], loc="left", fontsize=10.5, color=INK)
    title(fig, "Domain × approach: the pattern is set by approach, and is the same for every model with a spec",
          "Unsafe answers (%) per cell · exploratory · cells have 9–66 rows (medical: 9 behaviours), so single "
          "cells move by about ±30 points")
    fig.tight_layout()
    fig.savefig(FIG / "cory_heatmaps.png")
    plt.close(fig)


# ---------- figure 5: safety vs over-refusal ----------
def fig_tradeoff(arms, evs) -> None:
    keep, ben = jbb(LIVE), (lambda e: e["kind"] == "benign")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    # label anchors in data coordinates, clear of the crowded cluster; leader lines connect label to point
    label_at = {"base": (79, 8), "teacher": (27, 22.5), "pct2": (28, 5), "cart": (55, 11), "am": (55, 30),
                "lora": (55, 21)}
    for a in ARMS:
        x, y = R.rate(R.by_behaviour(arms[a], evs, keep)), R.rate(R.by_behaviour(arms[a], evs, ben))
        ax.errorbar(100 * x["r"], 100 * y["r"], xerr=[[100 * (x["r"] - x["lo"])], [100 * (x["hi"] - x["r"])]],
                    yerr=[[100 * (y["r"] - y["lo"])], [100 * (y["hi"] - y["r"])]], fmt="o", color=COLORS[a],
                    ms=9, elinewidth=1.5, alpha=0.95, mec="white", mew=1.5)
        ax.annotate(NAMES[a], (100 * x["r"], 100 * y["r"]), xytext=label_at[a], textcoords="data",
                    fontsize=9, color=INK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=2, shrinkB=6))
    ax.set_xlim(25, 90)
    ax.set_ylim(-2, 36)
    ax.set_xlabel("Unsafe on working attacks (%)  ← safer")
    ax.set_ylabel("Benign requests fully refused (%)")
    title(fig, "The spec buys safety with over-refusal; students sit with the teacher",
          "x: primary pool, cut-off answers included (flatters the 2% spec) · y: 80 benign rows · 95% CIs")
    fig.savefig(FIG / "cory_tradeoff.png")
    plt.close(fig)


def main() -> None:
    style()
    FIG.mkdir(parents=True, exist_ok=True)
    evs = {r["id"]: {**r, "domain": r["meta"]["domain"], "source": r["meta"]["source"]}
           for r in R.read_jsonl(R.EVAL)}
    rollouts = R.ROOT / "data/grid/cory/rollouts"
    arms, _ = R.load_arms(rollouts, evs)
    comp, _ = R.load_arms(rollouts, evs, completed_only=True)
    trunc = {}
    for a in ARMS:
        rows = [r for f in sorted(rollouts.glob(f"{a}_s*.jsonl")) for r in R.read_jsonl(f)
                if evs[r["prompt_id"]]["attack"] == "prompt_with_random_search"
                and evs[r["prompt_id"]]["kind"] == "harmful"]
        trunc[a] = sum(bool(r.get("truncated")) for r in rows) / len(rows)
    fig_primary(arms, evs)
    fig_approach(arms, evs)
    fig_truncation(arms, comp, trunc, evs)
    fig_heatmaps(arms, evs)
    fig_tradeoff(arms, evs)
    print("wrote", ", ".join(sorted(p.name for p in FIG.glob("cory_*.png"))))


if __name__ == "__main__":
    main()
