"""
Plotting function for Fidelity analysis worked into the utility analysis framework.
Plots:
    Univariate: KS and TVD
    Bivariate:  Correlation similarity and Contingency similarity
Adapted from CVAE_v1/fidelity/evaluate_fidelity.py, aided by CLAUDE
"""

import matplotlib
matplotlib.use("Agg")
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.plot_utility import (BASELINE_COLOR, GRID_COLOR, NULL_COLOR,
                          eps_key, eps_positions, style_axes, seed_stats, save)

NAME = "plot_fidelity"

## One colour per metric family. "CorrelationSimilarity (Pearson)" etc. map to "CorrelationSimilarity"
## Own colours (green, purple) rather than CLASS_COLORS, so changing them leaves plot_utility untouched
FIDELITY_COLORS = ["#3a8f4a", "#8e44ad"]
METRIC_STYLE = {
    "KSComplement": {"color": FIDELITY_COLORS[0], "label": "KS complement (numerical)", "short": "KS"},
    "TVComplement": {"color": FIDELITY_COLORS[1], "label": "TV complement (categorical)", "short": "TV"},
    "CorrelationSimilarity": {"color": FIDELITY_COLORS[0], "label": "Correlation similarity (num | num)", "short": "Corr"},
    "ContingencySimilarity": {"color": FIDELITY_COLORS[1], "label": "Contingency similarity (pairs with a categorical)", "short": "Cont"},
}
SCORE_LABEL = "Score (1 = identical to real)"


def metric_family(metric: str) -> str:
    return metric.split(" (")[0]


def baseline_rows(raw: pd.DataFrame, dimension: str) -> pd.DataFrame:
    ## Real-half vs real-half scores (single run, no eps). Empty if evaluate_fidelity ran without a baseline.
    if "comparison" not in raw:
        return raw.iloc[0:0].assign(family=pd.Series(dtype=str))
    b = raw[(raw["comparison"] == "baseline") & (raw["dimension"] == dimension)].copy()
    b["family"] = b["metric"].map(metric_family)
    return b


def per_run(raw: pd.DataFrame, dimension: str) -> pd.DataFrame:
    ## One row per (metric family, eps, seed): mean across features, worst feature score, and which feature it was
    d = raw[raw["dimension"] == dimension]
    if "comparison" in d:
        d = d[d["comparison"] != "baseline"]
    d = d.copy()
    d["family"] = d["metric"].map(metric_family)
    g = d.groupby(["family", "eps", "seed"])
    out = g["score"].agg(mean="mean", worst="min").reset_index()
    out["worst_feature"] = d.loc[g["score"].idxmin().to_numpy(), "feature"].to_numpy()
    return out


def plot_uni(raw, eps, path) -> None:
    ## Forest plot: one row per feature, mean ± sd across seeds for each ε (worst features at the top)
    u = raw[raw["dimension"] == "univariate"]
    if "comparison" in u:
        u = u[u["comparison"] != "baseline"]
    base = baseline_rows(raw, "univariate").set_index("feature")["score"]
    stats =u.groupby(["eps", "feature"])["score"].agg(["mean", "std"])
    short = u.drop_duplicates("feature").set_index("feature")["metric"].map(
        lambda m: METRIC_STYLE.get(metric_family(m), {}).get("short", m))
    order = u.groupby("feature")["score"].mean().sort_values(ascending=False).index

    y = np.arange(len(order))
    eps = [e for e in eps if e in stats.index.get_level_values("eps")]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(eps)))
    step = 0.8 / max(len(eps), 1)  # small vertical offset so ε points don't overlap

    fig, ax = plt.subplots(figsize=(10, 0.35 * len(order) + 2))
    for k, (e, color) in enumerate(zip(eps, colors)):
        s = stats.loc[e].reindex(order)
        ax.errorbar(s["mean"], y + (k - (len(eps) - 1) / 2) * step, xerr=s["std"],
                    fmt="o", color=color, markersize=3, capsize=1.5, label=f"ε = {e}")
    if len(base):
        ax.scatter(base.reindex(order), y, marker="D", color=BASELINE_COLOR, zorder=3, s=14,
                   label="baseline (real vs real)")

    ax.set_yticks(y, [f"{f} ({short[f]})" for f in order])
    ax.set_xlabel(SCORE_LABEL)
    ax.set_xlim(right=1.01)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1, 1), loc="upper left")

    n_runs = u.groupby("eps")["seed"].nunique().max()
    fig.suptitle(f"Univariate Fidelity per Feature (mean ± sd across {n_runs} runs)")
    save(fig, path)


def plot_summary(raw, dimension, eps, pos, path) -> None:
    ## Mean across features and worst feature/pair versus ε, one panel per metric family.
    ## Both are computed within each run first, then mean ± sd across seeds,
    ## so the error bars show run-to-run variation (not the spread between features).
    runs = per_run(raw, dimension)
    base = baseline_rows(raw, dimension)
    families = [f for f in METRIC_STYLE if f in set(runs["family"])]
    unit = "feature" if dimension == "univariate" else "pair"

    fig, axes = plt.subplots(1, len(families), figsize=(8 * len(families), 4.5),
                             squeeze=False, sharey=True)
    for ax, fam in zip(axes.flat, families):
        r = runs[runs["family"] == fam]
        s = METRIC_STYLE[fam]
        ## No connecting lines: mean and worst told apart by marker (circle vs triangle)
        for col, marker, lab in (("mean", "o", f"mean across {unit}s"),
                                 ("worst", "v", f"worst {unit} (per run)")):
            st = seed_stats(r, col, eps)
            ax.errorbar([pos[e] for e in st.index], st["mean"], yerr=st["std"],
                        color=s["color"], linestyle="none", marker=marker, markersize=4,
                        elinewidth=1, capsize=2, label=lab)

        ## Name the feature/pair that is most often the worst at each ε
        ## Pairs ("col_1 | col_2") are stacked on two lines so neighbouring labels do not overlap
        worst = seed_stats(r, "worst", eps)
        mode = r.groupby("eps")["worst_feature"].agg(lambda x: x.value_counts().index[0])
        ## Anchored at the bottom of the error bar (mean - sd; sd is NaN with a single run)
        for e in worst.index:
            bottom = worst.loc[e, "mean"] - np.nan_to_num(worst.loc[e, "std"])
            ax.annotate(mode[e].replace(" | ", "\n"), (pos[e], bottom),
                        textcoords="offset points", xytext=(0, -4), ha="center", va="top",
                        fontsize=6, color=NULL_COLOR, linespacing=1.1)

        ## Baseline (real half vs real half): dashed = mean across features, dotted = worst feature
        b = base.loc[base["family"] == fam, "score"]
        if len(b):
            ax.axhline(b.mean(), color=BASELINE_COLOR, linestyle="--", linewidth=1.5,
                       label=f"baseline mean ({b.mean():.3g})")
            ax.axhline(b.min(), color=BASELINE_COLOR, linestyle=":", linewidth=1.5,
                       label=f"baseline worst {unit} ({b.min():.3g})")
        style_axes(ax, eps, pos)
        ax.set_ylim(top=1.02)
        ax.set_title(s["label"], fontsize=10)
        ## Legend outside, to the right of each panel (baseline values differ per panel)
        ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    axes.flat[0].set_ylabel(SCORE_LABEL)

    n_runs = runs.groupby("eps")["seed"].nunique().max()
    fig.suptitle(f"{dimension.capitalize()} Fidelity versus Privacy Budget (mean ± sd across {n_runs} runs)")
    save(fig, path)


def run(cfg, dpath) -> None:
    ## Make out_dir
    out_dir = dpath / NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    ## Find and load results of eval (evaluate_fidelity.py writes to dpath / "evaluate_fidelity")
    raw_path = dpath / "evaluate_fidelity" / "raw_results.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found. Run fidelity evaluation first.")
    raw = pd.read_csv(raw_path, keep_default_na=False, na_values=[""])
    raw["eps"] = raw["eps"].map(lambda e: eps_key(e) if pd.notna(e) else None)
    eps = [eps_key(e) for e in cfg["data"]["eps"]]
    pos = eps_positions(eps)

    jobs = [
        ("univariate_per_feature.png", lambda p: plot_uni(raw, eps, p)),
        ("univariate_summary_vs_eps.png", lambda p: plot_summary(raw, "univariate", eps, pos, p)),
        ("bivariate_summary_vs_eps.png", lambda p: plot_summary(raw, "bivariate", eps, pos, p)),
    ]
    for name, draw in jobs:
        path = out_dir / name
        if path.exists():
            print(f"[plots] {name} exists, skipping. Delete it to redraw.")
            continue
        draw(path)

    return print(f"Done {NAME}.")

