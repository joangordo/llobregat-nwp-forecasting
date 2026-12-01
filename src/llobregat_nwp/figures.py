"""Figures: skill by lead time and the largest episodes, with and without rain.

Static PNGs for the README. The numbers behind every figure are in scores.csv and
comparison.csv (the table view). Series keep a fixed colour, marker and line style, so they
do not depend on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed order: the colour follows the arm, never its rank
STYLE = {
    ("no_rain", "none"): ("#257de0", "o", "-"),
    ("rain", "nwp"): ("#f47230", "s", "-"),
    ("rain", "obs"): ("#00b894", "^", "--"),
    ("oracle", "obs"): ("#f2a600", "D", ":"),
    ("oracle", "nwp"): ("#ee7fac", "v", "-."),
}


def _axes_style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def skill_by_horizon(sc: pd.DataFrame, out: Path, subset: str = "all", title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from llobregat_nwp.evaluate import label

    s = sc[sc["subset"] == subset]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    panels = (
        ("nse", "NSE (higher is better)"),
        ("rmse_high", "RMSE on high flows, m³/s (lower is better)"),
    )
    for ax, (col, ylab) in zip(axes, panels, strict=True):
        for key, (color, marker, ls) in STYLE.items():
            g = s[(s["arm"] == key[0]) & (s["input"] == key[1])].sort_values("h")
            if g.empty:
                continue
            ax.plot(
                g["h"],
                g[col],
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=label(*key),
            )
        hs = sorted(s["h"].unique())
        ax.set_xscale("log")
        ax.set_xticks(hs, [f"+{h:g} h" for h in hs])
        ax.minorticks_off()
        ax.set_xlabel("Lead time", color=INK2, fontsize=9)
        ax.set_title(ylab, color=INK, fontsize=10, loc="left")
        _axes_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=9
    )
    if title:
        fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def top_episodes(pred: pd.DataFrame, h: float, n: int = 3) -> list[pd.Timestamp]:
    """Target times of the n largest observed peaks at least 3 days apart."""
    g = pred[(pred["h"] == h) & (pred["arm"] == "no_rain")]
    obs = pd.Series(g["obs"].to_numpy(), index=g.index + pd.Timedelta(hours=h)).sort_values(
        ascending=False
    )
    chosen: list[pd.Timestamp] = []
    for t in obs.index:
        if all(abs(t - c) > pd.Timedelta(days=3) for c in chosen):
            chosen.append(t)
        if len(chosen) == n:
            break
    return chosen


def episode(
    pred: pd.DataFrame,
    peak: pd.Timestamp,
    h: float,
    out: Path,
    threshold: float | None = None,
    window_h: float = 48,
) -> Path:
    """Observed flow and the forecasts issued h hours earlier, around a peak."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from llobregat_nwp.evaluate import label

    lo, hi = peak - pd.Timedelta(hours=window_h * 0.6), peak + pd.Timedelta(hours=window_h * 0.4)
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    g = pred[pred["h"] == h]
    base = g[(g["arm"] == "no_rain")]
    t_obs = base.index + pd.Timedelta(hours=h)
    sel = (t_obs >= lo) & (t_obs <= hi)
    ax.plot(t_obs[sel], base["obs"].to_numpy()[sel], color=INK, linewidth=2.2, label="Observed")
    for key, (color, _marker, ls) in STYLE.items():
        gk = g[(g["arm"] == key[0]) & (g["input"] == key[1])]
        t = gk.index + pd.Timedelta(hours=h)
        m = (t >= lo) & (t <= hi)
        if m.any():
            ax.plot(
                t[m],
                gk["pred"].to_numpy()[m],
                color=color,
                linestyle=ls,
                linewidth=2,
                label=label(*key),
            )
    if threshold is not None and np.isfinite(threshold):
        ax.axhline(threshold, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(
            "warning threshold",
            (lo, threshold),
            xytext=(4, 4),
            textcoords="offset points",
            color=INK2,
            fontsize=8,
        )
    ax.set_ylabel("Flow (m³/s)", color=INK2, fontsize=9)
    ax.set_title(
        f"Forecasts issued {h:g} h ahead · peak {peak:%d %b %Y %H:%M} UTC",
        color=INK,
        fontsize=10,
        loc="left",
    )
    _axes_style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def run(out_dir: Path, fig_dir: Path, h_episode: float = 6, n_episodes: int = 3) -> list[Path]:
    import json

    sc = pd.read_csv(out_dir / "scores.csv")
    pred = pd.read_parquet(out_dir / "predictions.parquet")
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    which = meta["set"]
    files = [
        skill_by_horizon(
            sc,
            fig_dir / f"skill_by_horizon_{which}.png",
            title=f"Sant Joan Despí, {'hold-out' if which == 'holdout' else 'cross-validation'}",
        )
    ]
    if "as_issued" in set(sc["subset"]):
        files.append(
            skill_by_horizon(
                sc,
                fig_dir / f"skill_by_horizon_{which}_as_issued.png",
                subset="as_issued",
                title="Only rows with forecasts as issued",
            )
        )
    if h_episode in set(pred["h"]):
        folds = {f["fold"]: f for f in meta["folds"]}
        for peak in top_episodes(pred, h_episode, n_episodes):
            issue = peak - pd.Timedelta(hours=h_episode)
            fold = pred.loc[pred.index == issue, "fold"]
            thr = folds[fold.iloc[0]]["warning"] if len(fold) else None
            files.append(
                episode(pred, peak, h_episode, fig_dir / f"episode_{which}_{peak:%Y%m%d}.png", thr)
            )
    return files
