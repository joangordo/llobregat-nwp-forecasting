"""Scores of each arm and the paired comparison WITH rain against WITHOUT rain.

Metrics are those of the reference project (llobregat.train.evaluate): NSE, RMSE, KGE, the
persistence index, RMSE on high flows (above the training p95 of the fold), warnings (POD,
FAR, CSI at the training p99) and the median peak error and timing.

Paired comparison on exactly the same rows:
  ΔNSE and ΔRMSE_high with a 95 % block-bootstrap interval (blocks = calendar months, so the
  dependence within a storm is kept), the Diebold-Mariano test on the squared errors, and
  the share of the oracle gain recovered: (rain·nwp − no_rain) / (oracle − no_rain).

Warning lead time: for every episode in which the flow crosses the warning threshold, the
longest horizon h such that the forecast issued about h hours before the crossing (between
h + 1 h and h before) already exceeded the threshold.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("evaluate")

KEY = ["arm", "input"]
LABELS = {
    ("no_rain", "none"): "Without rain",
    ("rain", "nwp"): "With forecast rain",
    ("rain", "obs"): "With rain, observed input",
    ("oracle", "obs"): "Oracle (observed future rain)",
}
COMPARISONS = (
    (("rain", "nwp"), ("no_rain", "none")),
    (("rain", "obs"), ("no_rain", "none")),
    (("oracle", "obs"), ("no_rain", "none")),
)


def label(arm: str, inp: str) -> str:
    return LABELS.get((arm, inp), f"{arm}·{inp}")


def _rmse(o, p) -> float:
    o, p = np.asarray(o, float), np.asarray(p, float)
    ok = np.isfinite(o) & np.isfinite(p)
    return float(np.sqrt(np.mean((o[ok] - p[ok]) ** 2))) if ok.any() else np.nan


def _subsets(pred: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {"all": pred}
    issued = pred[pred["quality"] == "as_issued"]
    if len(issued) and len(issued) < len(pred):
        out["as_issued"] = issued
    return out


# --------------------------------------------------------------------------- #
# Scores per arm
# --------------------------------------------------------------------------- #
def scores(pred: pd.DataFrame, folds: dict[str, dict], step_h: float) -> pd.DataFrame:
    """One row per subset, arm, input and horizon (folds pooled)."""
    from llobregat.metrics import continuous_scores
    from llobregat.train import _episode_summary, _episodes

    rows = []
    for subset, df in _subsets(pred).items():
        for (arm, inp, h), g in df.groupby(["arm", "input", "h"], sort=False):
            g = g.sort_index()
            rec = {
                "subset": subset,
                "arm": arm,
                "input": inp,
                "h": h,
                "label": label(arm, inp),
                "n": len(g),
            }
            rec.update(continuous_scores(g["obs"], g["pred"], persistence=g["q_now"]))
            high = g["obs"] > g["fold"].map(lambda f: folds[f]["high"])
            rec["rmse_high"] = _rmse(g.loc[high, "obs"], g.loc[high, "pred"])
            rec["n_high"] = int(high.sum())
            ev_sum = {"hits": 0, "misses": 0, "false_alarms": 0}
            eps = []
            for f, gf in g.groupby("fold"):
                ev, ep = _episodes(gf, folds[f]["warning"], h, step_h)
                for k in ev_sum:
                    ev_sum[k] += ev[k]
                eps.append(ep)
            ep_all = pd.concat(eps) if eps else pd.DataFrame()
            rec.update(_episode_summary(ev_sum, ep_all))
            rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #
def _pair(pred: pd.DataFrame, a: tuple[str, str], b: tuple[str, str], h: float) -> pd.DataFrame:
    pa = pred[(pred["arm"] == a[0]) & (pred["input"] == a[1]) & (pred["h"] == h)]
    pb = pred[(pred["arm"] == b[0]) & (pred["input"] == b[1]) & (pred["h"] == h)]
    m = pa[["fold", "obs", "pred"]].join(
        pb[["pred"]].rename(columns={"pred": "pred_b"}), how="inner"
    )
    return m.rename(columns={"pred": "pred_a"})


def compare(
    pred: pd.DataFrame,
    folds: dict[str, dict],
    step_h: float,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> pd.DataFrame:
    from llobregat.metrics import block_bootstrap_diff, diebold_mariano, nse

    rows = []
    for subset, df in _subsets(pred).items():
        for h in sorted(df["h"].unique()):
            for a, b in COMPARISONS:
                m = _pair(df, a, b, h)
                if len(m) < 50:
                    continue
                months = m.index.strftime("%Y-%m").to_numpy()
                d_nse = block_bootstrap_diff(
                    nse,
                    m["obs"],
                    m["pred_a"],
                    m["pred_b"],
                    months,
                    n_boot=n_boot,
                    seed=seed,
                    level=level,
                )
                high = (m["obs"] > m["fold"].map(lambda f: folds[f]["high"])).to_numpy()
                rec = {
                    "subset": subset,
                    "h": h,
                    "a": label(*a),
                    "b": label(*b),
                    "n": len(m),
                    "nse_a": nse(m["obs"], m["pred_a"]),
                    "nse_b": nse(m["obs"], m["pred_b"]),
                    "d_nse": d_nse["diff"],
                    "d_nse_low": d_nse["ci_low"],
                    "d_nse_high": d_nse["ci_high"],
                }
                if high.sum() >= 20:
                    mh = m[high]
                    d_hi = block_bootstrap_diff(
                        _rmse,
                        mh["obs"],
                        mh["pred_a"],
                        mh["pred_b"],
                        months[high],
                        n_boot=n_boot,
                        seed=seed,
                        level=level,
                    )
                    rec.update(
                        {
                            "rmse_high_a": _rmse(mh["obs"], mh["pred_a"]),
                            "rmse_high_b": _rmse(mh["obs"], mh["pred_b"]),
                            "d_rmse_high": d_hi["diff"],
                            "d_rmse_high_low": d_hi["ci_low"],
                            "d_rmse_high_high": d_hi["ci_high"],
                        }
                    )
                dm = diebold_mariano(
                    (m["obs"] - m["pred_a"]) ** 2,
                    (m["obs"] - m["pred_b"]) ** 2,
                    h=max(1, round(h / step_h)),
                )
                rec.update({"dm_stat": dm["dm_stat"], "dm_p": dm["p_value"]})
                rows.append(rec)
    out = pd.DataFrame(rows)
    return _oracle_share(out)


MIN_ORACLE_GAIN_NSE = 0.005  # below this the oracle adds nothing and a share is meaningless
MIN_ORACLE_GAIN_RMSE = 0.01  # relative reduction of RMSE_high


def _oracle_share(cmp: pd.DataFrame) -> pd.DataFrame:
    """Share of the oracle gain that the real forecast recovers (NSE and RMSE_high).

    Left empty where the oracle itself gains (almost) nothing.
    """
    if cmp.empty:
        return cmp
    real, oracle = label("rain", "nwp"), label("oracle", "obs")
    out = cmp.copy()
    out["oracle_share_nse"] = np.nan
    out["oracle_share_rmse_high"] = np.nan
    for (_subset, _h), g in cmp.groupby(["subset", "h"]):
        r, o = g[g["a"] == real], g[g["a"] == oracle]
        if r.empty or o.empty:
            continue
        i = r.index[0]
        on = o["d_nse"].iloc[0]
        if on > MIN_ORACLE_GAIN_NSE:
            out.loc[i, "oracle_share_nse"] = r["d_nse"].iloc[0] / on
        if "d_rmse_high" in g and pd.notna(o["d_rmse_high"].iloc[0]):
            orr = o["d_rmse_high"].iloc[0]
            if -orr > MIN_ORACLE_GAIN_RMSE * o["rmse_high_b"].iloc[0]:
                out.loc[i, "oracle_share_rmse_high"] = r["d_rmse_high"].iloc[0] / orr
    return out


# --------------------------------------------------------------------------- #
# Warning lead time
# --------------------------------------------------------------------------- #
def lead_times(
    pred: pd.DataFrame, folds: dict[str, dict], step_h: float, tolerance_h: float = 1.0
) -> pd.DataFrame:
    """One row per episode and arm/input: longest horizon at which the crossing was warned."""
    from llobregat.metrics import find_runs

    rows = []
    for f, df in pred.groupby("fold"):
        thr = folds[f]["warning"]
        target_t = df.index + pd.to_timedelta(df["h"], unit="h")
        obs = pd.Series(df["obs"].to_numpy(), index=target_t)
        obs = obs[~obs.index.duplicated()].sort_index()
        grid = pd.date_range(obs.index.min(), obs.index.max(), freq=pd.Timedelta(hours=step_h))
        o = obs.reindex(grid)
        crossings = [grid[s] for s, _ in find_runs((o > thr).fillna(False).to_numpy())]
        for (arm, inp), g in df.groupby(KEY):
            for T in crossings:
                warned = []
                for h, gh in g.groupby("h"):
                    lo = T - pd.Timedelta(hours=h + tolerance_h)
                    hi = T - pd.Timedelta(hours=h)
                    w = gh.loc[(gh.index >= lo) & (gh.index <= hi), "pred"]
                    if len(w) and (w >= thr).any():
                        warned.append(h)
                rows.append(
                    {
                        "fold": f,
                        "crossing": T,
                        "arm": arm,
                        "input": inp,
                        "label": label(arm, inp),
                        "lead_h": max(warned) if warned else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def lead_summary(lt: pd.DataFrame) -> pd.DataFrame:
    if lt.empty:
        return lt
    return (
        lt.groupby(["arm", "input", "label"])
        .agg(
            episodes=("lead_h", "size"),
            median_lead_h=("lead_h", "median"),
            warned_any=("lead_h", lambda x: float((x > 0).mean())),
            warned_3h=("lead_h", lambda x: float((x >= 3).mean())),
            warned_6h=("lead_h", lambda x: float((x >= 6).mean())),
        )
        .reset_index()
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def run(out_dir: Path, step_h: float, n_boot: int, seed: int = 0, level: float = 0.95) -> dict:
    pred = pd.read_parquet(out_dir / "predictions.parquet")
    meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    folds = {f["fold"]: f for f in meta["folds"]}
    sc = scores(pred, folds, step_h)
    cmp = compare(pred, folds, step_h, n_boot, seed, level)
    lt = lead_times(pred, folds, step_h)
    ls = lead_summary(lt)
    sc.to_csv(out_dir / "scores.csv", index=False)
    cmp.to_csv(out_dir / "comparison.csv", index=False)
    lt.to_csv(out_dir / "lead_times.csv", index=False)
    ls.to_csv(out_dir / "lead_summary.csv", index=False)
    text = summary_text(sc, cmp, ls, meta)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    return {"scores": sc, "comparison": cmp, "lead_times": lt, "lead_summary": ls, "summary": text}


def _fmt(x, nd=3) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def summary_text(sc: pd.DataFrame, cmp: pd.DataFrame, ls: pd.DataFrame, meta: dict) -> str:
    lines = [
        f"# With and without rain — {meta['set']}",
        "",
        f"Source: {meta['source']} · forecast: {meta['main_model']} · "
        f"training input: {meta['training_input']} · fingerprint {meta['fingerprint']}",
        "",
    ]
    for subset in sc["subset"].unique():
        s = sc[sc["subset"] == subset]
        hs = sorted(s["h"].unique())
        lines += [
            f"## NSE ({subset} rows)",
            "",
            "| | " + " | ".join(f"+{h:g} h" for h in hs) + " |",
            "|---|" + "---|" * len(hs),
        ]
        for lab in s["label"].unique():
            v = s[s["label"] == lab].set_index("h")["nse"]
            lines.append(f"| {lab} | " + " | ".join(_fmt(v.get(h)) for h in hs) + " |")
        lines.append("")
        c = cmp[(cmp["subset"] == subset) & (cmp["a"] == label("rain", "nwp"))]
        if len(c):
            lines += [
                "With forecast rain − without rain (95 % block-bootstrap interval):",
                "",
                "| | ΔNSE | ΔRMSE high flows (m³/s) | DM p | share of oracle gain |",
                "|---|---|---|---|---|",
            ]
            for _, r in c.iterrows():
                dr = (
                    (
                        f"{_fmt(r.get('d_rmse_high'), 2)} [{_fmt(r.get('d_rmse_high_low'), 2)}, "
                        f"{_fmt(r.get('d_rmse_high_high'), 2)}]"
                    )
                    if "d_rmse_high" in r
                    else "–"
                )
                lines.append(
                    f"| +{r['h']:g} h | {_fmt(r['d_nse'])} [{_fmt(r['d_nse_low'])}, "
                    f"{_fmt(r['d_nse_high'])}] | {dr} | {_fmt(r['dm_p'], 3)} | "
                    f"{_fmt(r.get('oracle_share_nse'), 2)} |"
                )
            lines.append("")
    if len(ls):
        lines += [
            "## Warning lead time (episodes above the warning threshold)",
            "",
            "| | episodes | median lead (h) | warned | ≥ 3 h ahead | ≥ 6 h ahead |",
            "|---|---|---|---|---|---|",
        ]
        for _, r in ls.iterrows():
            lines.append(
                f"| {r['label']} | {r['episodes']} | {r['median_lead_h']:g} | "
                f"{r['warned_any']:.0%} | {r['warned_3h']:.0%} | {r['warned_6h']:.0%} |"
            )
        lines.append("")
    return "\n".join(lines)
