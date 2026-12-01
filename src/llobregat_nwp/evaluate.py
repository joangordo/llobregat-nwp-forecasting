"""Scores of each arm and the paired comparison WITH rain against WITHOUT rain.

Metrics are those of the reference project (llobregat.train.evaluate): NSE, RMSE, KGE, the
persistence index, RMSE on high flows (above the training p95 of the fold), warnings (POD,
FAR, CSI at the training p99) and the median peak error and timing.

Paired comparison on exactly the same rows:
  ΔNSE and ΔRMSE_high with a 95 % block-bootstrap interval (blocks = calendar months, or ISO
  weeks for the short as-issued subset, so the dependence within a storm is kept), the
  Diebold-Mariano test on the squared errors, and the share of the oracle gain recovered:
  (model with the forecast − no_rain) / (oracle − no_rain).

Warning lead time: for every episode in which the flow crosses the warning threshold after
at least 24 h below it, the longest horizon h such that the forecast issued about h hours
before the crossing (between h + 1 h and h before) already exceeded the threshold.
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
    ("rain", "obs"): "Oracle (observed future rain)",
    ("alt", "nwp"): "Trained with simulated error, forecast rain",
}
ORACLE = ("rain", "obs")
# Models that receive the real forecast: the main one and the alternative training
FORECAST_INPUT = (("rain", "nwp"), ("alt", "nwp"))
COMPARISONS = (
    (("rain", "nwp"), ("no_rain", "none")),
    (("alt", "nwp"), ("no_rain", "none")),
    (ORACLE, ("no_rain", "none")),
)
# Bootstrap blocks: calendar months for the whole record; ISO weeks for the as-issued rows,
# which span only a few months (too few monthly blocks for a stable interval)
BLOCKS = {"all": ("month", "%Y-%m"), "as_issued": ("week", "%G-W%V")}
# A new warning episode needs the flow below the threshold for this long before it
EPISODE_SEPARATION_H = 24.0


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
        block_name, block_fmt = BLOCKS.get(subset, BLOCKS["all"])
        for h in sorted(df["h"].unique()):
            for a, b in COMPARISONS:
                m = _pair(df, a, b, h)
                if len(m) < 50:
                    continue
                if np.allclose(m["pred_a"], m["pred_b"]):
                    # Below future_rain_min_h both are the model without rain
                    rows.append(
                        {
                            "subset": subset,
                            "h": h,
                            "a": label(*a),
                            "b": label(*b),
                            "n": len(m),
                            "same_model": True,
                            "d_nse": 0.0,
                        }
                    )
                    continue
                blocks = m.index.strftime(block_fmt).to_numpy()
                d_nse = block_bootstrap_diff(
                    nse,
                    m["obs"],
                    m["pred_a"],
                    m["pred_b"],
                    blocks,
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
                    "same_model": False,
                    "block": block_name,
                    "n_blocks": int(pd.Series(blocks).nunique()),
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
                        blocks[high],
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
    """Share of the oracle gain recovered by each model that receives the real forecast.

    Left empty where the oracle itself gains (almost) nothing.
    """
    if cmp.empty:
        return cmp
    oracle = label(*ORACLE)
    reals = {label(*k) for k in FORECAST_INPUT}
    out = cmp.copy()
    out["oracle_share_nse"] = np.nan
    out["oracle_share_rmse_high"] = np.nan
    for (_subset, _h), g in cmp.groupby(["subset", "h"]):
        o = g[g["a"] == oracle]
        if o.empty:
            continue
        on = o["d_nse"].iloc[0]
        orr = o["d_rmse_high"].iloc[0] if "d_rmse_high" in g else np.nan
        for i, r in g[g["a"].isin(reals)].iterrows():
            if on > MIN_ORACLE_GAIN_NSE:
                out.loc[i, "oracle_share_nse"] = r["d_nse"] / on
            if pd.notna(orr) and -orr > MIN_ORACLE_GAIN_RMSE * o["rmse_high_b"].iloc[0]:
                out.loc[i, "oracle_share_rmse_high"] = r["d_rmse_high"] / orr
    return out


# --------------------------------------------------------------------------- #
# Warning lead time
# --------------------------------------------------------------------------- #
def episode_starts(
    obs: pd.Series, threshold: float, step_h: float, separation_h: float = EPISODE_SEPARATION_H
) -> list[pd.Timestamp]:
    """Times at which the flow crosses the threshold after at least `separation_h` below it.

    obs: observed flow on a regular grid (NaN allowed). A crossing right after a short dip
    below the threshold belongs to the same episode (it would be "warned" trivially). The
    first crossing of the series counts only if the series shows the flow below the
    threshold for `separation_h` before it.
    """
    from llobregat.metrics import find_runs

    above = (obs > threshold).fillna(False).to_numpy()
    below = (obs <= threshold).to_numpy()
    sep = max(1, round(separation_h / step_h))
    starts = []
    prev_end = None
    for s, e in find_runs(above):
        ok = s >= sep and below[s - sep : s].all() if prev_end is None else s - prev_end - 1 >= sep
        if ok:
            starts.append(obs.index[s])
        prev_end = e
    return starts


def lead_times(
    pred: pd.DataFrame, folds: dict[str, dict], step_h: float, tolerance_h: float = 1.0
) -> pd.DataFrame:
    """One row per episode and arm/input: longest horizon at which the crossing was warned."""
    rows = []
    for f, df in pred.groupby("fold"):
        thr = folds[f]["warning"]
        target_t = df.index + pd.to_timedelta(df["h"], unit="h")
        obs = pd.Series(df["obs"].to_numpy(), index=target_t)
        obs = obs[~obs.index.duplicated()].sort_index()
        grid = pd.date_range(obs.index.min(), obs.index.max(), freq=pd.Timedelta(hours=step_h))
        crossings = episode_starts(obs.reindex(grid), thr, step_h)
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
    issued = pred.index[pred["quality"] == "as_issued"]
    if len(issued):
        meta["as_issued_span"] = [str(issued.min()), str(issued.max())]
    imp_file = out_dir / "importance.csv"
    if imp_file.exists():
        imp = pd.read_csv(imp_file)
        if "uses_future_rain" in imp:
            u = (
                imp[imp["arm"] != "no_rain"]
                .drop_duplicates(["fold", "h", "arm"])
                .groupby(["arm", "h"])["uses_future_rain"]
                .mean()
                .unstack("h")
            )
            meta["uses_future_rain"] = {
                "horizons": [f"{h:g}" for h in u.columns],
                "share": {arm: u.loc[arm].tolist() for arm in u.index},
            }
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
        f"training input: {meta['training_input']} (alternative: "
        f"{meta.get('alternative_training_input')}) · future rain from "
        f"+{meta.get('future_rain_min_h', 0):g} h · fingerprint {meta['fingerprint']}",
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
        if subset == "as_issued" and _overlaps_calibration(sc, meta):
            lines += [
                "> These rows fall in the window used to calibrate the error model: they are",
                "> not independent of the training of the rain model.",
                "",
            ]
        for key in FORECAST_INPUT:
            c = cmp[(cmp["subset"] == subset) & (cmp["a"] == label(*key))]
            if c.empty:
                continue
            diff = c[~c["same_model"].astype(bool)]
            nb = int(diff["n_blocks"].min()) if len(diff) else 0
            block = diff["block"].iloc[0] if len(diff) else "–"
            lines += [
                f"{label(*key)} − without rain (95 % interval, bootstrap by {block}, {nb} blocks):",
                "",
                "| | ΔNSE | ΔRMSE high flows (m³/s) | DM p | share of oracle gain |",
                "|---|---|---|---|---|",
            ]
            for _, r in c.iterrows():
                if r["same_model"]:
                    lines.append(
                        f"| +{r['h']:g} h | same model as without rain (no future "
                        "rain at this lead time) | | | |"
                    )
                    continue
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
    if "uses_future_rain" in meta:
        u = meta["uses_future_rain"]
        lines += [
            "## Future rain kept by the source selection (share of folds)",
            "",
            "| | " + " | ".join(f"+{h} h" for h in u["horizons"]) + " |",
            "|---|" + "---|" * len(u["horizons"]),
        ]
        for arm, vals in u["share"].items():
            name = {"rain": "With rain (clean training)", "alt": "Simulated-error training"}.get(
                arm, arm
            )
            lines.append(f"| {name} | " + " | ".join(f"{v:.0%}" for v in vals) + " |")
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


def _overlaps_calibration(sc: pd.DataFrame, meta: dict) -> bool:
    """True if the as-issued rows of this set lie in the error-model calibration window."""
    em = meta.get("error_model") or {}
    if "calibrate_end" not in em or "as_issued_span" not in meta:
        return False
    first, last = (pd.Timestamp(x) for x in meta["as_issued_span"])
    c0 = pd.Timestamp(em["calibrate_start"], tz="UTC")
    c1 = pd.Timestamp(em["calibrate_end"], tz="UTC") + pd.Timedelta(days=1)
    overlap = (min(last, c1) - max(first, c0)) / (last - first) if last > first else 0
    return overlap > 0.5
