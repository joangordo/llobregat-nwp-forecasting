"""The experiment: the same model with and without future rain, on the same rows.

Arms (same folds, same training years, same procedure; only the inputs change):

  no_rain   the reference model: what is known at time t
  rain      + future rain, trained on `training_input` (the clean observed rain). Tested with
            the REAL forecast as issued ("nwp": the main result) and with the observed rain
            ("obs": the oracle, the most a rainfall forecast could add)
  alt       + future rain, trained on `alternative_training_input` (the observed rain with
            a forecast-like error), tested with the real forecast: the other way of training

Below `future_rain_min_h` the rain models are not trained: their forecasts are those of the
model without rain (the forecast has no skill at those lead times).

All arms of a fold and horizon are scored on exactly the same rows: test rows with the
current and future flow observed and with every input available.

Test input "nwp": the latest run usable at t (init + latency ≤ t). In the cross-validation
years before March 2024 there are no archived runs as issued, so the stitched series is used
there and flagged (quality = "stitched"; optimistic). The hold-out uses runs as issued only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from llobregat_nwp import errors as E
from llobregat_nwp.config import ErrorModel, NWPConfig
from llobregat_nwp.data import OWN_FLOW, Fold, Source, feature_spec, target_column
from llobregat_nwp.future_rain import (
    PREFIX,
    FeatureSpec,
    columns_for_horizon,
    hlabel,
    hourly_to_grid,
    run_age_limit,
    run_features,
    series_features,
)
from llobregat_nwp.models import fit_point, uses_future_rain

log = logging.getLogger("experiment")

ARMS = ("no_rain", "rain", "oracle")
HIGH_FLOW_QUANTILE = 0.95


@dataclass
class Forecasts:
    """Archived forecast rain of the main model (both may be empty)."""

    runs: pd.DataFrame  # long table: init, valid_time, sub-basins (hourly mm)
    stitched: pd.DataFrame  # hourly mm, index valid_time (UTC)
    latency_h: float
    max_age_h: float


@dataclass
class Inputs:
    """Future-rain features of every source, on the dataset index."""

    spec: FeatureSpec
    obs: pd.DataFrame
    perturbed: pd.DataFrame
    error_model: ErrorModel
    cache: dict = field(default_factory=dict)


def thresholds(q_train: pd.Series, src: Source) -> dict[str, float]:
    """As the reference project: from the training years of the fold only."""
    return {
        "high": float(q_train.quantile(HIGH_FLOW_QUANTILE)),
        "warning": float(src.warning_m3s or q_train.quantile(src.warning_quantile)),
    }


def build_inputs(src: Source, spec: FeatureSpec, em: ErrorModel) -> Inputs:
    rain = src.observed_rain(spec.subbasins)
    t0 = time.perf_counter()
    obs = series_features(rain, spec)
    pert = E.perturbed_features(rain, spec, em)
    log.info("observed and perturbed future rain: %.1f s", time.perf_counter() - t0)
    return Inputs(spec, obs, pert, em)


def nwp_inputs(
    src: Source, inp: Inputs, fc: Forecasts, fold: Fold, cfg: NWPConfig
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, float]]:
    """Forecast features of a fold: (test input, training input or None, bias factors)."""
    spec, idx = inp.spec, src.index
    grid = hourly_to_grid(fc.stitched, idx)[spec.subbasins] if not fc.stitched.empty else None
    scale: dict[str, float] = {}
    if cfg.bias_correction == "scaling" and grid is not None:
        scale = E.scaling_factors(grid, src.observed_rain(spec.subbasins), fold.train)
    test_rows = np.flatnonzero(fold.test)
    issued = run_features(fc.runs, idx[test_rows], spec, fc.latency_h, fc.max_age_h, scale)
    test = pd.DataFrame(np.nan, index=idx, columns=spec.names, dtype="float32")
    test.iloc[test_rows] = issued[spec.names].to_numpy()
    quality = pd.Series(pd.NA, index=idx, dtype="string")
    has = issued[f"{PREFIX}basin_next_{hlabel(min(spec.windows_h))}"].notna().to_numpy()
    quality.iloc[test_rows[has]] = "as_issued"
    stitched_feats = None
    if grid is not None:
        stitched_feats = series_features(E.apply_scaling(grid, scale), spec)
        if not fold.is_holdout:  # never in the hold-out: only runs as issued are honest
            fill = test_rows[~has]
            ok = stitched_feats.iloc[fill][f"{PREFIX}basin_next_{hlabel(min(spec.windows_h))}"]
            fill = fill[ok.notna().to_numpy()]
            test.iloc[fill] = stitched_feats.iloc[fill][spec.names].to_numpy()
            quality.iloc[fill] = "stitched"
    test["quality"] = quality
    train = stitched_feats if cfg.training_input == "nwp" else None
    if cfg.training_input == "nwp" and train is None:
        raise ValueError("training_input = nwp needs the stitched series (download-stitched)")
    return test, train, scale


def _train_input(inp: Inputs, kind: str, nwp_train: pd.DataFrame | None) -> pd.DataFrame:
    if kind == "obs":
        return inp.obs
    if kind == "perturbed_obs":
        return inp.perturbed
    if kind == "nwp":
        return nwp_train
    raise ValueError(kind)


def run_fold(
    src: Source,
    cfg: NWPConfig,
    inp: Inputs,
    fc: Forecasts,
    fold: Fold,
    horizons: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Every arm and horizon of a fold. Returns (predictions, importance, fold info)."""
    data, idx = src.data, src.index
    q = data[OWN_FLOW]
    nwp_test, nwp_train, scale = nwp_inputs(src, inp, fc, fold, cfg)
    spec = inp.spec
    short = f"{PREFIX}basin_next_{hlabel(min(spec.windows_h))}"
    masks = {k: getattr(fold, k) for k in ("train", "inner_train", "inner_val")}
    thr = thresholds(q[fold.train], src)
    preds, imps = [], []
    for h in horizons or cfg.horizons_h:
        y = data[target_column(h)]
        fr_cols = columns_for_horizon(spec.names, h)
        rows = (
            fold.test
            & q.notna().to_numpy()
            & y.notna().to_numpy()
            & nwp_test[short].notna().to_numpy()
            & inp.obs[short].notna().to_numpy()
        )
        n = int(rows.sum())
        if n == 0:
            log.warning("%s %g h: no common test rows", fold.name, h)
            continue
        ref = data[src.features]
        q_rows = q[rows].to_numpy()
        base = pd.DataFrame(
            {
                "fold": fold.name,
                "h": h,
                "obs": y[rows].to_numpy(),
                "q_now": q_rows,
                "quality": nwp_test.loc[rows, "quality"].to_numpy(),
            },
            index=idx[rows],
        )
        arms = {
            "no_rain": (None, [("none", None)]),
            "rain": (cfg.training_input, [("nwp", nwp_test), ("obs", inp.obs)]),
        }
        if cfg.alternative_training_input:
            arms["alt"] = (cfg.alternative_training_input, [("nwp", nwp_test)])
        with_rain = h >= cfg.future_rain_min_h - 1e-9
        no_rain_pred = None
        for arm, (train_kind, tests) in arms.items():
            t0 = time.perf_counter()
            if train_kind is not None and not with_rain:
                # Below future_rain_min_h the model with rain IS the model without rain
                for name, _ in tests:
                    preds.append(base.assign(arm=arm, input=name, **no_rain_pred))
                continue
            if train_kind is None:
                X = ref
            else:
                fr_train = _train_input(inp, train_kind, nwp_train)
                X = pd.concat([ref, fr_train[fr_cols]], axis=1)
            model = fit_point(
                X, y, q, masks, src.lgbm_params(h), cfg.max_rounds, cfg.keep_future_rain
            )
            for name, fr_test in tests:
                Xt = (
                    ref[rows]
                    if fr_test is None
                    else pd.concat([ref[rows], fr_test.loc[rows, fr_cols].astype(float)], axis=1)
                )
                p = model.predict(Xt, q_rows)
                if train_kind is None:
                    no_rain_pred = p
                preds.append(base.assign(arm=arm, input=name, **p))
            used = uses_future_rain(model)
            imps.append(
                model.importance.assign(fold=fold.name, h=h, arm=arm, uses_future_rain=used)
            )
            log.info(
                "%s %g h %s: %d rows, %d columns kept, future rain %s (%.0f s)",
                fold.name,
                h,
                arm,
                n,
                len(model.lgbm_cols),
                "used" if used else "dropped",
                time.perf_counter() - t0,
            )
    info = {
        "fold": fold.name,
        "test_years": fold.test_years,
        "scale": scale,
        **thr,
        "rows_as_issued": int((nwp_test["quality"] == "as_issued").sum()),
        "rows_stitched": int((nwp_test["quality"] == "stitched").sum()),
    }
    pred = pd.concat(preds) if preds else pd.DataFrame()
    pred.index.name = "time"
    return pred, (pd.concat(imps, ignore_index=True) if imps else pd.DataFrame()), info


# --------------------------------------------------------------------------- #
# Whole sets
# --------------------------------------------------------------------------- #
def fingerprint(cfg: NWPConfig, src: Source) -> str:
    payload = cfg.model_dump(mode="json")
    payload["source_name"] = src.name
    payload["n_rows"] = len(src.data)
    payload["features"] = src.features
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def run_set(
    src: Source,
    cfg: NWPConfig,
    fc: Forecasts,
    out_dir: Path,
    which: str,
    force: bool = False,
    horizons: list[float] | None = None,
) -> pd.DataFrame:
    """which: 'cv' (every outer fold) or 'holdout' (the final fold, evaluated once)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = fingerprint(cfg, src)
    lock = out_dir / "holdout.lock"
    if which == "holdout":
        if lock.exists() and not force:
            raise SystemExit(
                f"The hold-out was already evaluated ({lock.read_text(encoding='utf-8').strip()}). "
                "It is evaluated once; use --force only to reproduce it (it is recorded)."
            )
        folds = [f for f in src.folds if f.is_holdout]
    else:
        folds = src.cv_folds
    spec = feature_spec(cfg, src)
    em = load_error_model(cfg)
    inp = build_inputs(src, spec, em)
    preds, imps, infos = [], [], []
    for fold in folds:
        p, imp, info = run_fold(src, cfg, inp, fc, fold, horizons)
        preds.append(p)
        imps.append(imp)
        infos.append(info)
    pred = pd.concat(preds)
    pred.to_parquet(out_dir / "predictions.parquet")
    pd.concat(imps, ignore_index=True).to_csv(out_dir / "importance.csv", index=False)
    meta = {
        "set": which,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "fingerprint": fp,
        "source": src.name,
        "training_input": cfg.training_input,
        "alternative_training_input": cfg.alternative_training_input,
        "future_rain_min_h": cfg.future_rain_min_h,
        "main_model": cfg.main_model,
        "error_model": em.model_dump(),
        "subbasins": spec.subbasins,
        "folds": infos,
    }
    (out_dir / "run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    if which == "holdout":
        note = f"{meta['created']} fingerprint {fp}" + (" (forced)" if force else "")
        with open(lock, "a", encoding="utf-8") as f:
            f.write(note + "\n")
    return pred


def load_error_model(cfg: NWPConfig) -> ErrorModel:
    """The calibrated error model if `calibrate-error` was run; the configured one otherwise."""
    f = cfg.out_path / "error_model.json"
    if f.exists():
        return ErrorModel.model_validate(json.loads(f.read_text(encoding="utf-8"))["params"])
    log.warning("No calibrated error model (%s): using the configured values", f)
    return cfg.error_model


def load_forecasts(cfg: NWPConfig, model: str | None = None) -> Forecasts:
    from llobregat_nwp import store

    model = model or cfg.main_model
    m = cfg.models[model]
    return Forecasts(
        runs=store.load_runs(cfg, model),
        stitched=store.load_stitched(cfg, model),
        latency_h=m.latency_h,
        max_age_h=run_age_limit(m.run_every_h, m.latency_h),
    )


# --------------------------------------------------------------------------- #
# Calibration of the error model
# --------------------------------------------------------------------------- #
def calibrate_error_model(src: Source, cfg: NWPConfig, fc: Forecasts) -> dict:
    """Estimate the error model on the calibration window (runs as issued vs gauges).

    The bias factors come from the stitched series BEFORE the window, so the window only
    measures the error of the forecast. The window must end before the hold-out.
    """
    from llobregat_nwp.data import check_holdout_window

    check_holdout_window(cfg, src)
    em = cfg.error_model
    spec = feature_spec(cfg, src)
    idx = src.index
    start = pd.Timestamp(em.calibrate_start, tz="UTC")
    end = pd.Timestamp(em.calibrate_end, tz="UTC") + pd.Timedelta(days=1)
    win = (idx >= start) & (idx < end)
    if not win.any():
        raise ValueError("The calibration window is outside the dataset")
    rain = src.observed_rain(spec.subbasins)
    scale: dict[str, float] = {}
    if cfg.bias_correction == "scaling" and not fc.stitched.empty:
        grid = hourly_to_grid(fc.stitched, idx)[spec.subbasins]
        scale = E.scaling_factors(grid, rain, idx < start)
    nwp = run_features(fc.runs, idx[win], spec, fc.latency_h, fc.max_age_h, scale)
    cal = E.calibrate(rain[win], nwp, spec, em)
    result = {
        "params": cal.params.model_dump(),
        "target": cal.target,
        "achieved": cal.achieved,
        "at_grid_edge": cal.at_edge,
        "scale": scale,
        "window": [em.calibrate_start, em.calibrate_end],
        "rows_with_forecast": int(nwp[spec.names[0]].notna().sum()),
    }
    out = cfg.out_path
    out.mkdir(parents=True, exist_ok=True)
    (out / "error_model.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    cal.table.to_csv(out / "error_model_grid.csv", index=False)
    return result
