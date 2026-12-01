"""Forecast-like error for the observed rain, and the bias correction of the forecasts.

Why: archived forecasts as issued only exist from March 2024 (ECMWF IFS), while the model
without rain is trained on 2001-2023. To train the rain model on the same years (so that the
only difference between the two models is the future rain), it sees the OBSERVED future rain
with an error that imitates a real forecast. At test time it receives the real forecast.

Error model, per issue time t: the whole future is shifted by δ_t ~ N(0, shift_sd) (timing
error) and each sub-basin is multiplied by a_t ~ log-normal with mean 1 (amplitude error), after
smoothing the gauges with a centred moving average (a 9-km model does not resolve the peaks
measured by a gauge). The three parameters are estimated by matching the error of real
forecasts against the gauges in a calibration window before the hold-out.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from llobregat_nwp.config import ErrorModel
from llobregat_nwp.future_rain import PREFIX, FeatureSpec, hlabel, series_features

log = logging.getLogger("errors")


def smooth(rain: pd.DataFrame, hours: float, step_min: int = 30) -> pd.DataFrame:
    n = max(1, round(hours * 60 / step_min))
    if n <= 1:
        return rain
    return rain.rolling(n, center=True, min_periods=1).mean()


def perturbed_features(
    rain: pd.DataFrame, spec: FeatureSpec, em: ErrorModel, seed: int | None = None
) -> pd.DataFrame:
    """Future-rain features of the observed rain with a forecast-like error."""
    rng = np.random.default_rng(em.seed if seed is None else seed)
    n = len(rain)
    shift = np.rint(rng.normal(0, em.shift_sd_h, n) / spec.step_h).astype(int)
    s = em.log_amp_sd
    amp = np.exp(rng.normal(-(s**2) / 2, s, (n, len(spec.subbasins))))
    return series_features(smooth(rain, em.smooth_h, spec.step_min), spec, shift, amp)


# --------------------------------------------------------------------------- #
# Calibration against real forecasts
# --------------------------------------------------------------------------- #
CAL_WINDOWS_H = (3, 6, 12, 24)
MIN_RAIN_MM = 0.5


def error_stats(pred: pd.DataFrame, obs: pd.DataFrame, windows=CAL_WINDOWS_H) -> dict[str, float]:
    """Mean absolute error and rank correlation of the basin rain, per window.

    Only rows where it rained or was forecast to rain (≥ 0.5 mm) count: dry hours would
    dominate and say nothing about the error during storms.
    """
    out = {}
    for w in windows:
        c = f"{PREFIX}basin_next_{hlabel(w)}"
        if c not in pred or c not in obs:
            continue
        p, o = pred[c].to_numpy(float), obs[c].reindex(pred.index).to_numpy(float)
        ok = np.isfinite(p) & np.isfinite(o) & ((p >= MIN_RAIN_MM) | (o >= MIN_RAIN_MM))
        if ok.sum() < 20:
            continue
        out[f"mae_{w:g}h"] = float(np.mean(np.abs(p[ok] - o[ok])))
        out[f"corr_{w:g}h"] = float(pd.Series(p[ok]).corr(pd.Series(o[ok]), method="spearman"))
    return out


def _distance(a: dict[str, float], b: dict[str, float]) -> float:
    d = 0.0
    for k, v in b.items():
        if k not in a:
            continue
        d += abs(np.log(max(a[k], 1e-6) / max(v, 1e-6))) if k.startswith("mae") else abs(a[k] - v)
    return d


@dataclass
class Calibration:
    params: ErrorModel
    target: dict[str, float]
    achieved: dict[str, float]
    table: pd.DataFrame
    at_edge: list[str] = field(default_factory=list)  # parameters at the top of their grid


def calibrate(
    rain_obs: pd.DataFrame,
    nwp_features: pd.DataFrame,
    spec: FeatureSpec,
    base: ErrorModel,
    shift_grid=(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 12.0),
    amp_grid=(0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5),
    smooth_grid=(0.0, 3.0, 6.0, 9.0, 12.0),
    n_seeds: int = 3,
) -> Calibration:
    """Choose the error parameters whose perturbed gauges err like the real forecasts.

    rain_obs and nwp_features must cover the calibration window only. The real error is
    measured on the rows that have a forecast; the perturbed one on the same rows.
    """
    rows = nwp_features.index[nwp_features[f"{PREFIX}basin_next_{hlabel(6)}"].notna()]
    obs_f = series_features(rain_obs, spec)
    target = error_stats(nwp_features.loc[rows], obs_f)
    if not target:
        raise ValueError("Too few rainy forecast rows to calibrate the error model")
    records = []
    for sh, am, sm in itertools.product(shift_grid, amp_grid, smooth_grid):
        em = base.model_copy(update={"shift_sd_h": sh, "log_amp_sd": am, "smooth_h": sm})
        stats = [
            error_stats(perturbed_features(rain_obs, spec, em, seed=k).loc[rows], obs_f)
            for k in range(n_seeds)
        ]
        mean = {k: float(np.mean([s[k] for s in stats if k in s])) for k in target}
        records.append(
            {
                "shift_sd_h": sh,
                "log_amp_sd": am,
                "smooth_h": sm,
                "distance": _distance(mean, target),
                **mean,
            }
        )
    table = pd.DataFrame(records).sort_values("distance").reset_index(drop=True)
    best = table.iloc[0]
    params = base.model_copy(
        update={k: float(best[k]) for k in ("shift_sd_h", "log_amp_sd", "smooth_h")}
    )
    achieved = {k: float(best[k]) for k in target}
    grids = {"shift_sd_h": shift_grid, "log_amp_sd": amp_grid, "smooth_h": smooth_grid}
    at_edge = [k for k, g in grids.items() if len(g) > 1 and float(best[k]) >= max(g)]
    log.info("error model: %s (distance %.3f)", params, best["distance"])
    if at_edge:
        log.warning("At the top of its grid: %s. The optimum may lie beyond it.", at_edge)
    return Calibration(params, target, achieved, table, at_edge)


# --------------------------------------------------------------------------- #
# Bias correction
# --------------------------------------------------------------------------- #
MIN_TOTAL_MM = 50.0


def scaling_factors(
    nwp_30min: pd.DataFrame,
    obs_30min: pd.DataFrame,
    mask: np.ndarray | None = None,
    bounds: tuple[float, float] = (0.33, 3.0),
) -> dict[str, float]:
    """Factor per sub-basin = observed total / forecast total, on rows where both exist.

    Fitted on the training rows of each fold only. Factor 1 if there is too little rain.
    """
    out = {}
    for sb in obs_30min.columns:
        if sb not in nwp_30min:
            continue
        o = obs_30min[sb].to_numpy(float)
        p = nwp_30min[sb].reindex(obs_30min.index).to_numpy(float)
        ok = np.isfinite(o) & np.isfinite(p)
        if mask is not None:
            ok &= np.asarray(mask, bool)
        so, sp = o[ok].sum(), p[ok].sum()
        out[sb] = float(np.clip(so / sp, *bounds)) if min(so, sp) >= MIN_TOTAL_MM else 1.0
    return out


def apply_scaling(rain: pd.DataFrame, factors: dict[str, float]) -> pd.DataFrame:
    return rain.mul(pd.Series({c: factors.get(c, 1.0) for c in rain.columns}), axis=1)
