"""Synthetic basin with the columns of the reference dataset, and synthetic forecasts.

Used by the tests and by `llobregat-nwp demo`: the whole experiment runs end to end without
the ACA data (which cannot be redistributed) and without calling Open-Meteo.

The basin is built so that a rainfall forecast CAN help: floods come mostly from rain over
the lower sub-basin, which reaches the outlet in about 3 h, so at 3-12 h the flood has not
started yet when the forecast is issued. The forecasts are the true rain with timing and
amplitude errors and some missed storms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llobregat_nwp.data import Fold, Source, observed_subbasin_column
from llobregat_nwp.openmeteo import utc

SUBBASINS = ("alt_llobregat", "baix_llobregat")


def _route(rain: np.ndarray, delay: int, k: float, n: int) -> np.ndarray:
    kernel = np.exp(-np.arange(int(8 * k)) / k)
    out = np.convolve(rain, kernel)[:n]
    return np.concatenate([np.zeros(delay), out[: n - delay]])


def synthetic_rain(index: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(index)
    years = n / (365.25 * 48)
    rain = np.zeros((n, len(SUBBASINS)))
    for _ in range(int(40 * years)):
        t0 = rng.integers(0, n - 48)
        dur = int(rng.integers(4, 24))
        w = rng.uniform(0.2, 1.0, len(SUBBASINS))
        rain[t0 : t0 + dur] += rng.gamma(2, 1.0, size=(dur, 1)) * w * rng.uniform(0.5, 4)
    # Hourly blocks with equal halves, as the forecasts are hourly
    rain[1::2] = rain[0::2][: len(rain[1::2])]
    return pd.DataFrame(rain, index=index, columns=list(SUBBASINS))


def synthetic_dataset(start: str = "2017-10-01", years: int = 7, seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=int(years * 365.25 * 48), freq="30min", tz="UTC")
    n = len(idx)
    rng = np.random.default_rng(seed + 1)
    rain = synthetic_rain(idx, seed)
    upper = _route(rain["alt_llobregat"].to_numpy(), delay=20, k=30, n=n)
    lower = _route(rain["baix_llobregat"].to_numpy(), delay=6, k=6, n=n)
    season = 1 + 0.5 * np.cos(2 * np.pi * (idx.day_of_year.to_numpy() - 30) / 365.25)
    up = np.clip(5 * season + 1.5 * _route(rain["alt_llobregat"].to_numpy(), 4, 30, n), 0.05, None)
    q = np.clip(8 * season + 1.2 * upper + 6.0 * lower + rng.normal(0, 0.3, n), 0.05, None)
    for _ in range(int(5 * years)):
        t0 = rng.integers(0, n - 40)
        q[t0 : t0 + rng.integers(1, 20)] = np.nan
    qs, ups = pd.Series(q, index=idx), pd.Series(up, index=idx)
    df = pd.DataFrame(index=idx)
    df["q_now"] = qs
    for lag in (0.5, 1, 2, 3, 6, 12, 24):
        df[f"q_lag_{lag:g}h".replace(".", "p")] = qs.shift(round(2 * lag))
    df["q_diff_1h"] = qs - qs.shift(2)
    df["q_mean_6h"] = qs.rolling(12, min_periods=1).mean()
    df["q_max_6h"] = qs.rolling(12, min_periods=1).max()
    for lag in (0, 2, 4, 6, 8):
        df[f"up_balsareny_lag_{lag}h"] = ups.shift(2 * lag)
    for sb in SUBBASINS:
        r = rain[sb]
        df[observed_subbasin_column(sb)] = r
        for w in (3, 6, 24):
            df[f"rain_sb_{sb}_sum_{w}h"] = r.rolling(2 * w, min_periods=1).sum()
    basin = rain.mean(axis=1)
    df["api_kd0p9"] = basin.ewm(alpha=0.002).mean()
    angle = 2 * np.pi * (idx.day_of_year.to_numpy() - 1) / 365.25
    df["doy_sin"], df["doy_cos"] = np.sin(angle), np.cos(angle)
    for h in (1, 3, 6, 12, 24):
        df[f"y_{h}h"] = qs.shift(-2 * h)
    return df.astype("float32")


def synthetic_source(years: int = 7, seed: int = 0, n_outer_folds: int = 2) -> Source:
    """Source with folds built by the reference project's validation code."""
    from llobregat.config import ValidationConfig
    from llobregat.validation import make_folds

    data = synthetic_dataset(years=years, seed=seed)
    vcfg = ValidationConfig(
        n_outer_folds=n_outer_folds, holdout_years=1, inner_val_years=1, calibration_years=1
    )
    observed = data.index[data["q_now"].notna()]
    pos = data.index.get_indexer(observed)
    folds = []
    for f in make_folds(pd.DatetimeIndex(observed), vcfg):
        masks = {}
        for name in ("train", "inner_train", "inner_val", "calib", "test"):
            m = np.zeros(len(data), dtype=bool)
            m[pos] = getattr(f, name)
            masks[name] = m
        folds.append(Fold(f.name, [int(y) for y in f.test_years], **masks))
    feats = [c for c in data.columns if not c.startswith("y_")]
    params = {
        "objective": "regression",
        "learning_rate": 0.1,
        "num_leaves": 15,
        "min_data_in_leaf": 50,
        "verbose": -1,
        "seed": 0,
        "deterministic": True,
        "force_row_wise": True,
    }
    return Source("synthetic", data, folds, feats, lambda h: dict(params))


# --------------------------------------------------------------------------- #
# Synthetic forecasts
# --------------------------------------------------------------------------- #
def _hourly(rain_30: pd.DataFrame) -> pd.DataFrame:
    return rain_30.resample("h", label="right", closed="right").sum(min_count=1)


def synthetic_runs(
    rain_30: pd.DataFrame,
    start,
    run_every_h: int = 6,
    hours: int = 48,
    shift_sd_h: float = 2.0,
    log_amp_sd: float = 0.5,
    p_miss: float = 0.15,
    bias: float = 0.8,
    seed: int = 0,
) -> pd.DataFrame:
    """Runs as issued (long table): the true hourly rain, shifted, scaled, sometimes missed.

    `bias` < 1 imitates a model that underestimates the gauges (corrected by the scaling).
    """
    rng = np.random.default_rng(seed)
    hourly = _hourly(rain_30)
    end = hourly.index[-1] - pd.Timedelta(hours=hours)
    inits = pd.date_range(utc(start).ceil(f"{run_every_h}h"), end, freq=f"{run_every_h}h")
    parts = []
    for init in inits:
        shift = round(rng.normal(0, shift_sd_h))
        valid = pd.date_range(init + pd.Timedelta(hours=1), periods=hours, freq="h")
        src = hourly.reindex(valid - pd.Timedelta(hours=shift)).to_numpy()
        amp = np.exp(rng.normal(-(log_amp_sd**2) / 2, log_amp_sd, src.shape[1]))
        values = np.nan_to_num(src) * amp * bias
        if rng.random() < p_miss:
            values[:] = 0.0
        part = pd.DataFrame(values, columns=hourly.columns)
        part.insert(0, "valid_time", valid)
        part.insert(0, "init", init)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def synthetic_stitched(
    rain_30: pd.DataFrame, start, bias: float = 0.8, seed: int = 0
) -> pd.DataFrame:
    """Continuous 'stitched' series: nearly the truth (short-lead forecasts)."""
    rng = np.random.default_rng(seed + 7)
    hourly = _hourly(rain_30)
    hourly = hourly[hourly.index >= utc(start)]
    noise = np.exp(rng.normal(0, 0.3, hourly.shape))
    return hourly * noise * bias


def synthetic_config(root, horizons=(1, 3, 6, 12, 24), max_rounds: int = 300, n_boot: int = 200):
    """Settings for the synthetic basin (two sub-basins, one forecast model)."""
    from pathlib import Path

    from llobregat_nwp.config import NWPConfig

    cfg = NWPConfig.model_validate(
        {
            "outputs": "outputs",
            "nwp_dir": "data/nwp",
            "horizons_h": list(horizons),
            "subbasins": {
                "alt_llobregat": {"area_km2": 900, "points": [[42.2, 1.9]]},
                "baix_llobregat": {"area_km2": 500, "points": [[41.45, 1.95]]},
            },
            "models": {
                "ecmwf_ifs": {
                    "openmeteo": "ecmwf_ifs",
                    "label": "synthetic",
                    "run_every_h": 6,
                    "latency_h": 7,
                }
            },
            "max_rounds": max_rounds,
            "evaluation": {"n_boot": n_boot},
        }
    )
    cfg.root = Path(root)
    return cfg


def synthetic_forecasts(
    src: Source, seed: int = 0, runs_years: float = 2.5, stitched_years: float = 4.5
):
    """Runs as issued for the last `runs_years` and a stitched series for `stitched_years`."""
    from llobregat_nwp.experiment import Forecasts

    rain = src.observed_rain(list(SUBBASINS))
    end = src.index[-1]
    runs = synthetic_runs(rain, end - pd.Timedelta(days=365.25 * runs_years), seed=seed)
    st = synthetic_stitched(rain, end - pd.Timedelta(days=365.25 * stitched_years), seed=seed)
    return Forecasts(runs=runs, stitched=st, latency_h=7, max_age_h=19)
