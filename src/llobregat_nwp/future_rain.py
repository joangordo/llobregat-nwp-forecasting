"""Future-rain features: the rain expected over each sub-basin in (t, t + w].

The row for issue time t gets, for every window w and sub-basin:

  fr_<sub-basin>_next_<w>h      rain expected in (t, t + w] (mm, sub-basin mean)
  fr_basin_next_<w>h            the same for the whole basin (mean weighted by area)
  fr_basin_imax_next_<w>h       highest 30-min basin rain in (t, t + w] (mm per 30 min)

The same columns come from three sources, so the models are directly comparable:

  series_features   a continuous 30-min series: the observed gauges (the oracle), the gauges
                    with a forecast-like error (training), or a stitched forecast
  run_features      the forecast runs as issued: row t only sees the latest run that was
                    available at t (init + latency ≤ t). This is the operational input.

Time convention (as the reference dataset): UTC, a 30-min value is labelled with the END of
its interval; an hourly forecast value labelled V is the rain of (V − 1 h, V].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PREFIX = "fr_"
META_COLS = ("nwp_init", "nwp_age_h")


def hlabel(h: float) -> str:
    return f"{h:g}h".replace(".", "p")


def feature_names(
    subbasins: list[str], windows_h: list[float], per_subbasin: bool, imax: bool
) -> list[str]:
    cols = []
    for w in windows_h:
        if per_subbasin:
            cols += [f"{PREFIX}{sb}_next_{hlabel(w)}" for sb in subbasins]
        cols.append(f"{PREFIX}basin_next_{hlabel(w)}")
        if imax:
            cols.append(f"{PREFIX}basin_imax_next_{hlabel(w)}")
    return cols


def window_of(col: str) -> float:
    """Window (h) of a future-rain column."""
    w = col.rsplit("_next_", 1)[1].removesuffix("h").replace("p", ".")
    return float(w)


def columns_for_horizon(cols: list[str], h: float) -> list[str]:
    """Future-rain columns a model for horizon h may use: windows up to h.

    Rain that falls after t + h cannot change the flow at t + h. The shortest window is
    always kept, so that every horizon has some future rain.
    """
    fr = [c for c in cols if c.startswith(PREFIX)]
    if not fr:
        return []
    shortest = min(window_of(c) for c in fr)
    return [c for c in fr if window_of(c) <= h + 1e-9 or window_of(c) == shortest]


@dataclass
class FeatureSpec:
    subbasins: list[str]
    areas: dict[str, float]
    windows_h: list[float]
    step_min: int = 30
    per_subbasin: bool = True
    imax: bool = True

    @property
    def step_h(self) -> float:
        return self.step_min / 60

    def steps(self, h: float) -> int:
        return round(h / self.step_h)

    @property
    def max_steps(self) -> int:
        return self.steps(max(self.windows_h))

    @property
    def names(self) -> list[str]:
        return feature_names(self.subbasins, self.windows_h, self.per_subbasin, self.imax)

    def weights(self) -> np.ndarray:
        w = np.array([self.areas[s] for s in self.subbasins], dtype=float)
        return w / w.sum()


# --------------------------------------------------------------------------- #
# Window sums on a future axis
# --------------------------------------------------------------------------- #
MAX_MISSING = 0.5  # a window sum is NaN if more than half of its values are missing


def _cumsums(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative sums with a leading zero: C[j] = sum of x[0..j-1] (NaN counted apart)."""
    valid = np.isfinite(x)
    c = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))])
    n = np.concatenate([[0], np.cumsum(~valid)])
    return c, n


def _future_sum(c, nmiss, start: np.ndarray, n: int, length: int) -> np.ndarray:
    """Sum of x[start+1 .. start+n] (positions on the series), NaN outside or too sparse.

    `start` is the position of the issue time: the window begins after it.
    """
    lo, hi = start + 1, start + n + 1  # C[hi] - C[lo] = x[lo..hi-1]
    ok = (lo >= 0) & (hi <= length)
    out = np.full(len(start), np.nan)
    lo_, hi_ = lo[ok], hi[ok]
    s = c[hi_] - c[lo_]
    miss = nmiss[hi_] - nmiss[lo_]
    s[miss > MAX_MISSING * n] = np.nan
    out[ok] = s
    return out


def _future_max(x: np.ndarray, start: np.ndarray, n: int) -> np.ndarray:
    """Max of x[start+1 .. start+n] (NaN ignored), NaN outside the series."""
    roll = pd.Series(x).rolling(n, min_periods=1).max().to_numpy()
    end = start + n
    out = np.full(len(start), np.nan)
    ok = (start + 1 >= 0) & (end < len(x))
    out[ok] = roll[end[ok]]
    return out


def _assemble(
    sums: dict[float, np.ndarray],
    maxima: dict[float, np.ndarray],
    spec: FeatureSpec,
    index: pd.Index,
) -> pd.DataFrame:
    """sums[w]: (rows, sub-basins); maxima[w]: (rows,) basin max. -> feature table."""
    w_area = spec.weights()
    cols: dict[str, np.ndarray] = {}
    for w in spec.windows_h:
        s = sums[w]
        if spec.per_subbasin:
            for j, sb in enumerate(spec.subbasins):
                cols[f"{PREFIX}{sb}_next_{hlabel(w)}"] = s[:, j]
        ok = np.isfinite(s)
        wsum = (ok * w_area).sum(axis=1)
        basin = np.where(
            wsum > 0, np.nansum(s * w_area, axis=1) / np.where(wsum > 0, wsum, 1), np.nan
        )
        cols[f"{PREFIX}basin_next_{hlabel(w)}"] = basin
        if spec.imax:
            cols[f"{PREFIX}basin_imax_next_{hlabel(w)}"] = maxima[w]
    return pd.DataFrame(cols, index=index).astype("float32")


def _basin_series(x: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Area-weighted basin mean of a (time, sub-basin) array, ignoring missing sub-basins."""
    w = spec.weights()
    ok = np.isfinite(x)
    wsum = (ok * w).sum(axis=1)
    return np.where(wsum > 0, np.nansum(x * w, axis=1) / np.where(wsum > 0, wsum, 1), np.nan)


# --------------------------------------------------------------------------- #
# From a continuous series (observed, perturbed observed or stitched forecast)
# --------------------------------------------------------------------------- #
def series_features(
    rain: pd.DataFrame,
    spec: FeatureSpec,
    shift_steps: np.ndarray | None = None,
    amplitude: np.ndarray | None = None,
) -> pd.DataFrame:
    """Future-rain features from a 30-min series per sub-basin on the dataset grid.

    shift_steps (rows,): the future seen by row i starts at i + shift (timing error).
    amplitude (rows, sub-basins): multiplicative error of each sub-basin.
    Without them, row i sees exactly the rain of (t_i, t_i + w] (the oracle).
    """
    x = rain[spec.subbasins].to_numpy(dtype=float)
    n_rows = len(x)
    start = np.arange(n_rows) + (0 if shift_steps is None else np.asarray(shift_steps, int))
    amp = np.ones((n_rows, len(spec.subbasins))) if amplitude is None else np.asarray(amplitude)
    sums: dict[float, np.ndarray] = {}
    maxima: dict[float, np.ndarray] = {}
    cs = [_cumsums(x[:, j]) for j in range(x.shape[1])]
    if spec.imax:
        # The maximum is taken on the basin series scaled by the mean amplitude of the row
        basin = _basin_series(x, spec)
        amp_basin = amp @ spec.weights()
    for w in spec.windows_h:
        n = spec.steps(w)
        s = np.column_stack([_future_sum(c, m, start, n, n_rows) for c, m in cs])
        sums[w] = s * amp
        if spec.imax:
            maxima[w] = _future_max(basin, start, n) * amp_basin
    return _assemble(sums, maxima, spec, rain.index)


# --------------------------------------------------------------------------- #
# From the runs as issued
# --------------------------------------------------------------------------- #
def half_hourly(values: np.ndarray) -> np.ndarray:
    """Hourly sums (end of hour) -> 30-min values: each hour split evenly in two halves.

    values[k] is the rain of (init + k h, init + (k+1) h]; the result r[m] is the rain of
    (init + m·30 min, init + (m+1)·30 min].
    """
    return np.repeat(np.asarray(values, dtype=float) / 2.0, 2)


def run_features(
    runs: pd.DataFrame,
    index: pd.DatetimeIndex,
    spec: FeatureSpec,
    latency_h: float,
    max_age_h: float,
    scale: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Features from the archived runs: row t uses the latest run with init + latency ≤ t.

    runs: long table (init, valid_time, one column per sub-basin), hourly rain.
    max_age_h: a run older than this at time t is not used (missing cycles) -> NaN.
    scale: bias factor per sub-basin.
    Also returns nwp_init and nwp_age_h (not model inputs).
    """
    out = pd.DataFrame(np.nan, index=index, columns=spec.names, dtype="float32")
    out["nwp_init"] = pd.NaT
    out["nwp_age_h"] = np.nan
    if runs.empty:
        out["nwp_init"] = pd.to_datetime(out["nwp_init"], utc=True)
        return out
    step = pd.Timedelta(minutes=spec.step_min)
    runs = runs.copy()
    runs["init"] = pd.to_datetime(runs["init"], utc=True)
    runs["valid_time"] = pd.to_datetime(runs["valid_time"], utc=True)
    inits = pd.DatetimeIndex(runs["init"].drop_duplicates().sort_values())
    t = pd.DatetimeIndex(index)
    if t.tz is None:
        raise ValueError("The dataset index must be in UTC")
    lat = pd.Timedelta(hours=latency_h)
    j = inits.searchsorted(t - lat, side="right") - 1
    has = j >= 0
    init_of = pd.DatetimeIndex(inits[np.clip(j, 0, None)]).where(has)
    age = np.asarray((t - init_of) / pd.Timedelta(hours=1))
    usable = has & (age <= max_age_h)
    scale = scale or {}
    fac = np.array([scale.get(s, 1.0) for s in spec.subbasins])
    by_init = dict(tuple(runs.groupby("init", sort=False)))
    rows_of = pd.Series(np.flatnonzero(usable)).groupby(np.asarray(j)[usable]).agg(list)
    names = spec.names
    block = np.full((len(index), len(names)), np.nan, dtype="float32")
    for jj, rows in rows_of.items():
        init = inits[jj]
        run = by_init[init].sort_values("valid_time")
        vt = pd.DatetimeIndex(run["valid_time"])
        # Hours of the run on a regular axis from init: hour k is (init + k h, init + (k+1) h]
        k = np.round((vt - init) / pd.Timedelta(hours=1)).astype(int) - 1
        n_h = int(k.max()) + 1 if len(k) else 0
        hourly = np.full((n_h, len(spec.subbasins)), np.nan)
        keep = k >= 0
        hourly[k[keep]] = run[spec.subbasins].to_numpy(dtype=float)[keep]
        x = np.column_stack([half_hourly(hourly[:, i]) for i in range(len(spec.subbasins))])
        x = x * fac
        rows = np.asarray(rows)
        # Position of t on the run axis: x[m] is the rain of (init + m·Δ, init + (m+1)·Δ],
        # so the first value after t is x[p] with p = (t − init)/Δ; as a "start" index for
        # _future_sum (which begins at start + 1) that is p − 1.
        p = np.round((t[rows] - init) / step).astype(int).to_numpy() - 1
        sums, maxima = {}, {}
        cs = [_cumsums(x[:, i]) for i in range(x.shape[1])]
        basin = _basin_series(x, spec) if spec.imax else None
        for w in spec.windows_h:
            n = spec.steps(w)
            sums[w] = np.column_stack([_future_sum(c, m, p, n, len(x)) for c, m in cs])
            if spec.imax:
                maxima[w] = _future_max(basin, p, n)
        block[rows] = _assemble(sums, maxima, spec, pd.RangeIndex(len(rows))).to_numpy()
    out[names] = block
    out["nwp_init"] = init_of.where(usable)
    out["nwp_age_h"] = np.where(usable, age, np.nan)
    return out


def run_age_limit(run_every_h: float, latency_h: float) -> float:
    """Oldest run accepted at a time t: one missing cycle is tolerated, two are not."""
    return latency_h + 2 * run_every_h


# --------------------------------------------------------------------------- #
# Hourly (stitched) forecast -> 30-min grid
# --------------------------------------------------------------------------- #
def hourly_to_grid(hourly: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly sums labelled at the end of the hour -> 30-min values on the dataset grid."""
    if hourly.empty:
        return pd.DataFrame(np.nan, index=grid, columns=hourly.columns)
    h = hourly.copy()
    if h.index.tz is None:
        h.index = h.index.tz_localize("UTC")
    hour_end = pd.DatetimeIndex(grid).ceil("h")
    return pd.DataFrame(h.reindex(hour_end).to_numpy() / 2.0, index=grid, columns=h.columns)
