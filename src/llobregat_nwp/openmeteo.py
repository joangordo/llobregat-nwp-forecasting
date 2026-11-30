"""Open-Meteo client: forecast rain per sub-basin, as issued or stitched.

Three endpoints, same parameters (https://open-meteo.com/en/docs):

  single runs          one run selected by its initialisation time (`run=`): the forecast
                       exactly as it was issued. Used to evaluate.
  historical forecast  past runs stitched into one continuous series (the first hours of
                       each run). Close to an analysis, NOT a forecast at 12-24 h: used only
                       to fit the bias correction and, optionally, to train.
  forecast             the latest run, for the live system.

`precipitation` is the sum over the preceding hour (mm), on a UTC hourly axis. One request
carries every point of the basin; the sub-basin value is the mean of its points.

Free for non-commercial use, no key, data under CC BY 4.0 (attribution: Open-Meteo and the
weather service of each model).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from llobregat_nwp.config import NWPModel, SubBasin

log = logging.getLogger("openmeteo")

SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
VARIABLE = "precipitation"

Getter = Callable[[str, dict], object]  # (url, params) -> parsed JSON


def utc(x) -> pd.Timestamp:
    """Timestamp in UTC (naive values are taken as UTC)."""
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


@dataclass
class Points:
    """Every grid point of the basin, with the sub-basin it belongs to."""

    lat: list[float]
    lon: list[float]
    subbasin: list[str]

    @classmethod
    def from_config(cls, subbasins: dict[str, SubBasin], names: list[str] | None = None) -> Points:
        lat, lon, sb = [], [], []
        for name, s in subbasins.items():
            if names is not None and name not in names:
                continue
            for la, lo in s.points:
                lat.append(la)
                lon.append(lo)
                sb.append(name)
        return cls(lat, lon, sb)

    def params(self) -> dict[str, str]:
        return {
            "latitude": ",".join(f"{v:.4f}" for v in self.lat),
            "longitude": ",".join(f"{v:.4f}" for v in self.lon),
        }


# Free tier: fewer than 10,000 calls a day, 5,000 an hour and 600 a minute. A request for
# n locations counts as about n calls.
CALLS_PER_HOUR = 4500  # a margin below 5,000


class DailyLimitReached(RuntimeError):
    """The daily quota is used up: stop and run the same command again tomorrow."""


def rate_limit_wait(text: str) -> float | None:
    """Seconds to wait after a 429, from Open-Meteo's reason. None: daily limit (stop)."""
    t = text.lower()
    if "daily" in t:
        return None
    if "hourly" in t:
        now = pd.Timestamp.now(tz="UTC")
        return (now.ceil("h") - now).total_seconds() + 60
    return 65.0  # minutely (or unspecified)


def pace_seconds(n_locations: int) -> float:
    """Pause between requests that keeps a long download under the hourly limit."""
    return n_locations * 3600 / CALLS_PER_HOUR


def http_get(url: str, params: dict, retries: int = 4, timeout: float = 60) -> object:
    """GET with retries. 5xx and network errors: back-off. 429: wait as Open-Meteo asks,
    or raise DailyLimitReached when the daily quota is used up."""
    import requests

    waits_429 = 0
    attempt = 0
    while True:
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                wait = rate_limit_wait(r.text)
                if wait is None:
                    raise DailyLimitReached(r.text[:200])
                waits_429 += 1
                if waits_429 > 3:
                    raise DailyLimitReached(
                        f"still limited after {waits_429 - 1} waits: {r.text[:200]}"
                    )
                log.warning("rate limit (%s): waiting %.0f s", r.text[:80], wait)
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}: {r.text[:200]}")
            if r.status_code >= 400:
                # A client error is not retried: the request itself is wrong
                raise ValueError(f"Open-Meteo {r.status_code}: {r.text[:300]}")
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            if attempt == retries:
                raise
            wait = 2**attempt * 5
            attempt += 1
            log.warning("%s (retry in %d s)", e, wait)
            time.sleep(wait)


def parse_response(payload: object, points: Points, variable: str = VARIABLE) -> pd.DataFrame:
    """Open-Meteo JSON -> hourly table (UTC, end of the hour) x sub-basin (mean of its points).

    With several locations Open-Meteo returns a list (one object per point, in the order
    requested); with one location, a single object.
    """
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(points.lat):
        raise ValueError(f"{len(items)} locations returned for {len(points.lat)} requested")
    cols = {}
    for i, item in enumerate(items):
        if isinstance(item, dict) and item.get("error"):
            raise ValueError(f"Open-Meteo error: {item.get('reason')}")
        hourly = item["hourly"]
        key = (
            variable
            if variable in hourly
            else next((k for k in hourly if k.startswith(variable)), None)
        )
        if key is None:
            raise ValueError(f"No {variable} in the response: {list(hourly)}")
        idx = pd.DatetimeIndex(pd.to_datetime(hourly["time"]), name="valid_time")
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        values = np.array([np.nan if v is None else v for v in hourly[key]], dtype=float)
        cols[i] = pd.Series(values, index=idx)
    wide = pd.DataFrame(cols)
    groups = pd.Series(points.subbasin)
    out = {}
    for name in dict.fromkeys(points.subbasin):
        members = list(groups.index[groups == name])
        # Mean of the points; NaN only if every point is missing (outside the model domain)
        out[name] = wide[members].mean(axis=1, skipna=True)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #
def single_run(
    model: NWPModel, init: pd.Timestamp, points: Points, get: Getter = http_get
) -> pd.DataFrame:
    """One run exactly as issued: hourly rain per sub-basin for its first `download_hours`."""
    init = utc(init)
    params = {
        **points.params(),
        "hourly": VARIABLE,
        "models": model.openmeteo,
        "run": init.strftime("%Y-%m-%dT%H:%M"),
        "forecast_hours": model.download_hours,
        "timezone": "GMT",
    }
    return parse_response(get(SINGLE_RUNS_URL, params), points)


def stitched(
    model: NWPModel, start: str, end: str, points: Points, get: Getter = http_get
) -> pd.DataFrame:
    """Continuous series of the Historical Forecast API (dates inclusive)."""
    params = {
        **points.params(),
        "hourly": VARIABLE,
        "models": model.openmeteo,
        "start_date": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(end).strftime("%Y-%m-%d"),
        "timezone": "GMT",
    }
    return parse_response(get(HISTORICAL_URL, params), points)


def latest(model: NWPModel, points: Points, get: Getter = http_get) -> pd.DataFrame:
    """Latest available run (live), from the current hour onwards."""
    params = {
        **points.params(),
        "hourly": VARIABLE,
        "models": model.openmeteo,
        "forecast_hours": model.download_hours,
        "timezone": "GMT",
    }
    return parse_response(get(FORECAST_URL, params), points)


# --------------------------------------------------------------------------- #
# Run times
# --------------------------------------------------------------------------- #
def run_times(model: NWPModel, start, end) -> pd.DatetimeIndex:
    """Nominal initialisation times of the model between two dates (UTC, inclusive)."""
    s, e = utc(start), utc(end)
    step = pd.Timedelta(hours=model.run_every_h)
    first = s.floor(step)
    if first < s:
        first += step
    return pd.date_range(first, e, freq=step)


def latest_usable_run(model: NWPModel, now: pd.Timestamp) -> pd.Timestamp:
    """Most recent nominal run that is usable at `now` (init + latency ≤ now)."""
    now = utc(now)
    step = pd.Timedelta(hours=model.run_every_h)
    return (now - pd.Timedelta(hours=model.latency_h)).floor(step)
