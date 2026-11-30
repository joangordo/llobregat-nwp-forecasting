"""Local archive of forecast rain (data/nwp/<model>/), and the resumable downloads.

  runs/<YYYY-MM>.parquet     runs as issued: init, valid_time, one column per sub-basin
                             (hourly rain in mm, sum over the hour that ends at valid_time)
  stitched/<YYYY>.parquet    continuous series of the Historical Forecast API

Downloads skip what is already stored, so they can be stopped and run again.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from llobregat_nwp import openmeteo as om
from llobregat_nwp.config import NWPConfig

log = logging.getLogger("store")


def model_dir(cfg: NWPConfig, model: str) -> Path:
    return cfg.nwp_path / model


# --------------------------------------------------------------------------- #
# Runs as issued
# --------------------------------------------------------------------------- #
def _runs_file(cfg: NWPConfig, model: str, init: pd.Timestamp) -> Path:
    return model_dir(cfg, model) / "runs" / f"{init:%Y-%m}.parquet"


def _to_long(run: pd.DataFrame, init: pd.Timestamp) -> pd.DataFrame:
    df = run.copy()
    df.index.name = "valid_time"
    df = df.reset_index()
    df.insert(0, "init", init)
    return df


def save_runs(cfg: NWPConfig, model: str, runs: dict[pd.Timestamp, pd.DataFrame]) -> None:
    """Add runs to the monthly files (a run already stored is replaced)."""
    by_file: dict[Path, list[pd.DataFrame]] = {}
    for init, run in runs.items():
        by_file.setdefault(_runs_file(cfg, model, init), []).append(_to_long(run, init))
    for f, parts in by_file.items():
        new = pd.concat(parts, ignore_index=True)
        if f.exists():
            old = pd.read_parquet(f)
            old = old[~old["init"].isin(new["init"].unique())]
            new = pd.concat([old, new], ignore_index=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        new.sort_values(["init", "valid_time"]).to_parquet(f, index=False)


def load_runs(cfg: NWPConfig, model: str, start=None, end=None) -> pd.DataFrame:
    """Every stored run (long table). Empty table if there is none."""
    files = sorted((model_dir(cfg, model) / "runs").glob("*.parquet"))
    if not files:
        return pd.DataFrame(columns=["init", "valid_time"])
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if start is not None:
        df = df[df["init"] >= om.utc(start)]
    if end is not None:
        df = df[df["init"] <= om.utc(end)]
    return df.reset_index(drop=True)


def stored_inits(cfg: NWPConfig, model: str) -> set[pd.Timestamp]:
    files = sorted((model_dir(cfg, model) / "runs").glob("*.parquet"))
    out: set[pd.Timestamp] = set()
    for f in files:
        out |= set(pd.read_parquet(f, columns=["init"])["init"].unique())
    return out


def download_runs(
    cfg: NWPConfig,
    model: str,
    start,
    end,
    get: om.Getter = om.http_get,
    pause_s: float = 1.0,
    flush_every: int = 40,
) -> int:
    """Download the runs between two dates that are not stored yet. Returns how many."""
    m = cfg.models[model]
    if m.single_runs_from is not None:
        start = max(om.utc(start), om.utc(m.single_runs_from))
    points = om.Points.from_config(cfg.subbasins)
    have = stored_inits(cfg, model)
    todo = [t for t in om.run_times(m, start, end) if t not in have]
    log.info("%s: %d runs to download", model, len(todo))
    batch: dict[pd.Timestamp, pd.DataFrame] = {}
    done = 0
    for i, init in enumerate(todo, 1):
        try:
            batch[init] = om.single_run(m, init, points, get)
        except ValueError as e:  # run not archived (e.g. a missing cycle): keep going
            log.warning("%s %s: %s", model, init, e)
            continue
        if len(batch) >= flush_every or i == len(todo):
            save_runs(cfg, model, batch)
            done += len(batch)
            log.info("%s: %d / %d", model, i, len(todo))
            batch = {}
        if pause_s:
            time.sleep(pause_s)
    if batch:
        save_runs(cfg, model, batch)
        done += len(batch)
    return done


# --------------------------------------------------------------------------- #
# Stitched series
# --------------------------------------------------------------------------- #
def load_stitched(cfg: NWPConfig, model: str) -> pd.DataFrame:
    files = sorted((model_dir(cfg, model) / "stitched").glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
    return df[~df.index.duplicated(keep="last")]


def download_stitched(
    cfg: NWPConfig, model: str, start, end, get: om.Getter = om.http_get, pause_s: float = 1.0
) -> int:
    """Download the continuous series year by year (a year already stored is skipped)."""
    m = cfg.models[model]
    if m.stitched_from is not None:
        start = max(pd.Timestamp(start), pd.Timestamp(m.stitched_from))
    points = om.Points.from_config(cfg.subbasins)
    out_dir = model_dir(cfg, model) / "stitched"
    out_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    n = 0
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        f = out_dir / f"{year}.parquet"
        s = max(pd.Timestamp(start), pd.Timestamp(f"{year}-01-01"))
        e = min(pd.Timestamp(end), pd.Timestamp(f"{year}-12-31"))
        complete = e < today - pd.Timedelta(days=3)
        if f.exists() and complete:
            continue
        df = om.stitched(m, s, e, points, get)
        df.to_parquet(f)
        n += 1
        log.info("%s stitched %d: %d hours", model, year, len(df))
        if pause_s:
            time.sleep(pause_s)
    return n
