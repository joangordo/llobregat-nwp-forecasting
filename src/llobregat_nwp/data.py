"""Data of the experiment: the reference dataset, folds and settings, plus the observed rain.

Nothing of the reference system is rebuilt. The 30-min table (`dataset.parquet`), the folds
by hydrological year, the hold-out, the list of features kept after removing near-duplicates
and the tuned LightGBM parameters are read with the reference project's own code, so the
model without rain IS the published model and every arm sees exactly the same rows.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from llobregat_nwp.config import NWPConfig
from llobregat_nwp.future_rain import FeatureSpec

log = logging.getLogger("data")

OWN_FLOW = "q_now"
TARGET_PREFIX = "y_"


def target_column(h: float) -> str:
    return f"{TARGET_PREFIX}{h:g}h"


def observed_subbasin_column(sb: str) -> str:
    """30-min mean rain of the gauges of a sub-basin in the reference dataset."""
    return f"rain_sb_{sb}_sum_0p5h"


@dataclass
class Fold:
    name: str
    test_years: list[int]
    train: np.ndarray
    inner_train: np.ndarray
    inner_val: np.ndarray
    calib: np.ndarray
    test: np.ndarray

    @property
    def is_holdout(self) -> bool:
        return self.name == "final"


@dataclass
class Source:
    name: str
    data: pd.DataFrame
    folds: list[Fold]
    features: list[str]  # reference features (near-duplicates removed)
    lgbm_params: Callable[[float], dict]
    warning_quantile: float = 0.99
    warning_m3s: float | None = None
    resolution_min: int = 30

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.data.index)

    @property
    def step_h(self) -> float:
        return self.resolution_min / 60

    def fold(self, name: str) -> Fold:
        for f in self.folds:
            if f.name == name:
                return f
        raise KeyError(f"Unknown fold {name}: {[f.name for f in self.folds]}")

    @property
    def cv_folds(self) -> list[Fold]:
        return [f for f in self.folds if not f.is_holdout]

    @property
    def holdout_start(self) -> pd.Timestamp | None:
        for f in self.folds:
            if f.is_holdout:
                return self.index[np.flatnonzero(f.test)[0]]
        return None

    def observed_rain(self, subbasins: list[str]) -> pd.DataFrame:
        """30-min observed rain per sub-basin (mean of its gauges)."""
        cols = {sb: observed_subbasin_column(sb) for sb in subbasins}
        missing = [c for c in cols.values() if c not in self.data]
        if missing:
            raise KeyError(f"Not in the dataset: {missing}")
        return pd.DataFrame({sb: self.data[c] for sb, c in cols.items()}, index=self.index)

    def available_subbasins(self, candidates: list[str]) -> list[str]:
        return [sb for sb in candidates if observed_subbasin_column(sb) in self.data]


def feature_spec(cfg: NWPConfig, src: Source) -> FeatureSpec:
    names = cfg.features.subbasins or src.available_subbasins(list(cfg.subbasins))
    if not names:
        raise ValueError("No sub-basin has observed rain in the dataset")
    dropped = sorted(set(cfg.subbasins) - set(names))
    if dropped:
        log.info("Sub-basins without gauges in the dataset (not used): %s", dropped)
    return FeatureSpec(
        subbasins=names,
        areas={sb: cfg.subbasins[sb].area_km2 for sb in names},
        windows_h=list(cfg.features.windows_h),
        step_min=src.resolution_min,
        per_subbasin=cfg.features.per_subbasin,
        imax=cfg.features.basin_max_intensity,
    )


# --------------------------------------------------------------------------- #
# Reference project
# --------------------------------------------------------------------------- #
def from_project(cfg: NWPConfig) -> Source:
    from llobregat.config import load_station_config
    from llobregat.experiment import dataset_dir, dataset_folds, feature_columns, load_dataset
    from llobregat.probabilistic import lgbm_params_for

    project = cfg.project_path
    scfg = load_station_config(project / cfg.source.station_config)
    var = scfg.variant(cfg.source.variant)
    proc = project / cfg.source.processed
    data, _ = load_dataset(proc, scfg, var)
    folds = [
        Fold(
            f.name,
            [int(y) for y in f.fold.test_years],
            f.train,
            f.inner_train,
            f.inner_val,
            f.calib,
            f.test,
        )
        for f in dataset_folds(data, scfg, var)
    ]
    feats = feature_columns(data)
    sel = dataset_dir(proc, scfg, var) / "feature_analysis" / "feature_selection.csv"
    if sel.exists():
        keep = set(pd.read_csv(sel, encoding="utf-8-sig").query("keep == 1")["feature"])
        feats = [c for c in feats if c in keep]
    else:
        log.warning("Missing %s: every reference feature is used", sel)
    missing_h = [h for h in cfg.horizons_h if target_column(h) not in data]
    if missing_h:
        raise ValueError(f"The dataset has no target for {missing_h} h")
    return Source(
        name=f"{scfg.station_id}/{var.name}",
        data=data,
        folds=folds,
        features=feats,
        lgbm_params=lambda h: lgbm_params_for(proc, scfg, var, h),
        warning_quantile=scfg.thresholds.warning_quantile,
        warning_m3s=scfg.thresholds.warning_m3s,
        resolution_min=scfg.resolution_min,
    )


def check_holdout_window(cfg: NWPConfig, src: Source) -> None:
    """The error model may not be calibrated on hold-out days."""
    start = src.holdout_start
    if start is None:
        return
    end = pd.Timestamp(cfg.error_model.calibrate_end, tz="UTC") + pd.Timedelta(days=1)
    if end > start:
        raise ValueError(
            f"error_model.calibrate_end ({cfg.error_model.calibrate_end}) reaches the hold-out "
            f"({start:%Y-%m-%d}): calibrate on earlier days"
        )


def paths(cfg: NWPConfig) -> dict[str, Path]:
    out = cfg.out_path
    return {
        "root": out,
        "cv": out / "cv",
        "holdout": out / "holdout",
        "figures": out / "figures",
        "error_model": out / "error_model.json",
    }
