"""Settings of the experiment (configs/nwp.yaml), validated with Pydantic."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

TrainingInput = Literal["perturbed_obs", "obs", "nwp"]


class SourceConfig(BaseModel):
    """Where the reference project (llobregat-flood-forecasting) and its data are."""

    project_dir: str = "../llobregat-flood-forecasting"
    station_config: str = "configs/stations/sant_joan_despi.yaml"
    variant: str = "long"
    processed: str = "data/processed"


class SubBasin(BaseModel):
    """Grid points where the forecast is read; the sub-basin rain is their mean."""

    area_km2: float = Field(gt=0)
    points: list[tuple[float, float]]  # (latitude, longitude)

    @field_validator("points")
    @classmethod
    def _points(cls, v: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if not v:
            raise ValueError("A sub-basin needs at least one point")
        for lat, lon in v:
            if not (40 < lat < 43 and 0 < lon < 3.5):
                raise ValueError(f"Point outside Catalonia: {(lat, lon)}")
        return v


class NWPModel(BaseModel):
    """A numerical weather prediction model as served by Open-Meteo."""

    openmeteo: str  # value of the `models=` parameter
    label: str
    run_every_h: int = Field(gt=0)  # one run every N hours (00 UTC, N, 2N...)
    # Hours from the nominal run time until the run can be used. A run initialised at 00 UTC
    # is used from 00 UTC + latency_h onwards; never before (no look-ahead).
    latency_h: float = Field(ge=0)
    download_hours: int = Field(48, gt=0)  # lead times stored per run
    single_runs_from: str | None = None  # first run archived as issued (Open-Meteo)
    stitched_from: str | None = None  # first day of the Historical Forecast API


class FeatureConfig(BaseModel):
    windows_h: list[float] = Field(default_factory=lambda: [1, 3, 6, 12, 24])
    per_subbasin: bool = True
    basin_max_intensity: bool = True
    # Sub-basins used: those with observed rain in the reference dataset (needed for the
    # oracle and for training on observed rain). `null` = all that have observations.
    subbasins: list[str] | None = None


class ErrorModel(BaseModel):
    """Error added to the observed rain to imitate a forecast when training.

    Each issue time gets one timing error (the whole future shifted by δ ~ N(0, shift_sd_h))
    and each sub-basin one amplitude factor (log-normal, mean 1); the observed series is first
    smoothed with a centred moving average (a 9-km model does not resolve the peaks of the
    gauges). The three numbers are estimated with `llobregat-nwp calibrate-error`.
    """

    shift_sd_h: float = Field(2.0, ge=0)
    log_amp_sd: float = Field(0.6, ge=0)
    smooth_h: float = Field(3.0, ge=0)
    seed: int = 0
    # Window where real (as issued) forecasts are compared with the gauges. It must end
    # before the hold-out starts.
    calibrate_start: str = "2024-03-14"
    calibrate_end: str = "2024-09-30"


class EvaluationConfig(BaseModel):
    n_boot: int = Field(1000, ge=10)
    seed: int = 0
    level: float = Field(0.95, gt=0, lt=1)


class NWPConfig(BaseModel):
    source: SourceConfig = Field(default_factory=SourceConfig)
    outputs: str = "outputs"
    nwp_dir: str = "data/nwp"
    horizons_h: list[float] = Field(default_factory=lambda: [1, 3, 6, 12, 24])
    subbasins: dict[str, SubBasin]
    models: dict[str, NWPModel]
    main_model: str = "ecmwf_ifs"
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    # How the rain model sees the future rain during training (see README, "Design"):
    # the main model and, optionally, an alternative trained another way
    training_input: TrainingInput = "obs"
    alternative_training_input: TrainingInput | None = "perturbed_obs"
    # Below this lead time the rain model is the model without rain (no future rain)
    future_rain_min_h: float = Field(6.0, ge=0)
    bias_correction: Literal["none", "scaling"] = "scaling"
    error_model: ErrorModel = Field(default_factory=ErrorModel)
    keep_future_rain: bool = True  # False: the source selection may drop the future rain
    max_rounds: int = Field(3000, ge=10)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    root: Path = Field(default=Path("."), exclude=True)

    @model_validator(mode="after")
    def _check(self) -> NWPConfig:
        if self.main_model not in self.models:
            raise ValueError(f"main_model {self.main_model!r} is not in models")
        if self.alternative_training_input == self.training_input:
            raise ValueError("alternative_training_input must differ from training_input")
        if max(self.features.windows_h) < max(self.horizons_h):
            raise ValueError("The longest window must cover the longest horizon")
        if self.features.subbasins:
            unknown = set(self.features.subbasins) - set(self.subbasins)
            if unknown:
                raise ValueError(f"Unknown sub-basins in features: {sorted(unknown)}")
        return self

    # ------------------------------------------------------------------ #
    @property
    def max_lead_h(self) -> float:
        return max(self.features.windows_h)

    def path(self, *parts: str) -> Path:
        return (self.root / Path(*parts)).resolve()

    @property
    def nwp_path(self) -> Path:
        return self.path(self.nwp_dir)

    @property
    def out_path(self) -> Path:
        return self.path(self.outputs)

    @property
    def project_path(self) -> Path:
        return self.path(self.source.project_dir)


def load_config(path: str | Path) -> NWPConfig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = NWPConfig.model_validate(data)
    # Relative paths are relative to the repository root (the parent of configs/)
    cfg.root = path.resolve().parent.parent if path.parent.name == "configs" else Path(".")
    return cfg
