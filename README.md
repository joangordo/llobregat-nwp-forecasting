# Llobregat NWP Forecasting

[![CI](https://github.com/joangordo/llobregat-nwp-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/joangordo/llobregat-nwp-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**English** · [Català](README.ca.md)

**Does a rainfall forecast improve streamflow forecasts for the Llobregat River?** This
repository adds numerical weather prediction (NWP) rainfall to the forecasting system of
[llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
(Sant Joan Despí, Barcelona, 1 to 24 hours ahead) and compares the same model **with and
without** the forecast rain, on the same rows, folds and hold-out.

> **Status: design frozen, results pending.** The code runs end to end (the figures below
> come from a synthetic basin, not from the river). Real results will be added after the
> cross-validation, and the hold-out (October 2024 – September 2026) will be evaluated once.

## Why

The reference system has one documented limitation: forecast peaks arrive late and low
beyond a few hours, because many floods at Sant Joan Despí are caused by rain over the lower
basin, only 1.5–4 h upstream. Once the rain has fallen it is too late to anticipate them;
the only earlier signal is a rainfall forecast.

## The experiment

Three arms, same training years (2001 onwards), same features, same procedure (LightGBM +
Ridge with source selection, exactly as the reference). Only the inputs change:

| Arm | Future rain in training | Future rain at test | What it measures |
|---|---|---|---|
| **Without rain** | – | – | the published model |
| **With rain** | observed rain with a forecast-like error | the **real forecast as issued** | what a real forecast adds (**the main result**) |
| With rain, observed input | same model | observed rain | how much is lost to forecast error |
| Oracle | observed rain | observed rain | the most any rainfall forecast could add (upper bound) |
| Clean-trained, forecast input | observed rain | the real forecast | the other way of training the rain model |

The headline numbers are the **difference with rain − without rain** at each lead time,
with a 95 % block-bootstrap interval (blocks = months) and a Diebold–Mariano test, the
**share of the oracle gain** that the real forecast recovers, and the **warning lead time**
per flood episode.

![Synthetic demo: skill by lead time](docs/figures/demo_skill_by_horizon.png)

*Synthetic basin (`llobregat-nwp demo`), for illustration only: the floods are built to come
from future rain, so the gain is larger than it will be on the river.*

## Rainfall forecasts

From [Open-Meteo](https://open-meteo.com) (free for non-commercial use, no key, data under
CC BY 4.0), read at 3–4 points per sub-basin and averaged:

| Model | Resolution | Runs | Archived as issued | Stitched archive | Role |
|---|---|---|---|---|---|
| ECMWF IFS HRES | 9 km | 00 and 12 UTC (the only ones archived as issued) | from March 2024 | from 2018 | **main**: covers the whole hold-out with real forecasts |
| Météo-France AROME France HD | 1.5 km | every 3 h | from April 2026 | from November 2022 | second experiment: convective storms |

Dates as documented by Open-Meteo; `llobregat-nwp check-sources` confirms them and checks
that every sub-basin is inside each model's domain.

## Design

**No look-ahead.** At issue time *t* the model only sees the latest run that was available
at *t*: initialisation time + latency ≤ *t* (7 h for IFS, 3 h for AROME). A run older than
latency + two cycles is not used. For IFS only the 00 and 12 UTC runs are archived as
issued, so the experiment (and the live system, to match it) uses those two. Tests check that a later run can never change the
features of an earlier time.

**Runs as issued vs stitched.** Open-Meteo's Historical Forecast API stitches the first hours
of each run into a continuous series: that is almost an analysis, not a 12–24 h forecast.
So:

- the **hold-out** uses runs as issued only; rows without one are dropped from every arm;
- in the cross-validation years before March 2024 the stitched series fills in and is
  flagged (`quality = stitched`); every table is also given for the as-issued rows alone;
- the stitched series is used to fit the **bias correction** (one factor per sub-basin,
  forecast total → gauge total, on the training years of each fold).

**Training on a forecast that did not exist yet.** Forecasts as issued only start in 2024,
but the model without rain learns from 2001–2023. To keep the training years identical (so
the only difference between arms is the future rain), the rain model learns from the
**observed rain with a forecast-like error**: the gauges are smoothed, the whole future of
each issue time is shifted by a random timing error and each sub-basin is multiplied by a
random amplitude factor. The three error parameters are estimated with `calibrate-error`,
by matching the error of the real IFS runs against the gauges from March to September 2024,
before the hold-out (the code refuses a window that reaches it). Two alternatives can be
selected in `configs/nwp.yaml`: `obs` (no error) and `nwp` (the stitched forecasts, only
from 2018).

**Features.** For each sub-basin with gauges (upper Llobregat, Cardener, Anoia, lower
Llobregat), the rain expected in (t, t + w] for w = 1, 3, 6, 12, 24 h, the same for the
whole basin, and the highest 30-min basin rain. A model for horizon h uses windows up to h:
rain after t + h cannot change the flow at t + h. The future rain goes through the same
source selection as every other source (on the inner validation years): where it does not
help, it is dropped from LightGBM and Ridge and the model falls back to the one without
rain. The summary reports in how many folds it was kept at each horizon.

**Evaluation details.** A warning episode starts when the flow crosses the warning threshold
after at least 24 h below it (a crossing after a short dip is the same episode). The
bootstrap uses monthly blocks for the whole record and weekly blocks for the as-issued
subset, which only spans a few months. In the cross-validation, the as-issued rows (March–
September 2024) are also the window where the error model is calibrated, so they are not
independent; the summary says so.

**Cross-validation, first run (December 2026).** With the forecast always kept, the model
with rain improved +12 h and +24 h (ΔNSE +0.04 and +0.09, high-flow RMSE −7 and −12 m³/s)
but was worse at +3 h. The calibrated error was at the top of the grid (timing error
6 h): the 00/12 UTC IFS runs, used 7–19 h after their start, have almost no skill for the
next 3–6 h of basin rain. Hence the selection of the future rain and the wider calibration
grid (timing and smoothing up to 12 h).

## Quick start

```bash
uv sync
uv run pytest
uv run llobregat-nwp demo            # whole pipeline on a synthetic basin (~3 min)
```

With the reference project next to this one and its dataset built
(`uv run llobregat build-dataset --variant long` and `analyse-features` there):

```bash
uv run llobregat-nwp check-sources
uv run llobregat-nwp download-stitched --models ecmwf_ifs     # ~9 requests
uv run llobregat-nwp download-runs --models ecmwf_ifs         # 2 runs/day since March 2024, resumable
uv run llobregat-nwp calibrate-error
uv run llobregat-nwp run --set cv
uv run llobregat-nwp evaluate --set cv
uv run llobregat-nwp figures --set cv
uv run llobregat-nwp run --set holdout                        # once; locked afterwards
uv run llobregat-nwp evaluate --set holdout
```

Or `scripts/run_all.sh` (`scripts\run_all.bat` on Windows). Open-Meteo counts a request for
n points as about n calls, and the free tier allows 10,000 calls a day and 5,000 an hour. With
16 points per run (4 sub-basins) that is about 600 runs a day, so the ~2,000 IFS runs since
March 2024 take 3–4 days. The download paces itself below the hourly limit, stops cleanly at
the daily one and continues where it stopped when run again; runs that Open-Meteo reports
as not available are remembered and not requested again.

## Repository layout

```
src/llobregat_nwp/
  openmeteo.py     Open-Meteo requests (runs as issued, stitched, latest) and parsing
  store.py         local archive of the runs (Parquet) and resumable downloads
  future_rain.py   future-rain features from a series or from the runs as issued
  errors.py        forecast-like error, its calibration, and the bias correction
  data.py          dataset, folds and settings of the reference project
  models.py        LightGBM + Ridge with source selection (reference procedure)
  experiment.py    the three arms on the same rows; locked hold-out
  evaluate.py      scores, paired comparison, oracle share, warning lead times
  figures.py       skill by lead time and episodes
  synthetic.py     synthetic basin and forecasts for the tests and the demo
configs/nwp.yaml   sub-basin points, forecast models, training input, error model
.github/workflows  CI, and an hourly archive of the latest runs (backup)
```

## Limitations (known before the results)

- Only about 2.5 years of forecasts as issued exist; the hold-out (2 years) is the only
  fully honest test, and it is short for rare floods.
- 9-km IFS does not resolve convective cells; AROME HD (1.5 km) is archived as issued only
  from April 2026, so it can only be scored on part of the hold-out.
- The forecast-like error is a simple model (one timing and one amplitude error per issue
  time). If the real forecast errs differently, the rain model may trust it too much or
  too little; the "observed input" row shows how large that effect is.
- Point forecasts only: the prediction intervals and pre-alert of the reference are not
  yet recomputed with rain.

## Data and credits

Code: MIT. Weather forecasts: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), from ECMWF
and Météo-France. Flows and rain gauges: [Agència Catalana de l'Aigua](https://aca.gencat.cat),
read through the reference project (not redistributed here).

Not an official warning system. For official information, see the ACA and Protecció Civil
de Catalunya.

## Citation

See [CITATION.cff](CITATION.cff).
