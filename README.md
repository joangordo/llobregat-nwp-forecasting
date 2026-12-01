# Llobregat NWP Forecasting

[![CI](https://github.com/joangordo/llobregat-nwp-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/joangordo/llobregat-nwp-forecasting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**English** · [Català](README.ca.md)

**Does a rainfall forecast improve streamflow forecasts for the Llobregat River?** This
repository adds numerical weather prediction (NWP) rainfall from ECMWF to the forecasting
system of [llobregat-flood-forecasting](https://github.com/joangordo/llobregat-flood-forecasting)
(Sant Joan Despí, Barcelona, 1 to 24 hours ahead) and compares the same model **with and
without** the forecast rain, on the same rows, folds and hold-out.

**Short answer (cross-validation 2020–2024):** yes, but only from +6 h and modestly with real
forecasts. The bigger limit is the model itself: even with the *observed* future rain
it reaches about half of the largest peaks.

> **Status: closed.** Design frozen in December 2026 on the cross-validation. The hold-out
> (October 2024 – September 2026) is evaluated once, when the archive of forecasts as issued
> is complete; the final tables are in [docs/results.md](docs/results.md).

## Findings

Development runs of the cross-validation (5 hydrological years, 2020–2024; the final
configuration differs only as described in [How the design was decided](#how-the-design-was-decided)):

| NSE | +6 h | +12 h | +24 h |
|---|---|---|---|
| Without rain (the published model) | 0.821 | 0.663 | 0.424 |
| **With forecast rain** | **0.838** | **0.727** | **0.580** |
| Oracle (observed future rain) | 0.857 | 0.751 | 0.583 |

- **With forecast rain − without rain:** ΔNSE +0.018, +0.064 and +0.156 at +6, +12 and +24 h;
  RMSE on high flows −4, −12 and −22 m³/s (95 % block-bootstrap intervals exclude zero).
- **Caveat:** before March 2024 no forecast as issued exists, so most of these rows use the
  stitched forecast series, close to an analysis. That flatters the forecast. On the
  only rows with real forecasts (March–September 2024) the gain at +6 and +12 h is similar
  (NSE 0.30 → 0.41 and 0.04 → 0.27), but those months hold essentially one large flood
  (April 2024) and the intervals are wide.
- **Warnings:** of 19 episodes above the warning threshold, the forecast rain warned 32 %
  at least 3 h ahead, against 11 % without rain (oracle: 63 %).
- **At +1 and +3 h the rain does not help:** not even the oracle improved, and the
  forecast made +3 h slightly worse. The final model uses no future rain below +6 h.
- **The real bottleneck:** with perfect future rain the model still misses about half of the
  largest peaks and rises late (figure below). The trees cannot predict above the flows
  seen in training, and 9 rain gauges miss convective storms. A better rain
  forecast alone cannot fix that.

![Cross-validation: skill by lead time](docs/figures/dev/skill_by_horizon_cv.png)

![April 2024 flood, forecasts issued 6 h ahead](docs/figures/dev/episode_cv_20240429.png)

*Development run. "Clean-trained, forecast input" in these figures is the final "With
forecast rain" model.*

## The experiment

Same training years (2001–2023 at most), same reference features, same procedure
(LightGBM + Ridge with source selection, exactly as the reference). Only the inputs change:

| Model | Future rain in training | Future rain at test | What it measures |
|---|---|---|---|
| **Without rain** | – | – | the published model |
| **With forecast rain** | observed rain | the **real forecast as issued** | what a real forecast adds (**main result**) |
| Oracle | same model | observed rain | the most a rainfall forecast could add |
| Trained with simulated error | observed rain + forecast-like error | the real forecast | the alternative way of training |

Reported per lead time: the difference with rain − without rain with a 95 % block-bootstrap
interval and a Diebold–Mariano test, the share of the oracle gain that the real forecast
recovers, and the warning lead time per flood episode.

## Rainfall forecasts

From [Open-Meteo](https://open-meteo.com) (free for non-commercial use, no key, data under
CC BY 4.0), read at 4 points per sub-basin and averaged:

| Model | Resolution | Runs used | Archived as issued | Stitched archive | Role |
|---|---|---|---|---|---|
| ECMWF IFS HRES | 9 km | 00 and 12 UTC (the only ones archived as issued) | from March 2024 | from 2018 | **main**: covers the whole hold-out |
| Météo-France AROME France HD | 1.5 km | every 3 h | from April 2026 | from November 2022 | configured, not used (too short an archive) |

## Design

**No look-ahead.** At issue time *t* the model only sees the latest run that was available
at *t*: initialisation time + latency ≤ *t* (7 h for IFS). With 00/12 UTC runs the
forecast in use is 7–19 h old. Tests check that a later run can never change the features
of an earlier time.

**Runs as issued vs stitched.** Open-Meteo's Historical Forecast API stitches the first hours
of each run into one series: almost an analysis, not a 12–24 h forecast. So the hold-out
uses runs as issued only (rows without one are dropped from every model). In the
cross-validation years before March 2024 the stitched series fills in and is flagged, and
every table is also given for the as-issued rows alone. The stitched series also fits the
bias correction (one factor per sub-basin, forecast total → gauge total, training years of
each fold; the gauges measured 70–88 % of the IFS rain, which overestimates).

**Features.** For each sub-basin with gauges (upper Llobregat, Cardener, Anoia, lower
Llobregat), the rain expected in (t, t + w] for w = 1, 3, 6, 12, 24 h, the same for the
whole basin, and the highest 30-min basin rain. A model for horizon h uses windows up to h
(rain after t + h cannot change the flow at t + h) and only from +6 h.

**Evaluation.** All models are scored on exactly the same rows. A warning episode starts
when the flow crosses the warning threshold after at least 24 h below it. The bootstrap
uses monthly blocks for the whole record and weekly blocks for the short as-issued subset.

### How the design was decided

Every decision below was taken on the cross-validation and on the calibration statistics,
before the hold-out was opened:

1. **IFS skill by window.** Real IFS runs against the gauges (March–September 2024): rank
   correlation of the basin rain −0.13 for the next 3 h, 0.09 for 6 h, 0.30 for 12 h and
   0.43 for 24 h. Hence **no future rain below +6 h** (at +3 h it made the forecast worse,
   and not even the oracle helped).
2. **Training on clean observed rain.** The first design trained the rain model on the
   observed rain with a calibrated forecast-like error (timing error σ = 6 h), so that it
   would not over-trust the forecast. It learned to almost ignore it: at +24 h it reached
   NSE 0.49, against 0.58 for the same model trained on clean rain and given the same real
   forecast. It is kept as the alternative.
3. **Future rain always kept from +6 h.** Letting the source selection decide was unstable
   (it kept useless rain at 1–3 h and dropped it at 24 h in one fold).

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
uv run llobregat-nwp download-stitched --models ecmwf_ifs
uv run llobregat-nwp download-runs --models ecmwf_ifs         # resumable, see below
uv run llobregat-nwp calibrate-error                          # for the alternative model
uv run llobregat-nwp run --set cv
uv run llobregat-nwp evaluate --set cv
uv run llobregat-nwp figures --set cv
uv run llobregat-nwp run --set holdout                        # once; locked afterwards
uv run llobregat-nwp evaluate --set holdout
uv run llobregat-nwp figures --set holdout
uv run llobregat-nwp report                                   # docs/results.md
```

Or `scripts/run_all.sh` (`scripts\run_all.bat` on Windows). Open-Meteo counts a request for
n points as about n calls; the free tier allows 10,000 a day. With 16 points per run that is
about 600 runs a day, so the ~2,000 IFS runs since March 2024 take 3–4 days. The download
paces itself, stops cleanly at the daily limit and continues where it stopped.

## Next steps

The cross-validation points away from the rain forecast and towards the model:

1. **Hybrid model.** A conceptual hourly rainfall–runoff model (GR4H or HBV) driven by
   observed and forecast rain, with LightGBM correcting its error. The physics lets the
   simulated hydrograph go above the training range, which the trees cannot do.
2. **Denser rain.** A variant from 2009 with the 32 Meteocat (XEMA) stations: first check
   whether the oracle reaches the peaks with them.
3. **Probabilistic warnings** at 6–24 h (probability of exceeding the threshold) from the
   ECMWF ensemble, instead of a point forecast that smooths the peaks.

## Limitations

- Only about 2.5 years of forecasts as issued exist; the hold-out is the only fully honest
  test, and two years hold few floods.
- 9-km IFS runs every 12 h do not resolve convective cells nor their timing.
- Point forecasts only: the prediction intervals and pre-alert of the reference are not
  recomputed with rain.

## Data and credits

Code: MIT. Weather forecasts: [Open-Meteo](https://open-meteo.com) (CC BY 4.0), from ECMWF
and Météo-France. Flows and rain gauges: [Agència Catalana de l'Aigua](https://aca.gencat.cat),
read through the reference project (not redistributed here).

Not an official warning system. For official information, see the ACA and Protecció Civil
de Catalunya.

## Citation

See [CITATION.cff](CITATION.cff).
