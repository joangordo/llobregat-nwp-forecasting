import numpy as np
import pandas as pd
import pytest

from llobregat_nwp.future_rain import (
    FeatureSpec,
    columns_for_horizon,
    hourly_to_grid,
    run_features,
    series_features,
)

SPEC = FeatureSpec(["a", "b"], {"a": 2.0, "b": 1.0}, [1, 3, 6])


def hourly_blocks(n_hours=200, seed=0):
    """30-min rain with equal halves in each hour (so an hourly forecast can be exact)."""
    rng = np.random.default_rng(seed)
    x = np.repeat(rng.gamma(0.3, 2, (n_hours, 2)), 2, axis=0)
    idx = pd.date_range("2024-01-01 00:30", periods=2 * n_hours, freq="30min", tz="UTC")
    return pd.DataFrame(x, index=idx, columns=["a", "b"])


def perfect_runs(obs, every_h=6, hours=48):
    hourly = obs.resample("h", label="right", closed="right").sum()
    parts = []
    for init in pd.date_range(
        pd.Timestamp("2024-01-01", tz="UTC"), obs.index[-1], freq=f"{every_h}h"
    ):
        sel = hourly[(hourly.index > init) & (hourly.index <= init + pd.Timedelta(hours=hours))]
        d = sel.rename_axis("valid_time").reset_index()
        d.insert(0, "init", init)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def test_oracle_sums_are_the_next_rain():
    obs = hourly_blocks()
    f = series_features(obs, SPEC)
    i = 10
    # (t_i, t_i + 3 h] = the next 6 values
    assert f["fr_a_next_3h"].iloc[i] == pytest.approx(obs["a"].iloc[i + 1 : i + 7].sum())
    basin = (2 * obs["a"] + obs["b"]) / 3
    assert f["fr_basin_next_1h"].iloc[i] == pytest.approx(basin.iloc[i + 1 : i + 3].sum())
    assert f["fr_basin_imax_next_1h"].iloc[i] == pytest.approx(basin.iloc[i + 1 : i + 3].max())
    # The end of the series has no complete future
    assert np.isnan(f["fr_a_next_6h"].iloc[-1])


def test_a_perfect_forecast_gives_the_oracle_features():
    obs = hourly_blocks()
    runs = perfect_runs(obs)
    fo = series_features(obs, SPEC)
    fr = run_features(runs, obs.index, SPEC, latency_h=0, max_age_h=12)
    ok = fr[SPEC.names].notna().all(axis=1)
    assert ok.mean() > 0.9
    np.testing.assert_allclose(fo.loc[ok, SPEC.names], fr.loc[ok, SPEC.names], atol=1e-5)


def test_runs_are_only_used_after_their_latency():
    obs = hourly_blocks()
    runs = perfect_runs(obs)
    fr = run_features(runs, obs.index, SPEC, latency_h=7, max_age_h=20)
    used = pd.to_datetime(fr["nwp_init"])
    ok = used.notna()
    assert ((fr.index[ok] - used[ok]) >= pd.Timedelta(hours=7)).all()
    # and it is always the most recent usable run
    assert (fr.loc[ok, "nwp_age_h"] < 7 + 6).all()


def test_no_look_ahead_from_later_runs():
    """A run that is not yet usable at t must not change the features of t."""
    obs = hourly_blocks()
    runs = perfect_runs(obs)
    base = run_features(runs, obs.index, SPEC, latency_h=3, max_age_h=15)
    t = obs.index[100]
    poisoned = runs.copy()
    late = poisoned["init"] > t - pd.Timedelta(hours=3)
    poisoned.loc[late, ["a", "b"]] = 1e6
    after = run_features(poisoned, obs.index, SPEC, latency_h=3, max_age_h=15)
    pd.testing.assert_frame_equal(base.loc[:t, SPEC.names], after.loc[:t, SPEC.names])


def test_missing_cycles_beyond_the_age_limit_give_nan():
    obs = hourly_blocks()
    runs = perfect_runs(obs)
    first = runs["init"].min()
    runs = runs[runs["init"] == first]  # a single run, then nothing
    fr = run_features(runs, obs.index, SPEC, latency_h=0, max_age_h=12)
    late = fr.index > first + pd.Timedelta(hours=12)
    assert fr.loc[late, SPEC.names].isna().all().all()


def test_hourly_to_grid_splits_each_hour():
    idx = pd.date_range("2024-01-01 00:30", periods=4, freq="30min", tz="UTC")
    hourly = pd.DataFrame(
        {"a": [2.0, 4.0]}, index=pd.date_range("2024-01-01 01:00", periods=2, freq="h", tz="UTC")
    )
    g = hourly_to_grid(hourly, idx)
    assert g["a"].tolist() == [1.0, 1.0, 2.0, 2.0]


def test_columns_for_horizon():
    cols = SPEC.names
    assert {c.rsplit("_next_")[1] for c in columns_for_horizon(cols, 3)} == {"1h", "3h"}
    assert {c.rsplit("_next_")[1] for c in columns_for_horizon(cols, 0.5)} == {"1h"}
    assert set(columns_for_horizon([*cols, "q_now"], 6)) == set(cols)
