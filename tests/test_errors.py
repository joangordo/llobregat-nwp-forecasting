import numpy as np
import pandas as pd
import pytest

from llobregat_nwp import errors as E
from llobregat_nwp.config import ErrorModel
from llobregat_nwp.future_rain import FeatureSpec, series_features

SPEC = FeatureSpec(["a", "b"], {"a": 2.0, "b": 1.0}, [1, 3, 6, 12, 24])


def rain(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 2))
    for _ in range(80):
        t0 = rng.integers(0, n - 30)
        x[t0 : t0 + rng.integers(4, 24)] += rng.gamma(2, 1, 2)
    idx = pd.date_range("2024-01-01", periods=n, freq="30min", tz="UTC")
    return pd.DataFrame(x, index=idx, columns=["a", "b"])


def test_without_error_the_perturbed_rain_is_the_oracle():
    r = rain()
    em = ErrorModel(shift_sd_h=0, log_amp_sd=0, smooth_h=0)
    pd.testing.assert_frame_equal(E.perturbed_features(r, SPEC, em), series_features(r, SPEC))


def test_perturbation_is_reproducible_and_unbiased_in_total():
    r = rain()
    em = ErrorModel(shift_sd_h=2, log_amp_sd=0.6, smooth_h=3)
    a = E.perturbed_features(r, SPEC, em)
    pd.testing.assert_frame_equal(a, E.perturbed_features(r, SPEC, em))
    o = series_features(r, SPEC)
    ratio = a["fr_basin_next_24h"].sum() / o["fr_basin_next_24h"].sum()
    assert 0.85 < ratio < 1.15


def test_calibration_recovers_a_known_error():
    r = rain(n=12000)
    truth = ErrorModel(shift_sd_h=3, log_amp_sd=0.8, smooth_h=3, seed=123)
    fake_nwp = E.perturbed_features(r, SPEC, truth)
    cal = E.calibrate(
        r,
        fake_nwp,
        SPEC,
        ErrorModel(),
        n_seeds=2,
        shift_grid=(0, 1, 3, 6),
        amp_grid=(0.2, 0.8, 1.2),
        smooth_grid=(3.0,),
    )
    assert cal.params.shift_sd_h == pytest.approx(3, abs=2)
    assert cal.params.log_amp_sd == pytest.approx(0.8, abs=0.4)
    assert cal.at_edge == []


def test_calibration_flags_an_optimum_at_the_top_of_the_grid():
    r = rain(n=12000)
    truth = ErrorModel(shift_sd_h=9, log_amp_sd=0.6, smooth_h=3, seed=5)
    cal = E.calibrate(
        r,
        E.perturbed_features(r, SPEC, truth),
        SPEC,
        ErrorModel(),
        n_seeds=1,
        shift_grid=(0, 2),
        amp_grid=(0.6,),
        smooth_grid=(3.0,),
    )
    assert cal.params.shift_sd_h == 2
    assert "shift_sd_h" in cal.at_edge


def test_scaling_factors():
    idx = pd.date_range("2024-01-01", periods=1000, freq="30min", tz="UTC")
    obs = pd.DataFrame({"a": np.full(1000, 0.2), "b": np.full(1000, 0.01)}, index=idx)
    nwp = obs * [0.5, 1.0]
    f = E.scaling_factors(nwp, obs)
    assert f["a"] == pytest.approx(2.0)
    assert f["b"] == 1.0  # too little rain to estimate: no correction
    mask = np.zeros(1000, bool)
    assert E.scaling_factors(nwp, obs, mask)["a"] == 1.0
