import pandas as pd
import pytest

from llobregat_nwp import openmeteo as om
from llobregat_nwp.config import NWPModel, SubBasin

SUBS = {
    "a": SubBasin(area_km2=1, points=[(42.0, 1.8), (42.1, 1.9)]),
    "b": SubBasin(area_km2=1, points=[(41.5, 1.9)]),
}
MODEL = NWPModel(openmeteo="ecmwf_ifs", label="IFS", run_every_h=6, latency_h=7)


def payload(values):
    times = ["2024-10-01T01:00", "2024-10-01T02:00"]
    return [{"hourly": {"time": times, "precipitation": v}} for v in values]


def test_parse_averages_the_points_of_each_subbasin():
    pts = om.Points.from_config(SUBS)
    df = om.parse_response(payload([[1.0, 2.0], [3.0, None], [5.0, 6.0]]), pts)
    assert list(df.columns) == ["a", "b"]
    assert df["a"].tolist() == [2.0, 2.0]  # None is ignored in the mean
    assert df["b"].tolist() == [5.0, 6.0]
    assert str(df.index.tz) == "UTC"


def test_parse_rejects_a_wrong_number_of_locations():
    pts = om.Points.from_config(SUBS)
    with pytest.raises(ValueError):
        om.parse_response(payload([[1.0, 2.0]]), pts)


def test_single_run_request():
    pts = om.Points.from_config(SUBS)
    seen = {}

    def get(url, params):
        seen.update(url=url, **params)
        return payload([[0.0, 0.0]] * 3)

    om.single_run(MODEL, "2024-10-01T06:00", pts, get)
    assert seen["url"] == om.SINGLE_RUNS_URL
    assert seen["run"] == "2024-10-01T06:00"
    assert seen["models"] == "ecmwf_ifs"
    assert seen["latitude"].count(",") == 2


def test_run_times_and_latest_usable_run():
    t = om.run_times(MODEL, "2024-10-01 01:00", "2024-10-02 00:00")
    assert t[0] == pd.Timestamp("2024-10-01 06:00", tz="UTC")
    assert len(t) == 4
    # At 12:30 an IFS run of 06 UTC is not usable yet (latency 7 h): the 00 UTC one is
    assert om.latest_usable_run(MODEL, "2024-10-01 12:30") == pd.Timestamp(
        "2024-10-01 00:00", tz="UTC"
    )
    assert om.latest_usable_run(MODEL, "2024-10-01 13:00") == pd.Timestamp(
        "2024-10-01 06:00", tz="UTC"
    )


def test_rate_limit_reasons():
    assert om.rate_limit_wait('{"reason":"Minutely API request limit exceeded"}') == 65
    assert 60 < om.rate_limit_wait('{"reason":"Hourly API request limit exceeded"}') <= 3660
    assert om.rate_limit_wait('{"reason":"Daily API request limit exceeded"}') is None
    assert om.pace_seconds(16) == pytest.approx(12.8)
