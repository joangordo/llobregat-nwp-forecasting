"""End to end on the synthetic basin: same rows for every arm, honest hold-out, lock."""

import numpy as np
import pandas as pd
import pytest

from llobregat_nwp import evaluate
from llobregat_nwp import experiment as X


@pytest.fixture(scope="module")
def holdout_run(tmp_path_factory, source, forecasts):
    from llobregat_nwp import synthetic as S

    cfg = S.synthetic_config(
        tmp_path_factory.mktemp("exp"), horizons=(6,), max_rounds=60, n_boot=50
    )
    out = cfg.out_path / "holdout"
    pred = X.run_set(source, cfg, forecasts, out, "holdout")
    return cfg, out, pred


def test_every_arm_is_scored_on_the_same_rows(holdout_run):
    _, _, pred = holdout_run
    keys = {k: set(g.index) for k, g in pred.groupby(["arm", "input"])}
    assert set(keys) == {("no_rain", "none"), ("rain", "nwp"), ("rain", "obs"), ("alt", "nwp")}
    first = next(iter(keys.values()))
    assert all(v == first for v in keys.values())


def test_the_holdout_only_uses_runs_as_issued(holdout_run):
    _, _, pred = holdout_run
    assert (pred["quality"] == "as_issued").all()


def test_the_holdout_is_locked(holdout_run, source, forecasts):
    cfg, out, _ = holdout_run
    assert (out / "holdout.lock").exists()
    with pytest.raises(SystemExit):
        X.run_set(source, cfg, forecasts, out, "holdout")


def test_rain_helps_where_it_should(holdout_run):
    """In the synthetic basin floods come from future rain: the oracle must beat no rain."""
    _cfg, out, _ = holdout_run
    res = evaluate.run(out, step_h=0.5, n_boot=50)
    sc = res["scores"].set_index(["arm", "input"])
    assert sc.loc[("rain", "obs"), "nse"] > sc.loc[("no_rain", "none"), "nse"] + 0.05
    cmp = res["comparison"]
    row = cmp[cmp["a"] == evaluate.label("rain", "nwp")].iloc[0]
    assert np.isfinite(row["d_nse_low"]) and row["d_nse_low"] <= row["d_nse"] <= row["d_nse_high"]
    assert (out / "summary.md").read_text(encoding="utf-8").startswith("# With and without rain")


def test_cv_fills_older_years_with_the_stitched_series(source, forecasts, cfg):
    fold = source.cv_folds[0]
    spec = X.feature_spec(cfg, source)
    inp = X.Inputs(
        spec,
        X.series_features(source.observed_rain(spec.subbasins), spec),
        X.series_features(source.observed_rain(spec.subbasins), spec),
        cfg.error_model,
    )
    test, _, scale = X.nwp_inputs(source, inp, forecasts, fold, cfg)
    q = test["quality"].dropna()
    assert set(q.unique()) <= {"as_issued", "stitched"}
    assert (q == "stitched").any()
    # the synthetic forecasts underestimate (×0.8): the factor corrects it
    assert all(1.1 < v < 1.4 for v in scale.values())


def test_oracle_share_is_left_empty_when_the_oracle_gains_nothing():
    cmp = pd.DataFrame(
        {
            "subset": ["all", "all"],
            "h": [1, 1],
            "a": [evaluate.label("rain", "nwp"), evaluate.label("oracle", "obs")],
            "d_nse": [0.0001, 0.0002],
            "d_rmse_high": [np.nan, np.nan],
            "rmse_high_b": [1, 1],
        }
    )
    out = evaluate._oracle_share(cmp)
    assert out["oracle_share_nse"].isna().all()


def test_the_selection_decision_is_recorded(holdout_run):
    _, out, _ = holdout_run
    imp = pd.read_csv(out / "importance.csv")
    assert "uses_future_rain" in imp
    assert not imp.loc[imp["arm"] == "no_rain", "uses_future_rain"].any()


def test_episodes_need_a_day_below_the_threshold():
    idx = pd.date_range("2024-01-01", periods=200, freq="30min", tz="UTC")
    q = pd.Series(10.0, index=idx)
    q.iloc[60:70] = 100  # first episode, after 30 h below
    q.iloc[75:80] = 100  # back above after a 2.5-h dip: same episode
    q.iloc[140:150] = 100  # 30 h later: a new episode
    starts = evaluate.episode_starts(q, 50, 0.5)
    assert starts == [idx[60], idx[140]]
    # Without 24 h of data below before it, the first crossing is not counted
    assert evaluate.episode_starts(q.iloc[40:], 50, 0.5) == [idx[140]]


def test_the_as_issued_rows_use_weekly_blocks(source, forecasts, tmp_path):
    from llobregat_nwp import synthetic as S

    cfg = S.synthetic_config(tmp_path, horizons=(6,), max_rounds=40, n_boot=30)
    out = cfg.out_path / "cv"
    X.run_set(source, cfg, forecasts, out, "cv")
    cmp = evaluate.run(out, step_h=0.5, n_boot=30)["comparison"]
    blocks = dict(zip(cmp["subset"], cmp["block"], strict=False))
    assert blocks == {"all": "month", "as_issued": "week"}


def test_below_the_minimum_lead_time_the_rain_model_is_the_model_without_rain(
    source, forecasts, tmp_path
):
    from llobregat_nwp import synthetic as S

    cfg = S.synthetic_config(tmp_path, horizons=(3, 6), max_rounds=40, n_boot=30)
    cfg.future_rain_min_h = 6
    out = cfg.out_path / "holdout"
    pred = X.run_set(source, cfg, forecasts, out, "holdout")
    p3 = pred[pred["h"] == 3].pivot_table(index="time", columns=["arm", "input"], values="pred")
    for key in [("rain", "nwp"), ("rain", "obs"), ("alt", "nwp")]:
        np.testing.assert_allclose(p3[key], p3[("no_rain", "none")])
    p6 = pred[pred["h"] == 6].pivot_table(index="time", columns=["arm", "input"], values="pred")
    assert not np.allclose(p6[("rain", "obs")], p6[("no_rain", "none")])
    res = evaluate.run(out, step_h=0.5, n_boot=30)
    same = res["comparison"].set_index(["h", "a"])["same_model"]
    assert same.loc[(3, evaluate.label("rain", "nwp"))]
    assert not same.loc[(6, evaluate.label("rain", "nwp"))]
    assert "same model as without rain" in res["summary"]


def test_report_collects_summaries_and_figures(holdout_run, tmp_path):
    from llobregat_nwp import figures, report

    cfg, out, _ = holdout_run
    evaluate.run(out, step_h=0.5, n_boot=30)
    figures.run(out, cfg.out_path / "figures")
    md = report.build(cfg.out_path, tmp_path / "docs")
    text = md.read_text(encoding="utf-8")
    assert "## Hold-out" in text and "Not run yet" in text  # cv not run in this test
    assert list((tmp_path / "docs" / "figures" / "results").glob("skill_by_horizon_holdout*.png"))
