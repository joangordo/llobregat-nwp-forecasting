from pathlib import Path

import pytest

from llobregat_nwp.config import load_config
from llobregat_nwp.data import check_holdout_window

ROOT = Path(__file__).resolve().parents[1]


def test_the_shipped_config_is_valid():
    cfg = load_config(ROOT / "configs" / "nwp.yaml")
    assert cfg.main_model == "ecmwf_ifs"
    assert cfg.root == ROOT
    assert cfg.horizons_h == [1, 3, 6, 12, 24]
    assert cfg.training_input == "obs"
    assert cfg.alternative_training_input == "perturbed_obs"
    assert cfg.future_rain_min_h == 6
    assert cfg.keep_future_rain
    # Only the 00 and 12 UTC IFS runs are archived as issued
    assert cfg.models["ecmwf_ifs"].run_every_h == 12
    assert cfg.features.subbasins == ["alt_llobregat", "cardener", "anoia", "baix_llobregat"]


def test_the_error_model_cannot_be_calibrated_on_the_holdout(source, cfg):
    start = source.holdout_start
    cfg.error_model.calibrate_end = f"{start:%Y-%m-%d}"
    with pytest.raises(ValueError, match="hold-out"):
        check_holdout_window(cfg, source)
    cfg.error_model.calibrate_end = f"{start - __import__('pandas').Timedelta(days=2):%Y-%m-%d}"
    check_holdout_window(cfg, source)
