"""Synthetic basin and forecasts, so the tests need neither the ACA data nor the internet."""

from __future__ import annotations

import pytest

from llobregat_nwp import synthetic as S


@pytest.fixture(scope="session")
def source():
    return S.synthetic_source(years=7, seed=0)


@pytest.fixture(scope="session")
def forecasts(source):
    return S.synthetic_forecasts(source)


@pytest.fixture
def cfg(tmp_path):
    return S.synthetic_config(tmp_path, horizons=(6,), max_rounds=60, n_boot=50)
