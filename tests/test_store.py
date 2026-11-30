import pandas as pd

from llobregat_nwp import store
from llobregat_nwp import synthetic as S


def fake_get(calls):
    def get(url, params):
        calls.append(params.get("run"))
        init = pd.Timestamp(params["run"])
        times = [(init + pd.Timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M") for k in range(1, 4)]
        n = params["latitude"].count(",") + 1
        return [{"hourly": {"time": times, "precipitation": [0.1, 0.2, 0.3]}}] * n

    return get


def test_download_runs_is_resumable(tmp_path):
    cfg = S.synthetic_config(tmp_path)
    calls: list = []
    n = store.download_runs(
        cfg, "ecmwf_ifs", "2024-10-01", "2024-10-02", fake_get(calls), pause_s=0
    )
    assert n == 5 and len(calls) == 5
    again: list = []
    assert (
        store.download_runs(
            cfg, "ecmwf_ifs", "2024-10-01", "2024-10-02 06:00", fake_get(again), pause_s=0
        )
        == 1
    )
    runs = store.load_runs(cfg, "ecmwf_ifs")
    assert runs["init"].nunique() == 6
    assert set(runs.columns) == {"init", "valid_time", "alt_llobregat", "baix_llobregat"}
