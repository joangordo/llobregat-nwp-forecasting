"""Command line: llobregat-nwp <command>.

check-sources        is each forecast model reachable, does it cover every sub-basin, and
                     from when are its archives available?
download-stitched    continuous forecast series (Historical Forecast API), by year
download-runs        runs as issued (Single Runs API), resumable
archive              latest usable runs of every model (for a scheduled job)
calibrate-error      error model of the forecast (runs as issued vs gauges, before the hold-out)
run --set cv         the three arms in every cross-validation fold
run --set holdout    the hold-out, ONCE (locked afterwards)
evaluate --set ...   scores, paired comparison, warning lead times, summary.md
figures --set ...    PNG figures
demo                 the whole pipeline on a synthetic basin (no data, no internet)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

DEFAULT_CONFIG = "configs/nwp.yaml"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        datefmt="%H:%M:%S",
    )


def _cfg(args):
    from llobregat_nwp.config import load_config

    return load_config(args.config)


def _models(cfg, names):
    return names or list(cfg.models)


# --------------------------------------------------------------------------- #
def cmd_check_sources(args) -> None:
    from llobregat_nwp import openmeteo as om
    from llobregat_nwp.store import basin_points

    cfg = _cfg(args)
    points = basin_points(cfg)
    for name in _models(cfg, args.models):
        m = cfg.models[name]
        print(f"\n{name} ({m.label})")
        try:
            df = om.latest(m, points)
            share = df.notna().mean()
            for sb, v in share.items():
                flag = "ok" if v > 0.9 else "MISSING (outside the domain?)"
                print(f"  live      {sb:16s} {v:5.0%} of hours with data  {flag}")
        except Exception as e:  # report and go on with the next check
            print(f"  live      error: {e}")
        if m.single_runs_from:
            first = pd.Timestamp(m.single_runs_from)
            for t, label in (
                (first, "first documented run"),
                (first - pd.Timedelta(days=30), "30 days earlier"),
            ):
                try:
                    df = om.single_run(m, t, points)
                    ok = df.notna().mean().mean()
                    print(f"  single    {t:%Y-%m-%d %H:%M} ({label}): {ok:.0%} with data")
                except Exception as e:
                    print(f"  single    {t:%Y-%m-%d %H:%M} ({label}): not available ({e})")
        if m.stitched_from:
            first = pd.Timestamp(m.stitched_from)
            for t, label in (
                (first, "first documented day"),
                (first - pd.Timedelta(days=30), "30 days earlier"),
            ):
                try:
                    df = om.stitched(m, t, t + pd.Timedelta(days=1), points)
                    ok = df.notna().mean().mean()
                    print(f"  stitched  {t:%Y-%m-%d} ({label}): {ok:.0%} with data")
                except Exception as e:
                    print(f"  stitched  {t:%Y-%m-%d} ({label}): not available ({e})")


def cmd_download_stitched(args) -> None:
    from llobregat_nwp import store

    cfg = _cfg(args)
    for name in _models(cfg, args.models):
        start = args.start or cfg.models[name].stitched_from or "2018-01-01"
        n = store.download_stitched(cfg, name, start, args.end, pause_s=args.pause)
        print(f"{name}: {n} years downloaded")


def cmd_download_runs(args) -> None:
    from llobregat_nwp import store

    cfg = _cfg(args)
    for name in _models(cfg, args.models):
        start = args.start or cfg.models[name].single_runs_from
        if start is None:
            raise SystemExit(f"{name}: give --start")
        n = store.download_runs(cfg, name, start, args.end, pause_s=args.pause)
        print(f"{name}: {n} runs downloaded")


def cmd_archive(args) -> None:
    """Latest usable run of each model (and any of the last 2 days that are missing)."""
    from llobregat_nwp import openmeteo as om
    from llobregat_nwp import store

    cfg = _cfg(args)
    now = pd.Timestamp.now(tz="UTC")
    for name in _models(cfg, args.models):
        last = om.latest_usable_run(cfg.models[name], now)
        n = store.download_runs(cfg, name, last - pd.Timedelta(days=2), last)
        print(f"{name}: {n} new runs (latest {last:%Y-%m-%d %H:%M} UTC)")


def _source(args, cfg):
    from llobregat_nwp.data import from_project

    return from_project(cfg)


def cmd_calibrate_error(args) -> None:
    from llobregat_nwp.experiment import calibrate_error_model, load_forecasts

    cfg = _cfg(args)
    src = _source(args, cfg)
    res = calibrate_error_model(src, cfg, load_forecasts(cfg))
    print(json.dumps(res, indent=2))


def cmd_run(args) -> None:
    from llobregat_nwp.data import check_holdout_window, paths
    from llobregat_nwp.experiment import load_forecasts, run_set

    cfg = _cfg(args)
    src = _source(args, cfg)
    check_holdout_window(cfg, src)
    fc = load_forecasts(cfg)
    if fc.runs.empty and fc.stitched.empty:
        raise SystemExit("No forecasts stored: run download-stitched and download-runs first")
    out = paths(cfg)[args.set]
    run_set(src, cfg, fc, out, args.set, force=args.force, horizons=args.horizons)
    print(f"Predictions in {out}")


def cmd_evaluate(args) -> None:
    from llobregat_nwp import evaluate
    from llobregat_nwp.data import paths

    cfg = _cfg(args)
    out = paths(cfg)[args.set]
    res = evaluate.run(
        out,
        step_h=0.5,
        n_boot=cfg.evaluation.n_boot,
        seed=cfg.evaluation.seed,
        level=cfg.evaluation.level,
    )
    print(res["summary"])


def cmd_figures(args) -> None:
    from llobregat_nwp import figures
    from llobregat_nwp.data import paths

    cfg = _cfg(args)
    p = paths(cfg)
    for f in figures.run(p[args.set], p["figures"]):
        print(f)


def cmd_report(args) -> None:
    from llobregat_nwp import report

    cfg = _cfg(args)
    print(report.build(cfg.out_path, cfg.path("docs")))


def cmd_demo(args) -> None:
    from llobregat_nwp import evaluate, figures
    from llobregat_nwp import synthetic as S
    from llobregat_nwp.experiment import calibrate_error_model, run_set

    out = Path(args.out)
    src = S.synthetic_source()
    cfg = S.synthetic_config(out, horizons=tuple(args.horizons or (1, 3, 6, 12)))
    fc = S.synthetic_forecasts(src)
    hold = src.holdout_start
    cfg.error_model.calibrate_start = f"{hold - pd.Timedelta(days=300):%Y-%m-%d}"
    cfg.error_model.calibrate_end = f"{hold - pd.Timedelta(days=2):%Y-%m-%d}"
    res = calibrate_error_model(src, cfg, fc)
    print("error model:", res["params"])
    for which in ("cv", "holdout"):
        d = cfg.out_path / which
        run_set(src, cfg, fc, d, which, force=True)
        print(evaluate.run(d, 0.5, cfg.evaluation.n_boot)["summary"])
        for f in figures.run(d, cfg.out_path / "figures"):
            print(f)


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llobregat-nwp",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--config", default=DEFAULT_CONFIG)
        s.set_defaults(func=fn)
        return s

    s = add("check-sources", cmd_check_sources, "check the forecast sources")
    s.add_argument("--models", nargs="*")
    for name, fn, help_ in (
        ("download-stitched", cmd_download_stitched, "stitched series"),
        ("download-runs", cmd_download_runs, "runs as issued"),
    ):
        s = add(name, fn, help_)
        s.add_argument("--models", nargs="*")
        s.add_argument("--start")
        s.add_argument("--end", default=f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}")
        s.add_argument(
            "--pause",
            type=float,
            default=None,
            help="seconds between requests (default: below the hourly limit)",
        )
    s = add("archive", cmd_archive, "latest runs (scheduled job)")
    s.add_argument("--models", nargs="*")
    add("calibrate-error", cmd_calibrate_error, "estimate the error model")
    s = add("run", cmd_run, "train and forecast the three arms")
    s.add_argument("--set", choices=("cv", "holdout"), required=True)
    s.add_argument("--force", action="store_true", help="evaluate the hold-out again (recorded)")
    s.add_argument("--horizons", nargs="*", type=float)
    for name, fn in (("evaluate", cmd_evaluate), ("figures", cmd_figures)):
        s = add(name, fn, name)
        s.add_argument("--set", choices=("cv", "holdout"), required=True)
    add("report", cmd_report, "copy the summaries and figures to docs/results.md")
    s = sub.add_parser("demo", help="whole pipeline on a synthetic basin")
    s.add_argument("--out", default="outputs/demo")
    s.add_argument("--horizons", nargs="*", type=float)
    s.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
