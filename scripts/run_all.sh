#!/usr/bin/env bash
# Whole experiment, in order. Needs the reference project next to this one, with its
# dataset built (see README, "Quick start").
set -euo pipefail
cd "$(dirname "$0")/.."

uv run llobregat-nwp check-sources
uv run llobregat-nwp download-stitched --models ecmwf_ifs
uv run llobregat-nwp download-runs --models ecmwf_ifs
uv run llobregat-nwp calibrate-error
uv run llobregat-nwp run --set cv
uv run llobregat-nwp evaluate --set cv
uv run llobregat-nwp figures --set cv

# Only once everything above is final: the hold-out is evaluated ONCE
uv run llobregat-nwp run --set holdout
uv run llobregat-nwp evaluate --set holdout
uv run llobregat-nwp figures --set holdout
uv run llobregat-nwp report
