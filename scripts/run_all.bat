@echo off
rem Whole experiment, in order (Windows). See scripts/run_all.sh.
cd /d "%~dp0\.."
uv run llobregat-nwp check-sources || exit /b 1
uv run llobregat-nwp download-stitched --models ecmwf_ifs || exit /b 1
uv run llobregat-nwp download-runs --models ecmwf_ifs || exit /b 1
uv run llobregat-nwp calibrate-error || exit /b 1
uv run llobregat-nwp run --set cv || exit /b 1
uv run llobregat-nwp evaluate --set cv || exit /b 1
uv run llobregat-nwp figures --set cv || exit /b 1
rem Only once everything above is final: the hold-out is evaluated ONCE
uv run llobregat-nwp run --set holdout || exit /b 1
uv run llobregat-nwp evaluate --set holdout || exit /b 1
uv run llobregat-nwp figures --set holdout || exit /b 1
uv run llobregat-nwp report || exit /b 1
