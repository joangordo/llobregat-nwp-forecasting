"""docs/results.md: the summaries and figures of the cross-validation and the hold-out.

`outputs/` is not versioned (it holds predictions built from ACA data); this copies the
tables and figures that are meant to be published into `docs/`.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

SETS = (
    ("cv", "Cross-validation (hydrological years 2020–2024)"),
    ("holdout", "Hold-out (October 2024 – September 2026, evaluated once)"),
)


def build(out_root: Path, docs: Path) -> Path:
    fig_src = out_root / "figures"
    fig_dst = docs / "figures" / "results"
    fig_dst.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Results",
        "",
        "Generated with `uv run llobregat-nwp report` from the outputs of the experiment "
        f"({datetime.now(UTC):%Y-%m-%d}). Design and caveats: see the README.",
        "",
    ]
    for which, title in SETS:
        d = out_root / which
        summary = d / "summary.md"
        lines += [f"## {title}", ""]
        if not summary.exists():
            lines += ["*Not run yet.*", ""]
            continue
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        body = summary.read_text(encoding="utf-8").splitlines()
        # Drop the summary's own title; demote its sections one level
        body = [("#" + ln) if ln.startswith("## ") else ln for ln in body[1:]]
        lines += [f"Run {meta['created']} · fingerprint `{meta['fingerprint']}`", "", *body]
        figs = sorted(fig_src.glob(f"skill_by_horizon_{which}*.png")) + sorted(
            fig_src.glob(f"episode_{which}_*.png")
        )
        for f in figs:
            shutil.copy2(f, fig_dst / f.name)
            lines += [f"![{f.stem}](figures/results/{f.name})", ""]
    out = docs / "results.md"
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out
