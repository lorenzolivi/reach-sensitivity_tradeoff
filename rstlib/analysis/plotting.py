"""Shared plotting utilities for the analysis stage.

Reads-only: helpers to load CSV/JSON artifacts and save high-resolution PNGs.
Colors match manuscript_figures.py for consistency with the manuscript.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Any

# Keep matplotlib/font caches out of a possibly read-only home directory.
_CACHE = Path(tempfile.gettempdir()) / "rsb_analysis_cache"
(_CACHE / "mpl").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "mpl"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


COLORS = {
    "reach": "#2563a8",
    "stability": "#2f8f46",
    "steer": "#d97706",
    "boundary": "#b91c1c",
    "band": "#d9f2df",
    "gray": "#525252",
}

# Simple/complex default resolutions. >=400 dpi everywhere; 600 for figures with
# scatter clouds, colorbars, or multiple panels.
DPI_SIMPLE = 400
DPI_COMPLEX = 600


def read_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for key, value in raw.items():
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    row[key] = value
            rows.append(row)
    return rows


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.8)


def save_png(fig, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
