"""Shared figure style, so every report figure and the dashboard look like one thing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

ACCENT = "#0f766e"
ACCENT_LIGHT = "#5eead4"
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e5e7eb"
BAD = "#b91c1c"
GOOD = "#15803d"
WARN = "#b45309"
SURFACE = "#f8fafc"

QUALITATIVE = (ACCENT, "#b45309", "#1d4ed8", "#b91c1c", "#7c3aed", "#0891b2")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 14,
            "axes.labelsize": 10,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def titled(
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    note: str | None = None,
    note_y: float = -0.035,
) -> None:
    """Every figure carries the takeaway as its title, named axes, and a caption.

    The caption sits under the axes so the exported PNG is self-explanatory when it
    is dropped into the README away from its surrounding text. `note_y` lowers it
    for a chart whose legend sits under the axes too.
    """
    ax.set_title(title, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if note:
        ax.figure.text(
            0.0,
            note_y,
            note,
            ha="left",
            va="top",
            fontsize=9,
            color=MUTED,
            wrap=True,
            transform=ax.figure.transFigure,
        )


def save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
