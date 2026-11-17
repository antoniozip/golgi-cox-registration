"""Shared style and helpers for the methods figures (scripts 32-37)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "methods"
SCRATCH = Path("/tmp/methods_fig_cache")
EXAMPLE = "9_MIAveh_vetrino6_s000"

CTRL, CASE = "#0072B2", "#D55E00"           # same pair as the results figures (validated)
INK, MUTED, GRID = "#1c2128", "#59636e", "#d0d7de"
# axial deviation from the pia normal: blue = radial (0), neutral grey = random (45), red = tangential (90)
DEV_CMAP = LinearSegmentedColormap.from_list("dev", ["#2c5fa8", "#8fb3dd", "#dcdcdc", "#e8a07a", "#b2321f"])
DEV_NORM = Normalize(0, 90)
FULL_W = 7.2                                # inches, two-column width


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.titlelocation": "left", "axes.titleweight": "normal",
        "svg.fonttype": "none",            # SVG text stays editable text
    })
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)


def panel(ax, letter: str, x: float = -0.02, y: float = 1.02, inside: bool = False) -> None:
    """Bold panel letter: left of the title, or inside the top-left corner of an image panel."""
    if inside:
        ax.text(0.025, 0.975, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top",
                ha="left", bbox={"fc": "white", "ec": "none", "pad": 1.2, "alpha": 0.85})
        return
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def image_axis(ax) -> None:
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scale_bar(ax, length_px: float, label: str, color: str = "black", loc: str = "lower right") -> None:
    """Horizontal scale bar of length_px data (pixel) units with its label above it."""
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    fp = matplotlib.font_manager.FontProperties(size=7)
    bar = AnchoredSizeBar(ax.transData, length_px, label, loc, pad=0.4, color=color, frameon=False,
                          size_vertical=0, label_top=True, fontproperties=fp, sep=3)
    bar.size_bar.get_children()[0].set_linewidth(2.0)
    ax.add_artist(bar)


def stretch(img: np.ndarray, lo: float = 1, hi: float = 99.5) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img.astype(np.float32) - a) / max(b - a, 1e-6), 0, 1)


def save(fig, name: str) -> Path:
    p = OUT / f"{name}.png"
    fig.savefig(p, dpi=200, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{name}.svg", dpi=200, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", p)
    return p
