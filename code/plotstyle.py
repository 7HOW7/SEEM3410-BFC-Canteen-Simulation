"""Shared matplotlib style (reference categorical palette, slots 1-3; near-black for data).

Figures are drawn at their final printed width (W inches = report text width) and are
included in the report at 100% scale, so every font below is the printed size (11 pt).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OBS = "#191919"
W = 6.60          # report text width in inches (A4, 2.1 cm side margins = 16.8 cm)
FS = 11           # printed font size (pt), all text

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS,
    "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.title_fontsize": FS, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3,
    "axes.titlelocation": "left", "axes.titlepad": 4,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "lines.markersize": 5,
    "savefig.dpi": 300, "figure.constrained_layout.use": True,
})


def save(fig, path_no_ext):
    """Save at exact size (no tight bbox) so the PDF prints at 100% in the report."""
    fig.savefig(f"{path_no_ext}.pdf"); fig.savefig(f"{path_no_ext}.png", dpi=150)
    plt.close(fig)
