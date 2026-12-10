"""Figures from reweighted averages.

specific_heat_asro  specific heat with the Warren-Cowley short-range order of a shell
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import offset_copy

# BraWl's colours: matplotlib's tab20, each dark shade followed by its light one, in order.
ASRO_COLOURS = matplotlib.colormaps["tab20"].colors


def specific_heat_asro(T, C, asro, elements, shells=(1,), save=False, directory=".",
                       usetex=False, figsize=(8, 5), fontsize=15, formats=("svg", "pdf")):
    """Plot C_V against T with alpha^pq of a shell on a second axis, one figure per shell in
    `shells` (1 = nearest neighbours), all with the same alpha axis limits.

    C is per atom in k_B and asro is (n_T, n_shells, n_species, n_species). Returns the
    figures; with save, also writes each to `directory` as asro_shell<n>.<format> for each of
    `formats`. usetex renders the text with LaTeX; fontsize is the base font size in points
    (None keeps matplotlib's).
    """
    T, C, asro = np.asarray(T), np.asarray(C), np.asarray(asro)
    n_species = asro.shape[-1]
    # alpha is symmetric, so one line per pair p <= q.
    pairs = [(p, q) for p in range(n_species) for q in range(p, n_species)]
    shown = np.array([asro[:, shell - 1, p, q] for shell in shells for p, q in pairs])
    pad = 0.05 * (shown.max() - shown.min())
    alpha_limits = (shown.min() - pad, shown.max() + pad)

    figures = []
    rc = {"text.usetex": usetex}
    if fontsize is not None:
        rc["font.size"] = fontsize
    with plt.rc_context(rc):
        for shell in shells:
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
            ax.plot(T, C, color="black", linewidth=2, label=r"$C_V$")
            ax.set_xlabel(r"Temperature, $T$ (K)")
            ax.set_ylabel(r"Specific heat, $C_V$ ($k_B$/atom)")

            ax_asro = ax.twinx()
            for i, (p, q) in enumerate(pairs):
                ax_asro.plot(T, asro[:, shell - 1, p, q], linewidth=1,
                             color=ASRO_COLOURS[i % len(ASRO_COLOURS)],
                             label=f"{elements[p]}-{elements[q]}")
            ax_asro.axhline(0, color="grey", linewidth=0.5)
            ax_asro.set_ylim(alpha_limits)
            ax_asro.set_ylabel(rf"$\alpha^{{pq}}_{{{shell}}}$")

            _legends_below(fig, ax, ax_asro, n_pairs=len(pairs))
            # Draw inside the rc context, so every label is rendered the same way.
            fig.canvas.draw()
            if save:
                for fmt in formats:
                    fig.savefig(Path(directory) / f"asro_shell{shell}.{fmt}")
            figures.append(fig)
    return figures


def _legends_below(fig, ax, ax_asro, n_pairs):
    """Put the C_V legend and the pair legend side by side, centred together below the
    x-axis label, the pairs in two rows, or more if needed to fit the figure width."""
    renderer = fig.canvas.get_renderer()
    below = ax.bbox.y0 - ax.get_tightbbox(renderer).y0   # tick labels and x label, in pixels
    legend_c = ax.legend(handles=ax.get_lines()[:1], loc="upper right", fontsize="small")
    width_c = legend_c.get_window_extent(renderer).width
    ncol = -(-n_pairs // 2)
    while True:
        # A new legend on ax_asro replaces the previous one.
        legend_a = ax_asro.legend(handles=ax_asro.get_lines()[:n_pairs], loc="upper left",
                                  ncol=ncol, fontsize="small")
        width_a = legend_a.get_window_extent(renderer).width
        if width_c + width_a < 0.98 * fig.bbox.width or ncol == 1:
            break
        ncol -= 1
    shift = (width_c - width_a) / 2
    points = 72 / fig.dpi
    for legend in (legend_c, legend_a):
        legend.set_bbox_to_anchor((0.5, 0), transform=offset_copy(
            ax.transAxes, fig, x=shift * points, y=-below * points, units="points"))
