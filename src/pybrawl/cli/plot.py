"""`pybrawl-plot`: the specific heat with the Warren-Cowley short-range order of each chosen
shell, reweighted from a run database written by `pybrawl-run`, saved as SVG and PDF.

thermodynamics  C_V and <alpha> on a temperature grid, from a loaded run
peaks           the temperatures of the local maxima of C_V
main            the command's entry point
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

from pybrawl import analysis, database, plotting
from pybrawl.cli import header


def thermodynamics(run, T):
    """Return the specific heat and the mean Warren-Cowley parameters of a run at each `T`.

    Parameters
    ----------
    run : dict
        A run loaded by `pybrawl.database.load_wang_landau`, with `asro` samples.
    T : (n_T,) ndarray
        Temperatures, K.

    Returns
    -------
    C : (n_T,) ndarray
        Specific heat per atom, in units of k_B.
    asro : (n_T, n_shells, n_species, n_species) ndarray
        Boltzmann average of the Warren-Cowley parameters alpha[n, p, q] at each temperature.
    """
    energy = run["sample_arrays"]["energy"]
    ln_g = run["samples"]["ln_g"].to_numpy()
    C = analysis.reweighted_specific_heat(energy=energy, ln_g=ln_g, T=T,
                                          n_sites=run["n_sites"])
    asro = analysis.reweighted_mean(energy=energy, ln_g=ln_g, T=T,
                                    values=run["sample_arrays"]["asro"])
    return C, asro


def peaks(T, C):
    """Return the temperatures of the local maxima of `C` inside the grid `T`.

    The end points of the grid are never returned.

    Parameters
    ----------
    T : (n_T,) array_like
        Temperature grid, K.
    C : (n_T,) array_like
        Specific heat at each temperature in `T`.

    Returns
    -------
    ndarray
        Temperatures of the local maxima, K, in the order of `T`.
    """
    T, C = np.asarray(T), np.asarray(C)
    inside = (C[1:-1] > C[:-2]) & (C[1:-1] >= C[2:])
    return T[1:-1][inside]


def main(argv=None):
    """Entry point of `pybrawl-plot`.

    Writes `asro_shell<n>.svg` and `asro_shell<n>.pdf` for each chosen shell to the output
    folder, created if missing, and prints their paths and the temperatures of the C_V peaks.

    Parameters
    ----------
    argv : sequence of str or None, default None
        Command-line arguments; None reads `sys.argv`.

    Raises
    ------
    SystemExit
        Through argparse, on bad arguments or shells, a missing or unreadable database, a
        database without `asro` samples, a missing `T_MIN`/`T_MAX` setting with no
        `--t-min`/`--t-max` given, or temperatures not 0 < T_MIN < T_MAX.
    """
    parser = argparse.ArgumentParser(
        prog="pybrawl-plot",
        description="Plot the specific heat with the Warren-Cowley short-range order of each "
                    "chosen shell, reweighted from a database written by pybrawl-run. "
                    "Writes asro_shell<n>.svg and asro_shell<n>.pdf for each shell.")
    parser.add_argument("database", type=Path, help="the HDF5 file written by pybrawl-run")
    parser.add_argument("--shells", type=int, nargs="+", default=[1], metavar="N",
                        help="shells to plot, 1 = nearest neighbours, one figure each, "
                             "sharing the alpha axis (default 1)")
    parser.add_argument("--out", type=Path,
                        help="folder for the figures, created if missing (default "
                             "<database name>_figures beside the database)")
    parser.add_argument("--t-min", type=float, metavar="K",
                        help="lowest temperature, K (default the run's T_MIN)")
    parser.add_argument("--t-max", type=float, metavar="K",
                        help="highest temperature, K (default the run's T_MAX)")
    parser.add_argument("--n-temperatures", type=int, default=300, metavar="N",
                        help="temperatures on the grid, evenly spaced (default 300)")
    parser.add_argument("--latex", action="store_true", help="render the text with LaTeX")
    parser.add_argument("--figsize", type=float, nargs=2, default=[8, 5],
                        metavar=("W", "H"), help="figure size in inches (default 8 5)")
    parser.add_argument("--fontsize", type=float, default=15,
                        help="base font size in points (default 15)")
    args = parser.parse_args(argv)

    if not args.database.is_file():
        parser.error(f"{args.database} does not exist or is not a file")
    try:
        run = database.load_wang_landau(path=args.database)
    except (OSError, KeyError) as error:
        parser.error(f"{args.database} is not a pybrawl-run database ({error})")
    if "asro" not in run["sample_arrays"]:
        parser.error(f"{args.database} has no asro samples")
    n_shells = run["sample_arrays"]["asro"].shape[1]
    bad = [n for n in args.shells if not 1 <= n <= n_shells]
    if bad:
        parser.error(f"--shells must be between 1 and {n_shells}, got {bad}")
    limits = {}
    for name, given in (("T_MIN", args.t_min), ("T_MAX", args.t_max)):
        limits[name] = given if given is not None else run["settings"].get(name)
        if limits[name] is None:
            parser.error(f"{args.database} has no {name} setting; give "
                         f"--{name.lower().replace('_', '-')}")
    if not 0 < limits["T_MIN"] < limits["T_MAX"]:
        parser.error(f"temperatures must satisfy 0 < T_MIN < T_MAX, got T_MIN = "
                     f"{limits['T_MIN']:g} K, T_MAX = {limits['T_MAX']:g} K")
    if args.n_temperatures < 2:
        parser.error(f"--n-temperatures must be at least 2, got {args.n_temperatures}")
    if min(args.figsize) <= 0 or args.fontsize <= 0:
        parser.error("--figsize and --fontsize must be positive")
    out = args.out or args.database.parent / f"{args.database.stem}_figures"
    out.mkdir(parents=True, exist_ok=True)

    started = header.start(program="pybrawl-plot")
    matplotlib.use("Agg")   # files only, no window
    T = np.linspace(limits["T_MIN"], limits["T_MAX"], args.n_temperatures)
    C, asro = thermodynamics(run=run, T=T)
    figures = plotting.specific_heat_asro(
        T=T, C=C, asro=asro, elements=run["alloy"].elements, shells=args.shells, save=True,
        directory=out, usetex=args.latex, figsize=tuple(args.figsize),
        fontsize=args.fontsize)
    for fig in figures:
        plt.close(fig)

    for shell in args.shells:
        for fmt in ("svg", "pdf"):
            print(header.shown(path=out / f"asro_shell{shell}.{fmt}"))
    found = peaks(T=T, C=C)
    if len(found):
        print("C_V peaks at T = " + ", ".join(f"{t:.0f} K" for t in found))
    else:
        print("no C_V peak inside the temperature range")
    header.finish(started=started)
