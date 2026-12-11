"""`pybrawl-configs`: configurations kept by a run, spread evenly over energy, written to one
extended XYZ file, with a CSV table of each one's energy and the temperature at which that
energy is most likely.

pick  the configurations, their bins, energies and most likely temperatures
main  the command's entry point
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pybrawl import analysis, database, export
from pybrawl.cli import header


def pick(run, n, T):
    """Return a table of `n` kept configurations of a run, spread over energy, and their species.

    The configurations are sorted by energy; all are returned if fewer than `n` were kept.

    Parameters
    ----------
    run : dict
        A run loaded by `pybrawl.database.load_wang_landau`, with kept configurations.
    n : int
        Number of configurations to pick.
    T : (n_T,) ndarray
        Ascending temperature grid for the most likely temperature, K.

    Returns
    -------
    table : pandas.DataFrame
        One row per configuration, with columns `frame` (0, 1, ...), `bin`, `energy_meV`
        (total), `energy_per_atom_meV` and `T_most_likely_K` (NaN outside the range of `T`).
    species : (n_picked, n_sites) ndarray
        Species index at each site of each configuration, in the order of `table`.
    """
    config_energy = run["config_energy"]
    idx = analysis.spread_over_energy(energy=config_energy, n=n)
    energy = config_energy.ravel()[idx]
    T_star = analysis.most_likely_temperature(
        energy=energy, sample_energy=run["sample_arrays"]["energy"],
        sample_ln_g=run["samples"]["ln_g"].to_numpy(), T=T)
    table = pd.DataFrame({
        "frame": np.arange(len(idx)),
        "bin": idx // config_energy.shape[1],
        "energy_meV": energy,
        "energy_per_atom_meV": energy / run["n_sites"],
        "T_most_likely_K": T_star,
    })
    return table, run["configs"].reshape(-1, run["n_sites"])[idx]


def main(argv=None):
    """Entry point of `pybrawl-configs`.

    Writes the extended XYZ file and its CSV table, creating the output's folder if missing,
    and prints the table.

    Parameters
    ----------
    argv : sequence of str or None, default None
        Command-line arguments; None reads `sys.argv`.

    Raises
    ------
    SystemExit
        Through argparse, on bad arguments, a missing or unreadable database, a database
        without kept configurations or not on a 3D lattice, a missing `T_MIN`/`T_MAX`
        setting with no `--t-min`/`--t-max` given, or temperatures not 0 < T_MIN < T_MAX.
    """
    parser = argparse.ArgumentParser(
        prog="pybrawl-configs",
        description="Write configurations kept by a pybrawl-run run, spread evenly over "
                    "energy, to one extended XYZ file (frames sorted by energy), with a CSV "
                    "table of each one's energy and the temperature at which that energy is "
                    "most likely.")
    parser.add_argument("database", type=Path, help="the HDF5 file written by pybrawl-run")
    parser.add_argument("--lattice-constant", type=float, required=True, metavar="A",
                        help="cubic lattice constant in angstrom")
    parser.add_argument("--n", type=int, default=50,
                        help="configurations to write (default 50); all kept if fewer")
    parser.add_argument("--out", type=Path,
                        help="the XYZ file, its table beside it with .csv (default "
                             "<database name>_configs.xyz beside the database)")
    parser.add_argument("--t-min", type=float, metavar="K",
                        help="lowest temperature, K (default the run's T_MIN)")
    parser.add_argument("--t-max", type=float, metavar="K",
                        help="highest temperature, K (default the run's T_MAX)")
    parser.add_argument("--n-temperatures", type=int, default=1000, metavar="N",
                        help="temperatures on the grid for the most likely temperature "
                             "(default 1000)")
    args = parser.parse_args(argv)

    if not args.database.is_file():
        parser.error(f"{args.database} does not exist or is not a file")
    if args.lattice_constant <= 0:
        parser.error(f"--lattice-constant must be positive, got {args.lattice_constant}")
    if args.n < 1:
        parser.error(f"--n must be at least 1, got {args.n}")
    try:
        run = database.load_wang_landau(path=args.database)
    except (OSError, KeyError) as error:
        parser.error(f"{args.database} is not a pybrawl-run database ({error})")
    if run["configs"] is None:
        parser.error(f"{args.database} has no kept configurations (configs_per_bin = 0)")
    if run["positions"].shape[1] != 3:
        parser.error(f"{args.database} is not a 3D lattice")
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
    xyz = args.out or args.database.parent / f"{args.database.stem}_configs.xyz"
    xyz.parent.mkdir(parents=True, exist_ok=True)
    csv = xyz.with_suffix(".csv")

    started = header.start(program="pybrawl-configs")
    T = np.linspace(limits["T_MIN"], limits["T_MAX"], args.n_temperatures)
    table, species = pick(run=run, n=args.n, T=T)
    export.write_extxyz(
        path=xyz, species=species, elements=run["alloy"].elements,
        positions=run["positions"], supercell=run["supercell"],
        lattice_constant=args.lattice_constant,
        info=table.drop(columns="frame").to_dict(orient="records"))
    table.to_csv(csv, index=False, float_format="%.10g")

    print(table.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    outside = table["T_most_likely_K"].isna().sum()
    if outside:
        print(f"{outside} configuration(s) with energies outside <E> from "
              f"{limits['T_MIN']:g} to {limits['T_MAX']:g} K: T_most_likely_K is NaN")
    print(f"\n{len(table)} configurations written to {header.shown(path=xyz)}\n"
          f"table written to {header.shown(path=csv)}")
    header.finish(started=started)
