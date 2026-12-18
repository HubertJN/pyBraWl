"""`pybrawl-run`: anneal, estimate ln g by Wang-Landau, sample with ln g fixed, and save the
run to one HDF5 file, all from a TOML run file (see `tutorial/runs/`). Its stages are plain
functions, for notebooks to call in turn.

read_run_file  the run file, checked, with paths resolved against its folder
check_run      every check a run needs before it starts, so a bad run costs nothing
setup, anneal, energy_range, estimate_ln_g, coverage, sample, save
               the stages of `run`, in order
main           the command's entry point
"""

import argparse
import os
import tomllib
from pathlib import Path

import numpy as np

from pybrawl import (
    alloy,
    callers,
    database,
    hamiltonian,
    lattice,
    model,
    observables,
    sweeps,
    units,
)
from pybrawl.cli import header

# Every table of a run file and its keys, all required.
RUN_FILE_KEYS = {
    "run": ("alloy", "lengths", "seed", "output"),
    "annealing": ("T_max", "T_min", "n_temperatures", "n_burn", "n_samples"),
    "wang_landau": ("n_bins", "setup", "warm_up"),
    "sampler": ("n_burn", "n_samples", "configs_per_bin"),
}

# Smallest value of each whole-number setting, by (table, key).
MINIMUMS = {
    ("run", "seed"): 0,
    ("annealing", "n_temperatures"): 2, ("annealing", "n_burn"): 0,
    ("annealing", "n_samples"): 2,
    ("wang_landau", "n_bins"): 4, ("wang_landau", "setup"): 1, ("wang_landau", "warm_up"): 0,
    ("sampler", "n_burn"): 0, ("sampler", "n_samples"): 1, ("sampler", "configs_per_bin"): 0,
}

# Units of the settings saved in the database, by their saved names.
SETTING_UNITS = {
    "T_MAX": "K", "T_MIN": "K", "N_TEMPERATURES": "temperatures",
    "ANNEAL_BURN": "sweeps per temperature", "ANNEAL_SAMPLES": "sweeps per temperature",
    "N_WALKERS": "walkers", "WARM_UP": "Metropolis sweeps at T_MAX", "SETUP":
    "sweeps per walker", "N_BURN": "sweeps", "N_SAMPLES": "samples, one per sweep",
    "CONFIGS_PER_BIN": "configurations per bin", "asro": "dimensionless",
}


def available_cores():
    """Return the number of cores this process may run on.

    Returns
    -------
    int
        Cores in the process's affinity mask where the OS reports one, else all cores.
    """
    if hasattr(os, "sched_getaffinity"):   # Linux: respects batch-system core limits
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def read_run_file(path):
    """Return the run file at `path` as a dict of tables, with its paths resolved.

    Every table and key of `RUN_FILE_KEYS` is required, and each value is checked: whole
    numbers against `MINIMUMS`, 0 < `T_min` < `T_max`, and `alloy` and `output` as paths in
    quotes, resolved against the run file's folder.

    Parameters
    ----------
    path : path-like
        The TOML run file.

    Returns
    -------
    dict
        One dict per table (`run`, `annealing`, `wang_landau`, `sampler`) of its keys and
        values, with `run["alloy"]` and `run["output"]` as absolute `pathlib.Path`.

    Raises
    ------
    ValueError
        If the file is not valid TOML, a table or key is missing or unknown, or a value is
        out of range or of the wrong type.
    """
    path = Path(path)
    with open(path, "rb") as f:
        try:
            doc = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path}: {e}") from None

    unknown = sorted(set(doc) - set(RUN_FILE_KEYS))
    if unknown:
        raise ValueError(f"{path}: unknown table(s) {unknown}; expected "
                         f"{list(RUN_FILE_KEYS)}")
    settings = {}
    for where, keys in RUN_FILE_KEYS.items():
        table = alloy._require(doc, where, "top level", path)
        unknown = sorted(set(table) - set(keys))
        if unknown:
            raise ValueError(f"{path}: unknown key(s) {unknown} in [{where}]")
        settings[where] = {key: alloy._require(table, key, where, path) for key in keys}

    run = settings["run"]
    lengths = run["lengths"]
    if (not isinstance(lengths, list) or len(lengths) != 3
            or not all(_is_whole(n) and n > 0 for n in lengths)):
        raise ValueError(f"{path}: lengths in [run] must be 3 positive whole numbers, "
                         f"got {lengths!r}")
    for (where, key), low in MINIMUMS.items():
        value = settings[where][key]
        if not _is_whole(value) or value < low:
            raise ValueError(f"{path}: {key} in [{where}] must be a whole number of at "
                             f"least {low}, got {value!r}")
    annealing = settings["annealing"]
    T_max, T_min = annealing["T_max"], annealing["T_min"]
    if not all(isinstance(T, (int, float)) and not isinstance(T, bool) for T in (T_max, T_min)) \
            or not 0 < T_min < T_max < float("inf"):
        raise ValueError(f"{path}: [annealing] needs 0 < T_min < T_max in kelvin, got "
                         f"T_min = {T_min!r}, T_max = {T_max!r}")
    for key in ("alloy", "output"):
        if not isinstance(run[key], str) or not run[key]:
            raise ValueError(f"{path}: {key} in [run] must be a path in quotes, "
                             f"got {run[key]!r}")
    run["alloy"] = (path.parent / run["alloy"]).resolve()
    run["output"] = (path.parent / run["output"]).resolve()
    return settings


def _is_whole(value):
    """Return True for an int that is not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def check_run(run_file, n_proc=1, force=False):
    """Return the settings of `run_file` once everything a run needs is checked.

    Checks the run file, the alloy and that its lattice is 3D, `n_proc` against the cores
    available, and that the output may be written. Creates the output's folder if missing.

    Parameters
    ----------
    run_file : path-like
        The TOML run file.
    n_proc : int, default 1
        Number of Wang-Landau walkers, one core each.
    force : bool, default False
        Allow an existing output file to be replaced.

    Returns
    -------
    dict
        Run-file tables, as returned by `read_run_file`.

    Raises
    ------
    ValueError
        If the run file or the alloy is invalid, the alloy's lattice is 2D, or `n_proc` is
        not between 1 and the cores available.
    FileExistsError
        If the output exists and `force` is False.
    IsADirectoryError
        If the output is a folder.
    PermissionError
        If the output's folder cannot be written to.
    """
    settings = read_run_file(run_file)
    cores = available_cores()
    if not 1 <= n_proc <= cores:
        raise ValueError(f"--n-proc must be between 1 and the {cores} core(s) available, "
                         f"got {n_proc}")
    spec = alloy.load_alloy(settings["run"]["alloy"])
    if spec.lattice not in lattice.LATTICES_3D:
        raise ValueError(f"{settings['run']['alloy']}: pybrawl-run supports the 3D lattices "
                         f"{tuple(lattice.LATTICES_3D)}, not {spec.lattice!r}")
    output = settings["run"]["output"]
    if output.is_dir():
        raise IsADirectoryError(f"output {output} is a folder")
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; use --force to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(output.parent, os.W_OK):
        raise PermissionError(f"cannot write to {output.parent}")
    return settings


def setup(alloy_file, lengths, seed):
    """Return the alloy, the Model of any-pair swaps on its lattice, and a seeded generator.

    Prints a description of the lattice, the atom count and the shells.

    Parameters
    ----------
    alloy_file : path-like
        The alloy TOML file.
    lengths : sequence of int
        Supercell size in unit cells along each of the 3 axes.
    seed : int
        Seed of the random number generator.

    Returns
    -------
    spec : pybrawl.alloy.Alloy
        The alloy.
    mdl : pybrawl.model.Model
        Swap model with the alloy's pair interactions on the lattice.
    rng : numpy.random.Generator
        Generator seeded with `seed`.
    """
    spec = alloy.load_alloy(path=alloy_file)
    shells = lattice.shell_neighbours_3d(lengths=tuple(lengths), n_shells=spec.n_shells,
                                         name=spec.lattice, c_over_a=spec.c_over_a)
    mdl = model.Model(kind="swap", move=model.any_pair, V=spec.pair_matrices(),
                      shell_table=shells)
    print(alloy.describe_run(alloy=spec, lengths=lengths, shell_table=shells))
    return spec, mdl, np.random.default_rng(seed)


def _random_start(spec, mdl, rng):
    """Return a random configuration with the alloy's composition, and its energy."""
    species = spec.initial_species(n_sites=mdl.n_sites, rng=rng)
    energy = hamiltonian.total_energy(species=species, neighbours=mdl.neighbours,
                                      shell_of_column=mdl.shell_of_column, V=mdl.V)
    return species, energy


def anneal(spec, mdl, rng, T_max, T_min, n_temperatures, n_burn, n_samples):
    """Return the annealing trajectory from a random start down a geometric temperature ladder.

    Prints the energy per atom of the random start.

    Parameters
    ----------
    spec : pybrawl.alloy.Alloy
        The alloy, for the composition of the random start.
    mdl : pybrawl.model.Model
        The model to sample.
    rng : numpy.random.Generator
        Random number generator.
    T_max, T_min : float
        Hottest and coldest temperatures of the ladder, K.
    n_temperatures : int
        Number of temperatures in the ladder, geometrically spaced.
    n_burn : int
        Metropolis sweeps discarded at each temperature.
    n_samples : int
        Samples recorded at each temperature, one per sweep.

    Returns
    -------
    pandas.DataFrame
        One row per sample, hottest first, with columns `energy` (meV, total), `rung`
        (index in the ladder) and `T` (K).
    """
    species, energy = _random_start(spec=spec, mdl=mdl, rng=rng)
    print(f"random start: E / N = {energy / mdl.n_sites:.2f} meV / atom")
    temperatures = np.geomspace(T_max, T_min, n_temperatures)
    betas = np.array([units.beta_from_kelvin(T_kelvin=T) for T in temperatures])
    trajectory = callers.annealing(species=species, energy=energy, rng=rng, model=mdl,
                                   beta_r=betas, n_burn=n_burn, n_samples=n_samples)
    trajectory["T"] = temperatures[trajectory["rung"]]
    return trajectory


def energy_range(anneal, T_max, n_bins, n_sites):
    """Return the Wang-Landau energy range from an annealing trajectory, and print it.

    The bins run from the lowest annealing energy, with two spare bins below, to two
    standard deviations above the mean energy at `T_max`.

    Parameters
    ----------
    anneal : pandas.DataFrame
        Annealing trajectory from `anneal`, with columns `energy` (meV, total) and `T` (K).
    T_max : float
        Hottest temperature of the ladder, K.
    n_bins : int
        Number of energy bins.
    n_sites : int
        Number of lattice sites, for the per-atom values printed.

    Returns
    -------
    e_min : float
        Centre of bin 0, meV, total over all sites.
    bin_width : float
        Bin width, meV, total over all sites.
    """
    hottest = anneal.loc[anneal["T"] == T_max, "energy"]
    e_top = hottest.mean() + 2 * hottest.std()
    e_bottom = anneal["energy"].min()
    bin_width = (e_top - e_bottom) / (n_bins - 3)
    e_min = e_bottom - 2 * bin_width   # centre of bin 0
    print(f"range {e_bottom / n_sites:.2f} to {e_top / n_sites:.2f} meV / atom, "
          f"{n_bins} bins of {bin_width / n_sites:.2f} meV / atom")
    return e_min, bin_width


def estimate_ln_g(spec, mdl, rng, T_max, warm_up, e_min, bin_width, n_bins, n_walkers,
                  setup):
    """Return the Wang-Landau estimate of ln g from `callers.wang_landau`.

    All `n_walkers` walkers start from one random configuration after `warm_up` Metropolis
    sweeps at `T_max`, and run for `setup` sweeps each. Prints the sweeps run and the bins
    visited.

    Parameters
    ----------
    spec : pybrawl.alloy.Alloy
        The alloy, for the composition of the random start.
    mdl : pybrawl.model.Model
        The model to sample.
    rng : numpy.random.Generator
        Random number generator.
    T_max : float
        Temperature of the warm-up, K.
    warm_up : int
        Metropolis sweeps at `T_max` before Wang-Landau.
    e_min : float
        Centre of bin 0, meV, total over all sites.
    bin_width : float
        Bin width, meV, total over all sites.
    n_bins : int
        Number of energy bins.
    n_walkers : int
        Number of walkers sharing ln g.
    setup : int
        Wang-Landau sweeps per walker.

    Returns
    -------
    ln_g : (n_bins,) ndarray
        ln g on the bins, smallest entry 0 and -inf where never visited.
    halving_sweeps : ndarray
        Sweeps per walker at each halving of log f and at the end.
    halving_log_f : ndarray
        log f at each halving and at the end.
    walkers : list of tuple
        Each walker's final (species, energy), energy in meV, total.
    """
    species, energy = _random_start(spec=spec, mdl=mdl, rng=rng)
    beta = units.beta_from_kelvin(T_kelvin=T_max)
    for _ in range(warm_up):
        energy, _ = sweeps.metropolis(species=species, beta=beta, energy=energy, rng=rng,
                                      model=mdl)
    result = callers.wang_landau(starts=[(species, energy)] * n_walkers, rng=rng,
                                 model=mdl, e_min=e_min, bin_width=bin_width,
                                 n_bins=n_bins, log_f_fin=0, max_sweeps=setup)
    ln_g, halving_sweeps = result[0], result[1]
    print(f"{n_walkers} walker(s) x {halving_sweeps[-1]} sweeps, "
          f"{np.isfinite(ln_g).sum()} of {n_bins} bins visited")
    return result


def coverage(ln_g, e_min, bin_width, anneal, n_sites):
    """Print the energies Wang-Landau reached against the lowest annealing energy.

    Also prints, if any, the highest temperature at which the annealing mean energy lies
    below the lowest bin visited.

    Parameters
    ----------
    ln_g : (n_bins,) ndarray
        ln g on the bins, -inf where never visited.
    e_min : float
        Centre of bin 0, meV, total over all sites.
    bin_width : float
        Bin width, meV, total over all sites.
    anneal : pandas.DataFrame
        Annealing trajectory from `anneal`, with columns `energy` (meV, total) and `T` (K).
    n_sites : int
        Number of lattice sites, for the per-atom values printed.
    """
    # Below the lowest energy in ln g, Boltzmann averages are missing those states:
    # roughly, they are wrong at temperatures where the annealing mean is lower still.
    bin_energy = e_min + bin_width * np.arange(len(ln_g))
    e_low, e_high = bin_energy[np.isfinite(ln_g)][[0, -1]] / n_sites
    e_bottom = anneal["energy"].min() / n_sites
    print(f"visited: E / N from {e_low:.2f} to {e_high:.2f} meV / atom")
    print(f"lowest annealing energy {e_bottom:.2f} meV / atom, "
          f"{e_low - e_bottom:.2f} meV / atom below the ln g used")
    means = anneal.groupby("T")["energy"].mean() / n_sites
    below = means.index[means < e_low]
    if len(below):
        print(f"annealing mean is below that from T = {below.max():.0f} K down: "
              "<E> and C there are missing the lowest states")


def sample(mdl, rng, walkers, e_min, bin_width, n_bins, ln_g, n_burn, n_samples,
           configs_per_bin):
    """Return a flat-histogram trajectory from the first walker, with `ln_g` fixed.

    Runs `callers.wang_landau_sampler`, recording the Warren-Cowley parameters as the
    observable `asro`. The first walker's species array is changed in place.

    Parameters
    ----------
    mdl : pybrawl.model.Model
        The model to sample.
    rng : numpy.random.Generator
        Random number generator.
    walkers : list of tuple
        Each walker's (species, energy), from `estimate_ln_g`.
    e_min : float
        Centre of bin 0, meV, total over all sites.
    bin_width : float
        Bin width, meV, total over all sites.
    n_bins : int
        Number of energy bins.
    ln_g : (n_bins,) ndarray
        ln g on the bins, -inf where never visited.
    n_burn : int
        Sweeps discarded before sampling.
    n_samples : int
        Samples recorded, one per sweep.
    configs_per_bin : int
        Configurations kept per bin by reservoir sampling.

    Returns
    -------
    samples : pandas.DataFrame
        One row per sample, with columns `energy` (meV, total), `asro` (one
        (n_shells, n_species, n_species) array per row) and `ln_g`.
    configs : (n_bins, configs_per_bin, n_sites) ndarray or None
        Kept configurations; None if `configs_per_bin` is 0.
    config_energy : (n_bins, configs_per_bin) ndarray or None
        Their energies, meV, total; NaN for empty slots. None if `configs_per_bin` is 0.
    """
    species = walkers[0][0]
    energy = hamiltonian.total_energy(species=species, neighbours=mdl.neighbours,
                                      shell_of_column=mdl.shell_of_column, V=mdl.V)
    # alpha[n, p, q] for shell n and species p, q, at every sample.
    asro = {"asro": lambda s: observables.warren_cowley(
        species=s, neighbours=mdl.neighbours, shell_of_column=mdl.shell_of_column,
        n_species=mdl.n_species)}
    result = callers.wang_landau_sampler(
        species=species, energy=energy, rng=rng, model=mdl, e_min=e_min,
        bin_width=bin_width, n_bins=n_bins, ln_g=ln_g, n_burn=n_burn, n_samples=n_samples,
        observables=asro, configs_per_bin=configs_per_bin)
    if configs_per_bin == 0:
        return result, None, None
    return result


def save(settings, n_walkers, n_sites, e_min, bin_width, ln_g, halving_sweeps,
         halving_log_f, samples, configs, config_energy):
    """Write the run to the HDF5 file `settings["run"]["output"]`.

    The settings are saved under the notebook's names, with their units.

    Parameters
    ----------
    settings : dict
        Run-file tables, as returned by `read_run_file`.
    n_walkers : int
        Number of Wang-Landau walkers.
    n_sites : int
        Number of lattice sites.
    e_min : float
        Centre of bin 0, meV, total over all sites.
    bin_width : float
        Bin width, meV, total over all sites.
    ln_g : (n_bins,) ndarray
        ln g on the bins, -inf where never visited.
    halving_sweeps, halving_log_f : ndarray
        Sweeps per walker and log f at each halving and at the end, from `estimate_ln_g`.
    samples : pandas.DataFrame
        The sampler's trajectory, from `sample`.
    configs : (n_bins, configs_per_bin, n_sites) ndarray or None
        Kept configurations, from `sample`; None stores none.
    config_energy : (n_bins, configs_per_bin) ndarray or None
        Their energies, meV, total; NaN for empty slots.
    """
    paths, annealing = settings["run"], settings["annealing"]
    wl, sampler = settings["wang_landau"], settings["sampler"]
    database.save_wang_landau(
        path=paths["output"], alloy_file=paths["alloy"], lengths=tuple(paths["lengths"]),
        n_sites=n_sites, e_min=e_min, bin_width=bin_width, n_bins=wl["n_bins"], ln_g=ln_g,
        halving_sweeps=halving_sweeps, halving_log_f=halving_log_f, samples=samples,
        configs=configs, config_energy=config_energy, seed=paths["seed"],
        settings={
            "T_MAX": annealing["T_max"], "T_MIN": annealing["T_min"],
            "N_TEMPERATURES": annealing["n_temperatures"],
            "ANNEAL_BURN": annealing["n_burn"], "ANNEAL_SAMPLES": annealing["n_samples"],
            "N_WALKERS": n_walkers, "WARM_UP": wl["warm_up"], "SETUP": wl["setup"],
            "N_BURN": sampler["n_burn"], "N_SAMPLES": sampler["n_samples"],
            "CONFIGS_PER_BIN": sampler["configs_per_bin"],
        },
        units=SETTING_UNITS,
    )


def run(settings, n_proc=1):
    """Run every stage, with `n_proc` Wang-Landau walkers, and save the run.

    Prints each stage's output and a summary of the saved file.

    Parameters
    ----------
    settings : dict
        Run-file tables, as returned by `check_run`.
    n_proc : int, default 1
        Number of Wang-Landau walkers, one thread each.
    """
    paths, annealing = settings["run"], settings["annealing"]
    wl, sampler = settings["wang_landau"], settings["sampler"]

    header.section("Setup")

    spec, mdl, rng = setup(alloy_file=paths["alloy"], lengths=paths["lengths"],
                           seed=paths["seed"])

    header.section("Annealing")
    
    n_sites = mdl.n_sites
    trajectory = anneal(spec=spec, mdl=mdl, rng=rng, T_max=annealing["T_max"],
                        T_min=annealing["T_min"],
                        n_temperatures=annealing["n_temperatures"],
                        n_burn=annealing["n_burn"], n_samples=annealing["n_samples"])
    e_min, bin_width = energy_range(anneal=trajectory, T_max=annealing["T_max"],
                                    n_bins=wl["n_bins"], n_sites=n_sites)

    header.section("Wang-Landau")
    ln_g, halving_sweeps, halving_log_f, walkers = estimate_ln_g(
        spec=spec, mdl=mdl, rng=rng, T_max=annealing["T_max"], warm_up=wl["warm_up"],
        e_min=e_min, bin_width=bin_width, n_bins=wl["n_bins"], n_walkers=n_proc,
        setup=wl["setup"])
    coverage(ln_g=ln_g, e_min=e_min, bin_width=bin_width, anneal=trajectory,
             n_sites=n_sites)

    header.section("Sampling")
    samples, configs, config_energy = sample(
        mdl=mdl, rng=rng, walkers=walkers, e_min=e_min, bin_width=bin_width,
        n_bins=wl["n_bins"], ln_g=ln_g, n_burn=sampler["n_burn"],
        n_samples=sampler["n_samples"], configs_per_bin=sampler["configs_per_bin"])

    n_anneal = annealing["n_temperatures"] * (annealing["n_burn"] + annealing["n_samples"])
    n_setup = n_proc * halving_sweeps[-1]
    total = n_anneal + wl["warm_up"] + n_setup + sampler["n_burn"] + len(samples)
    print("\n")
    print(f"annealing {n_anneal} + warm-up {wl['warm_up']} + setup {n_setup} + burn-in "
          f"{sampler['n_burn']} + {len(samples)} samples = {total} sweeps in all")

    save(settings=settings, n_walkers=n_proc, n_sites=n_sites, e_min=e_min,
         bin_width=bin_width, ln_g=ln_g, halving_sweeps=halving_sweeps,
         halving_log_f=halving_log_f, samples=samples, configs=configs,
         config_energy=config_energy)
    header.section("Database")
    print(database.describe(path=header.shown(path=paths["output"])))


def main(argv=None):
    """Entry point of `pybrawl-run`.

    Checks the run with `check_run` before simulating, then runs it with `run`.

    Parameters
    ----------
    argv : sequence of str or None, default None
        Command-line arguments; None reads `sys.argv`.

    Raises
    ------
    SystemExit
        Through argparse, on bad arguments or a run that fails `check_run`.
    """
    parser = argparse.ArgumentParser(
        prog="pybrawl-run",
        description="Anneal, estimate the density of states by Wang-Landau, sample with it "
                    "fixed, and save the run to one HDF5 file. Every setting is in the run "
                    "file; see tutorial/runs/example_alticrmo.toml.")
    parser.add_argument("run_file", type=Path, help="the TOML run file")
    parser.add_argument("--n-proc", type=int, default=1,
                        help="Wang-Landau walkers, one core each (default 1); at most the "
                             "cores available. The result depends on it.")
    parser.add_argument("--force", action="store_true",
                        help="replace the output file if it exists")
    args = parser.parse_args(argv)
    try:
        settings = check_run(run_file=args.run_file, n_proc=args.n_proc, force=args.force)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    started = header.start(program="pybrawl-run")
    run(settings=settings, n_proc=args.n_proc)
    header.finish(started=started)
