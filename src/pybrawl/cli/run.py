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

# Units of the settings saved in the database, by their saved names.
SETTING_UNITS = {
    "T_MAX": "K", "T_MIN": "K", "N_TEMPERATURES": "temperatures",
    "ANNEAL_BURN": "sweeps per temperature", "ANNEAL_SAMPLES": "sweeps per temperature",
    "N_WALKERS": "walkers", "WARM_UP": "Metropolis sweeps at T_MAX", "SETUP":
    "sweeps per walker", "N_BURN": "sweeps", "N_SAMPLES": "samples, one per sweep",
    "CONFIGS_PER_BIN": "configurations per bin", "asro": "dimensionless",
}


def available_cores():
    """Return the number of cores this process may run on."""
    if hasattr(os, "sched_getaffinity"):   # Linux: respects batch-system core limits
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def read_run_file(path):
    """Return the run file at `path` as a dict of tables, `alloy` and `output` resolved
    against its folder; raise ValueError naming any missing or unknown table or key."""
    path = Path(path)
    with open(path, "rb") as f:
        doc = tomllib.load(f)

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
            or not all(isinstance(n, int) and n > 0 for n in lengths)):
        raise ValueError(f"{path}: lengths in [run] must be 3 positive whole numbers, "
                         f"got {lengths!r}")
    run["alloy"] = (path.parent / run["alloy"]).resolve()
    run["output"] = (path.parent / run["output"]).resolve()
    return settings


def check_run(run_file, n_proc=1, force=False):
    """Return the settings of `run_file` once everything a run needs is checked: the file,
    the alloy, n_proc against the cores available, and that the output may be written.
    Creates the output's folder if missing."""
    settings = read_run_file(run_file)
    cores = available_cores()
    if not 1 <= n_proc <= cores:
        raise ValueError(f"--n-proc must be between 1 and the {cores} core(s) available, "
                         f"got {n_proc}")
    alloy.load_alloy(settings["run"]["alloy"])
    output = settings["run"]["output"]
    if output.exists() and not force:
        raise FileExistsError(f"{output} exists; use --force to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    return settings


def setup(alloy_file, lengths, seed):
    """Return (spec, mdl, rng): the alloy, the Model of any-pair swaps on the lattice, and
    the generator seeded with `seed`."""
    spec = alloy.load_alloy(path=alloy_file)
    shells = lattice.shell_neighbours_3d(lengths=tuple(lengths), n_shells=spec.n_shells,
                                         name=spec.lattice)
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
    """Return the annealing trajectory from a random start down a geometric ladder from
    T_max to T_min (kelvin), with a column `T`."""
    species, energy = _random_start(spec=spec, mdl=mdl, rng=rng)
    print(f"random start: E / N = {energy / mdl.n_sites:.2f} meV")
    temperatures = np.geomspace(T_max, T_min, n_temperatures)
    betas = np.array([units.beta_from_kelvin(T_kelvin=T) for T in temperatures])
    trajectory = callers.annealing(species=species, energy=energy, rng=rng, model=mdl,
                                   beta_r=betas, n_burn=n_burn, n_samples=n_samples)
    trajectory["T"] = temperatures[trajectory["rung"]]
    return trajectory


def energy_range(anneal, T_max, n_bins, n_sites):
    """Return (e_min, bin_width): n_bins bins from the lowest annealing energy, with two
    spare below, to two standard deviations above the mean at T_max."""
    hottest = anneal.loc[anneal["T"] == T_max, "energy"]
    e_top = hottest.mean() + 2 * hottest.std()
    e_bottom = anneal["energy"].min()
    bin_width = (e_top - e_bottom) / (n_bins - 3)
    e_min = e_bottom - 2 * bin_width   # centre of bin 0
    print(f"range {e_bottom / n_sites:.2f} to {e_top / n_sites:.2f} meV / atom, "
          f"{n_bins} bins of {bin_width / n_sites:.2f} meV")
    return e_min, bin_width


def estimate_ln_g(spec, mdl, rng, T_max, warm_up, e_min, bin_width, n_bins, n_walkers,
                  setup):
    """Return `callers.wang_landau`'s (ln_g, halving_sweeps, halving_log_f, walkers), its
    n_walkers walkers starting from one random configuration after warm_up Metropolis
    sweeps at T_max, run for `setup` sweeps each."""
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
    """Print the energies Wang-Landau reached against the lowest annealing energy, and the
    temperatures whose annealing mean lies below them."""
    # Below the lowest energy in ln g, Boltzmann averages are missing those states:
    # roughly, they are wrong at temperatures where the annealing mean is lower still.
    bin_energy = e_min + bin_width * np.arange(len(ln_g))
    e_low, e_high = bin_energy[np.isfinite(ln_g)][[0, -1]] / n_sites
    e_bottom = anneal["energy"].min() / n_sites
    print(f"visited: E / N from {e_low:.2f} to {e_high:.2f} meV")
    print(f"lowest annealing energy {e_bottom:.2f} meV, {e_low - e_bottom:.2f} meV / atom "
          "below the ln g used")
    means = anneal.groupby("T")["energy"].mean() / n_sites
    below = means.index[means < e_low]
    if len(below):
        print(f"annealing mean is below that from T = {below.max():.0f} K down: "
              "<E> and C there are missing the lowest states")


def sample(mdl, rng, walkers, e_min, bin_width, n_bins, ln_g, n_burn, n_samples,
           configs_per_bin):
    """Return `callers.wang_landau_sampler`'s (samples, configs, config_energy) from the
    first walker, with the Warren-Cowley parameters as the observable `asro`."""
    species = walkers[0][0]
    energy = hamiltonian.total_energy(species=species, neighbours=mdl.neighbours,
                                      shell_of_column=mdl.shell_of_column, V=mdl.V)
    # alpha[n, p, q] for shell n and species p, q, at every sample.
    asro = {"asro": lambda s: observables.warren_cowley(
        species=s, neighbours=mdl.neighbours, shell_of_column=mdl.shell_of_column,
        n_species=mdl.n_species)}
    return callers.wang_landau_sampler(
        species=species, energy=energy, rng=rng, model=mdl, e_min=e_min,
        bin_width=bin_width, n_bins=n_bins, ln_g=ln_g, n_burn=n_burn, n_samples=n_samples,
        observables=asro, configs_per_bin=configs_per_bin)


def save(settings, n_walkers, n_sites, e_min, bin_width, ln_g, halving_sweeps,
         halving_log_f, samples, configs, config_energy):
    """Write the run to settings["run"]["output"], its settings under the notebook's names
    with their units."""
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
    """Run every stage on settings from `check_run`, with n_proc walkers, and save."""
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
    print(database.describe(path=paths["output"]))


def main(argv=None):
    """Entry point of `pybrawl-run`."""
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
