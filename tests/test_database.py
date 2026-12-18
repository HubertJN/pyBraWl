"""Round trips of a Wang-Landau run through the HDF5 run database."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from pybrawl import (
    alloy,
    callers,
    database,
    hamiltonian,
    lattice,
    model,
    observables,
)

ALLOY_FILE = Path(__file__).parent.parent / "tutorial" / "alloys" / "example_alticrmo.toml"
LENGTHS = (2, 2, 2)
TOTAL_ENERGY = "meV, total over all sites (not per atom)"


def short_run(configs_per_bin):
    """Return a short AlTiCrMo run on 2 x 2 x 2 bcc: its Model, the Wang-Landau arguments
    and outputs, and the sampler's output with ASRO recorded."""
    spec = alloy.load_alloy(path=ALLOY_FILE)
    shells = lattice.shell_neighbours_3d(lengths=LENGTHS, n_shells=spec.n_shells,
                                         name=spec.lattice)
    mdl = model.Model(kind="swap", move=model.any_pair, V=spec.pair_matrices(),
                      shell_table=shells)
    rng = np.random.default_rng(0)
    species = spec.initial_species(n_sites=mdl.n_sites, rng=rng)
    energy = hamiltonian.total_energy(species=species, neighbours=shells.table,
                                      shell_of_column=shells.shell_of_column, V=mdl.V)
    wl = {"e_min": energy - 400.0, "bin_width": 20.0, "n_bins": 60}

    ln_g, halving_sweeps, halving_log_f, walkers = callers.wang_landau(
        starts=[(species, energy)] * 2, rng=rng, model=mdl, log_f_fin=0, max_sweeps=2_000,
        progress=False, **wl
    )
    asro = {"asro": lambda s: observables.warren_cowley(
        species=s, neighbours=mdl.neighbours, shell_of_column=mdl.shell_of_column,
        n_species=mdl.n_species)}
    output = callers.wang_landau_sampler(
        species=walkers[0][0], energy=walkers[0][1], rng=rng, model=mdl, ln_g=ln_g,
        n_burn=100, n_samples=1_000, observables=asro, configs_per_bin=configs_per_bin,
        progress=False, **wl
    )
    wl |= {"ln_g": ln_g, "halving_sweeps": halving_sweeps, "halving_log_f": halving_log_f}
    return mdl, wl, output


def test_round_trip(tmp_path):
    """Everything saved loads back exactly, ASRO to float32 precision, with its units."""
    mdl, wl, (samples, configs, config_energy) = short_run(configs_per_bin=2)
    path = tmp_path / "run.h5"
    settings = {"T_MAX": 3000.0, "N_SAMPLES": 1_000, "ALLOY_FILE": ALLOY_FILE}

    database.save_wang_landau(
        path=path, alloy_file=ALLOY_FILE, lengths=LENGTHS, n_sites=mdl.n_sites,
        samples=samples, configs=configs, config_energy=config_energy, seed=0,
        settings=settings, units={"T_MAX": "K", "asro": "dimensionless"}, **wl
    )
    run = database.load_wang_landau(path=path)

    for name in ("ln_g", "halving_sweeps", "halving_log_f"):
        assert np.array_equal(run[name], wl[name]), name
    for name in ("e_min", "bin_width", "n_bins"):
        assert run[name] == wl[name], name
    assert run["lengths"] == LENGTHS
    assert run["n_sites"] == mdl.n_sites
    assert run["seed"] == 0

    assert list(run["samples"].columns) == list(samples.columns)
    for name in ("energy", "ln_g"):
        assert np.array_equal(run["samples"][name], samples[name]), name
    assert np.allclose(np.stack(run["samples"]["asro"]), np.stack(samples["asro"]),
                       rtol=1e-6, atol=0)
    assert np.array_equal(run["configs"], configs)
    assert np.array_equal(run["config_energy"], config_energy, equal_nan=True)

    assert run["settings"] == {"T_MAX": 3000.0, "N_SAMPLES": 1_000,
                               "ALLOY_FILE": str(ALLOY_FILE)}

    positions, supercell = lattice.site_positions_3d(lengths=LENGTHS, name="bcc")
    assert run["lattice"] == "bcc"
    assert np.array_equal(run["positions"], positions)
    assert np.array_equal(run["supercell"], supercell)

    spec = alloy.load_alloy(path=ALLOY_FILE)
    assert run["alloy"].elements == spec.elements
    assert np.array_equal(run["alloy"].composition, spec.composition)
    assert np.array_equal(run["alloy"].pair_matrices(), spec.pair_matrices())

    units = run["units"]
    for name in ("wang_landau/e_min", "wang_landau/bin_width", "samples/energy",
                 "configs/energy"):
        assert units[name].startswith(TOTAL_ENERGY), name
    assert units["settings/T_MAX"] == "K"
    assert units["samples/asro"] == "dimensionless"


def test_round_trip_without_extras(tmp_path):
    """Without configurations, settings, units or seed, those load as None or empty."""
    mdl, wl, samples = short_run(configs_per_bin=0)
    path = tmp_path / "run.h5"

    database.save_wang_landau(path=path, alloy_file=ALLOY_FILE, lengths=LENGTHS,
                              n_sites=mdl.n_sites, samples=samples, **wl)
    run = database.load_wang_landau(path=path)

    assert run["configs"] is None
    assert run["config_energy"] is None
    assert run["seed"] is None
    assert run["settings"] == {}
    with h5py.File(path, "r") as f:
        assert "configs" not in f


def test_save_refuses_wrong_site_count(tmp_path):
    """Saving with n_sites that the lattice and lengths do not give raises ValueError."""
    mdl, wl, samples = short_run(configs_per_bin=0)
    with pytest.raises(ValueError, match="n_sites"):
        database.save_wang_landau(path=tmp_path / "run.h5", alloy_file=ALLOY_FILE,
                                  lengths=LENGTHS, n_sites=mdl.n_sites + 1, samples=samples,
                                  **wl)


def test_failed_save_keeps_earlier_file(tmp_path):
    """A save that fails part way leaves the earlier file at the path unchanged, and no
    partial file beside it."""
    mdl, wl, samples = short_run(configs_per_bin=0)
    path = tmp_path / "run.h5"
    database.save_wang_landau(path=path, alloy_file=ALLOY_FILE, lengths=LENGTHS,
                              n_sites=mdl.n_sites, samples=samples, **wl)
    before = path.read_bytes()

    # No samples to stack: fails after the alloy, lattice and ln g are written.
    with pytest.raises(ValueError):
        database.save_wang_landau(path=path, alloy_file=ALLOY_FILE, lengths=LENGTHS,
                                  n_sites=mdl.n_sites, samples=samples.iloc[:0], **wl)

    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.h5"]


# hcp away from the ideal axial ratio, where shell 1 is two shells of 6 neighbours.
HCP_ALLOY = """
[alloy]
elements    = ["A", "B"]
composition = [0.5, 0.5]
lattice     = "hcp"
c_over_a    = 1.58

[interactions]

[[interactions.shells]]
shell = 1
V = [[10.0, -10.0], [-10.0, 10.0]]

[[interactions.shells]]
shell = 2
V = [[10.0, -10.0], [-10.0, 10.0]]

[[interactions.shells]]
shell = 3
V = [[-5.0, 5.0], [5.0, -5.0]]
"""


def short_hcp_run(alloy_file):
    """Return a short run of the alloy in `alloy_file` on 2 x 2 x 2 hcp: its Model, the
    Wang-Landau arguments and outputs, and the sampler's samples."""
    spec = alloy.load_alloy(path=alloy_file)
    shells = lattice.shell_neighbours_3d(lengths=LENGTHS, n_shells=spec.n_shells,
                                         name=spec.lattice, c_over_a=spec.c_over_a)
    mdl = model.Model(kind="swap", move=model.any_pair, V=spec.pair_matrices(),
                      shell_table=shells)
    rng = np.random.default_rng(0)
    species = spec.initial_species(n_sites=mdl.n_sites, rng=rng)
    energy = hamiltonian.total_energy(species=species, neighbours=shells.table,
                                      shell_of_column=shells.shell_of_column, V=mdl.V)
    # Every energy of these 16 atoms lies between -560 and 480 meV.
    wl = {"e_min": -600.0, "bin_width": 20.0, "n_bins": 60}

    ln_g, halving_sweeps, halving_log_f, walkers = callers.wang_landau(
        starts=[(species, energy)] * 2, rng=rng, model=mdl, log_f_fin=0, max_sweeps=8_000,
        progress=False, **wl
    )
    samples = callers.wang_landau_sampler(
        species=walkers[0][0], energy=walkers[0][1], rng=rng, model=mdl, ln_g=ln_g,
        n_burn=100, n_samples=1_000, progress=False, **wl
    )
    wl |= {"ln_g": ln_g, "halving_sweeps": halving_sweeps, "halving_log_f": halving_log_f}
    return mdl, wl, samples


def test_round_trip_hcp_axial_ratio(tmp_path):
    """A run on hcp with c_over_a = 1.58 stores the positions and box of that axial ratio,
    not the ideal one, and loads the ratio back with the alloy."""
    alloy_file = tmp_path / "hcp.toml"
    alloy_file.write_text(HCP_ALLOY)
    mdl, wl, samples = short_hcp_run(alloy_file=alloy_file)
    path = tmp_path / "run.h5"

    database.save_wang_landau(path=path, alloy_file=alloy_file, lengths=LENGTHS,
                              n_sites=mdl.n_sites, samples=samples, **wl)
    run = database.load_wang_landau(path=path)

    positions, supercell = lattice.site_positions_3d(lengths=LENGTHS, name="hcp",
                                                     c_over_a=1.58)
    ideal_positions, _ = lattice.site_positions_3d(lengths=LENGTHS, name="hcp")
    assert run["lattice"] == "hcp"
    assert run["alloy"].c_over_a == 1.58
    assert np.array_equal(run["positions"], positions)
    assert np.array_equal(run["supercell"], supercell)
    assert not np.array_equal(run["positions"], ideal_positions)
