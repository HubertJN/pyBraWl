"""Physics checks on the Metropolis and Wang-Landau sweeps."""

import numpy as np
import pytest

from pybrawl import callers, hamiltonian, lattice, model, sweeps

# Ising model: species 0 is spin -1 and species 1 is spin +1. The energy
# E = -J sum_<ij> s_i s_j becomes a single-shell pair-energy matrix V[0, a, b] = -J s_a s_b.
J = 1.0
SPIN = np.array([-1, 1])
V_ISING = (-J * np.outer(SPIN, SPIN))[None, :, :]

SWAP_MOVES = {"any_pair": model.any_pair, "nearest_neighbour": model.nearest_neighbour}


# Conservation


@pytest.mark.parametrize("move", list(SWAP_MOVES))
def test_swaps_conserve_composition_and_energy(move):
    """Swaps conserve composition, and the running energy matches a full recompute."""
    shells = lattice.shell_neighbours_3d((4, 4, 4), 1, "cubic")
    mdl = model.Model("swap", SWAP_MOVES[move], V_ISING, shells)

    rng = np.random.default_rng(0)
    species = np.zeros(4 * 4 * 4, dtype=np.int8)
    species[: species.size // 2] = 1
    rng.shuffle(species)
    n_up = species.sum()
    energy = hamiltonian.total_energy(species, shells.table, shells.shell_of_column, V_ISING)

    for _ in range(100):
        energy, _ = sweeps.metropolis(species, 0.5, energy, rng, mdl)

        assert species.sum() == n_up
        recomputed = hamiltonian.total_energy(
            species, shells.table, shells.shell_of_column, V_ISING
        )
        assert np.isclose(energy, recomputed)


@pytest.mark.parametrize("move", list(SWAP_MOVES))
def test_wang_landau_conserves_composition_and_energy(move):
    """Wang-Landau swaps conserve composition, and the running energy matches a recompute."""
    shells = lattice.shell_neighbours_3d((4, 4, 4), 1, "cubic")
    mdl = model.Model("swap", SWAP_MOVES[move], V_ISING, shells)

    rng = np.random.default_rng(0)
    species = np.zeros(4 * 4 * 4, dtype=np.int8)
    species[: species.size // 2] = 1
    rng.shuffle(species)
    n_up = species.sum()
    energy = hamiltonian.total_energy(species, shells.table, shells.shell_of_column, V_ISING)

    # Unit bins from -192 to 192 cover every energy of 192 bonds with |J| = 1.
    ln_g, hist = np.zeros(385), np.zeros(385, dtype=np.int64)
    for _ in range(100):
        energy, _ = sweeps.wang_landau(species, energy, rng, mdl, ln_g, hist, 1.0, -192.0, 1.0)

        assert species.sum() == n_up
        recomputed = hamiltonian.total_energy(
            species, shells.table, shells.shell_of_column, V_ISING
        )
        assert np.isclose(energy, recomputed)


# Exact Boltzmann sampling
#
# A 3 x 3 square Ising lattice with flip dynamics has 2^9 = 512 states, few enough to sum
# the partition function and the Boltzmann average exactly.

LENGTHS_2D = (3, 3)
N_BURN = 1_000
N_BLOCKS = 20
BLOCK_LENGTH = 1_000


def all_energies(shells):
    """Return the energy of every spin configuration of the lattice."""
    n_sites = shells.table.shape[0]
    # Row k holds the binary digits of k: every configuration exactly once.
    states = (np.arange(2**n_sites)[:, None] >> np.arange(n_sites)) & 1
    return np.array([
        hamiltonian.total_energy(state, shells.table, shells.shell_of_column, V_ISING)
        for state in states
    ])


def exact_mean_energy(energies, beta):
    """Return the Boltzmann average <E> at inverse temperature beta."""
    # Subtracting the minimum energy avoids overflow and cancels between top and bottom.
    weights = np.exp(-beta * (energies - energies.min()))
    return (weights * energies).sum() / weights.sum()


def log_partition_function(energies, beta):
    """Return ln Z = ln sum exp(-beta E) at inverse temperature beta."""
    e_min = energies.min()
    return -beta * e_min + np.log(np.exp(-beta * (energies - e_min)).sum())


def blocked_mean(values, mask=None):
    """Return the mean of `values` and its standard error over N_BLOCKS blocks, averaging
    only where `mask` is True if given."""
    values = values.reshape(N_BLOCKS, BLOCK_LENGTH)
    if mask is None:
        block_means = values.mean(axis=1)
    else:
        mask = mask.reshape(N_BLOCKS, BLOCK_LENGTH)
        block_means = (values * mask).sum(axis=1) / mask.sum(axis=1)
    return block_means.mean(), block_means.std(ddof=1) / np.sqrt(N_BLOCKS)


def ising_flip_model():
    """Return the 3 x 3 flip model, a random starting configuration and its energy."""
    shells = lattice.shell_neighbours_2d(LENGTHS_2D)
    mdl = model.Model("flip", model.flip, V_ISING, shells)
    rng = np.random.default_rng(0)
    species = rng.integers(0, 2, size=mdl.n_sites)
    energy = hamiltonian.total_energy(species, shells.table, shells.shell_of_column, V_ISING)
    return shells, mdl, rng, species, energy


def test_metropolis_mean_energy_matches_enumeration():
    """Metropolis <E> matches the exact sum within 4 blocking standard errors."""
    beta = 0.4
    shells, mdl, rng, species, energy = ising_flip_model()
    exact = exact_mean_energy(all_energies(shells), beta)

    samples = np.empty(N_BURN + N_BLOCKS * BLOCK_LENGTH)
    for t in range(samples.size):
        energy, _ = sweeps.metropolis(species, beta, energy, rng, mdl)
        samples[t] = energy

    mc_mean, std_error = blocked_mean(samples[N_BURN:])

    assert std_error > 0
    assert abs(mc_mean - exact) < 4 * std_error, (
        f"exact {exact:.4f}, Metropolis {mc_mean:.4f} +- {std_error:.4f}"
    )


# The ladder of betas the annealing test steps down.
BETA_R = np.array([0.2, 0.3, 0.4])


def test_annealing_matches_enumeration():
    """Annealing down the three-rung ladder gives the exact <E> on every rung, within 4
    blocking standard errors."""
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells)

    run = callers.annealing(species, energy, rng, mdl, BETA_R, N_BURN,
                            N_BLOCKS * BLOCK_LENGTH, progress=False)

    for r, beta in enumerate(BETA_R):
        on_rung = run.loc[run["rung"] == r, "energy"].to_numpy()
        mc_mean, std_error = blocked_mean(on_rung)
        exact = exact_mean_energy(energies, beta)
        assert abs(mc_mean - exact) < 4 * std_error, (
            f"rung {r}: exact {exact:.4f}, annealing {mc_mean:.4f} +- {std_error:.4f}"
        )


# Density of states


def test_wang_landau_matches_enumeration():
    """Wang-Landau with default settings, run until log f reaches log_f_fin under 1/t,
    finds exactly the occupied energy levels, and ln g on them matches the exact count of
    states within 0.1; over 20 seeds the worst error is ~0.05."""
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    ln_g, _, _ = callers.wang_landau(
        species, energy, rng, mdl, e_min, bin_width, n_bins, progress=False
    )

    exact = np.full(n_bins, -np.inf)
    exact[np.round((levels - e_min) / bin_width).astype(int)] = np.log(counts)
    occupied = np.isfinite(exact)
    assert np.array_equal(np.isfinite(ln_g), occupied)

    # Both are fixed only up to a constant: compare relative to the lowest level.
    estimate, exact = ln_g[occupied] - ln_g[0], exact[occupied] - exact[0]
    assert np.allclose(estimate, exact, atol=0.1), f"estimated {estimate}, exact {exact}"


def test_wang_landau_one_over_t_matches_enumeration_at_fixed_cost():
    """With 1/t and default settings, Wang-Landau runs exactly max_sweeps sweeps and ln g
    matches the exact counts within 0.1; over 20 seeds the worst error is ~0.09."""
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    ln_g, sweeps_done, _ = callers.wang_landau(
        species, energy, rng, mdl, e_min, bin_width, n_bins, max_sweeps=20_000,
        progress=False
    )

    assert sweeps_done[-1] == 20_000
    on_level = np.round((levels - e_min) / bin_width).astype(int)
    estimate = ln_g[on_level] - ln_g[on_level[0]]
    exact = np.log(counts) - np.log(counts[0])
    assert np.allclose(estimate, exact, atol=0.1), f"estimated {estimate}, exact {exact}"


def test_wang_landau_sampler_matches_enumeration():
    """With the exact ln g, each level gets an equal share of the samples, and reweighting
    by exp(-beta E + ln g) gives the exact <E>, both within 4 blocking standard errors."""
    beta = 0.4
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1
    ln_g = np.full(n_bins, -np.inf)
    ln_g[np.round((levels - e_min) / bin_width).astype(int)] = np.log(counts)

    run = callers.wang_landau_sampler(
        species, energy, rng, mdl, e_min, bin_width, n_bins, ln_g=ln_g, n_burn=N_BURN,
        n_samples=N_BLOCKS * BLOCK_LENGTH, progress=False
    )
    samples = run["energy"].to_numpy()

    for level in levels:
        fraction, std_error = blocked_mean((samples == level).astype(float))
        assert abs(fraction - 1 / len(levels)) < 4 * std_error, (
            f"E = {level}: visited {fraction:.3f} +- {std_error:.3f} of the time"
        )

    # Reweight within each block: <E> = sum(w E) / sum(w), w = exp(-beta E + ln g).
    log_w = -beta * samples + run["ln_g"].to_numpy()
    w = np.exp(log_w - log_w.max()).reshape(N_BLOCKS, BLOCK_LENGTH)
    block_means = (w * samples.reshape(N_BLOCKS, BLOCK_LENGTH)).sum(axis=1) / w.sum(axis=1)
    mc_mean, std_error = block_means.mean(), block_means.std(ddof=1) / np.sqrt(N_BLOCKS)
    exact = exact_mean_energy(energies, beta)
    assert abs(mc_mean - exact) < 4 * std_error, (
        f"exact {exact:.4f}, reweighted {mc_mean:.4f} +- {std_error:.4f}"
    )


def test_wang_landau_parallel_matches_enumeration():
    """Four walkers sharing ln g, with default settings run until log f reaches log_f_fin,
    find exactly the occupied energy levels, and ln g on them matches the exact count of
    states within 0.1; over 20 seeds the worst error is ~0.04."""
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    ln_g, _, _, _ = callers.wang_landau_parallel(
        [(species, energy)] * 4, rng, mdl, e_min, bin_width, n_bins, progress=False
    )

    exact = np.full(n_bins, -np.inf)
    exact[np.round((levels - e_min) / bin_width).astype(int)] = np.log(counts)
    occupied = np.isfinite(exact)
    assert np.array_equal(np.isfinite(ln_g), occupied)

    # Both are fixed only up to a constant: compare relative to the lowest level.
    estimate, exact = ln_g[occupied] - ln_g[0], exact[occupied] - exact[0]
    assert np.allclose(estimate, exact, atol=0.1), f"estimated {estimate}, exact {exact}"


def test_wang_landau_parallel_is_deterministic():
    """The same seed gives exactly the same ln g with one thread and with four."""
    shells, mdl, _, species, energy = ising_flip_model()
    levels = np.unique(all_energies(shells))
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    ln_g_r = [
        callers.wang_landau_parallel(
            [(species, energy)] * 4, np.random.default_rng(1), mdl, e_min, bin_width,
            n_bins, max_sweeps=2_000, n_threads=n_threads, progress=False
        )[0]
        for n_threads in (1, 4)
    ]
    assert np.array_equal(ln_g_r[0], ln_g_r[1])


def test_wang_landau_parallel_budget():
    """With max_sweeps, every walker runs exactly max_sweeps sweeps, and each walker's
    returned energy matches a full recompute of its configuration."""
    shells, mdl, rng, species, energy = ising_flip_model()
    levels = np.unique(all_energies(shells))
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    _, sweeps_done, _, walkers = callers.wang_landau_parallel(
        [(species, energy)] * 4, rng, mdl, e_min, bin_width, n_bins, max_sweeps=5_000,
        progress=False
    )

    assert sweeps_done[-1] == 5_000
    for walker_species, walker_energy in walkers:
        recomputed = hamiltonian.total_energy(
            walker_species, shells.table, shells.shell_of_column, V_ISING
        )
        assert np.isclose(walker_energy, recomputed)
