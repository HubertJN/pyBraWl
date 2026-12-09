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
    shells = lattice.shell_neighbours_3d(lengths=(4, 4, 4), n_shells=1, name="cubic")
    mdl = model.Model(kind="swap", move=SWAP_MOVES[move], V=V_ISING, shell_table=shells)

    rng = np.random.default_rng(0)
    species = np.zeros(4 * 4 * 4, dtype=np.int8)
    species[: species.size // 2] = 1
    rng.shuffle(species)
    n_up = species.sum()
    energy = hamiltonian.total_energy(
        species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
        V=V_ISING
    )

    for _ in range(100):
        energy, _ = sweeps.metropolis(species=species, beta=0.5, energy=energy, rng=rng,
                                      model=mdl)

        assert species.sum() == n_up
        recomputed = hamiltonian.total_energy(
            species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
            V=V_ISING
        )
        assert np.isclose(energy, recomputed)


@pytest.mark.parametrize("move", list(SWAP_MOVES))
def test_wang_landau_conserves_composition_and_energy(move):
    """Wang-Landau swaps conserve composition, and the running energy matches a recompute."""
    shells = lattice.shell_neighbours_3d(lengths=(4, 4, 4), n_shells=1, name="cubic")
    mdl = model.Model(kind="swap", move=SWAP_MOVES[move], V=V_ISING, shell_table=shells)

    rng = np.random.default_rng(0)
    species = np.zeros(4 * 4 * 4, dtype=np.int8)
    species[: species.size // 2] = 1
    rng.shuffle(species)
    n_up = species.sum()
    energy = hamiltonian.total_energy(
        species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
        V=V_ISING
    )

    # Unit bins from -192 to 192 cover every energy of 192 bonds with |J| = 1.
    ln_g, hist = np.zeros(385), np.zeros(385, dtype=np.int64)
    counts = np.zeros((385, 385), dtype=np.int64)
    for _ in range(100):
        energy, _ = sweeps.wang_landau(
            species=species, energy=energy, rng=rng, model=mdl, ln_g=ln_g, counts=counts,
            hist=hist, log_f=1.0, e_min=-192.0, bin_width=1.0
        )

        assert species.sum() == n_up
        recomputed = hamiltonian.total_energy(
            species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
            V=V_ISING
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
        hamiltonian.total_energy(species=state, neighbours=shells.table,
                                 shell_of_column=shells.shell_of_column, V=V_ISING)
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


def kaufman_ln_z(beta, lengths):
    """Return the exact ln Z of the periodic Lx x Ly Ising model at beta.

    Kaufman, Phys. Rev. 76, 1232 (1949), as in Ferdinand and Fisher, Phys. Rev. 185, 832
    (1969).
    """
    Lx, Ly = lengths
    K = beta * J
    index = np.arange(2 * Ly)
    gamma = np.arccosh(np.cosh(2 * K) / np.tanh(2 * K) - np.cos(np.pi * index / Ly))
    gamma[0] = 2 * K + np.log(np.tanh(K))
    log_terms, signs = [], []
    for g in (gamma[1::2], gamma[0::2]):
        x = Lx * g / 2
        log_cosh = np.abs(x) + np.log1p(np.exp(-2 * np.abs(x)))   # ln 2 cosh x
        log_sinh = np.abs(x) + np.log1p(-np.exp(-2 * np.abs(x)))  # ln 2 |sinh x|
        log_terms += [log_cosh.sum(), log_sinh.sum()]
        signs += [1.0, np.prod(np.sign(x))]
    log_terms, signs = np.array(log_terms), np.array(signs)
    top = log_terms.max()
    return (np.log(0.5) + Lx * Ly / 2 * np.log(2 * np.sinh(2 * K))
            + top + np.log((signs * np.exp(log_terms - top)).sum()))


def kaufman_thermo(beta, lengths, h=1e-4):
    """Return the exact <E> / N and C / N at beta, by finite differences of ln Z."""
    n_sites = lengths[0] * lengths[1]
    ln_z = [kaufman_ln_z(beta=b, lengths=lengths) for b in (beta - h, beta, beta + h)]
    mean = -(ln_z[2] - ln_z[0]) / (2 * h)
    variance = (ln_z[2] - 2 * ln_z[1] + ln_z[0]) / h**2
    return mean / n_sites, beta**2 * variance / n_sites


def exact_thermo(energies, beta, n_sites):
    """Return <E> / N and C / N at beta, summed over every state's energy."""
    weights = np.exp(-beta * (energies - energies.min()))
    weights /= weights.sum()
    mean = (weights * energies).sum()
    variance = (weights * (energies - mean) ** 2).sum()
    return mean / n_sites, beta**2 * variance / n_sites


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
    shells = lattice.shell_neighbours_2d(lengths=LENGTHS_2D)
    mdl = model.Model(kind="flip", move=model.flip, V=V_ISING, shell_table=shells)
    rng = np.random.default_rng(0)
    species = rng.integers(0, 2, size=mdl.n_sites)
    energy = hamiltonian.total_energy(
        species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
        V=V_ISING
    )
    return shells, mdl, rng, species, energy


@pytest.mark.parametrize("lengths", [(3, 3), (4, 4)])
def test_kaufman_matches_enumeration(lengths):
    """Kaufman's ln Z, <E> and C match the sum over every state."""
    shells = lattice.shell_neighbours_2d(lengths=lengths)
    energies = all_energies(shells=shells)
    n_sites = shells.table.shape[0]
    for beta in (0.1, 0.3, 0.4407, 0.6, 1.0):
        assert np.isclose(kaufman_ln_z(beta=beta, lengths=lengths),
                          log_partition_function(energies=energies, beta=beta),
                          rtol=0, atol=1e-12)
        assert np.allclose(kaufman_thermo(beta=beta, lengths=lengths),
                           exact_thermo(energies=energies, beta=beta, n_sites=n_sites),
                           rtol=0, atol=1e-6)


def test_metropolis_mean_energy_matches_enumeration():
    """Metropolis <E> matches the exact sum within 4 blocking standard errors."""
    beta = 0.4
    shells, mdl, rng, species, energy = ising_flip_model()
    exact = exact_mean_energy(energies=all_energies(shells=shells), beta=beta)

    samples = np.empty(N_BURN + N_BLOCKS * BLOCK_LENGTH)
    for t in range(samples.size):
        energy, _ = sweeps.metropolis(species=species, beta=beta, energy=energy, rng=rng,
                                      model=mdl)
        samples[t] = energy

    mc_mean, std_error = blocked_mean(values=samples[N_BURN:])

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
    energies = all_energies(shells=shells)

    run = callers.annealing(species=species, energy=energy, rng=rng, model=mdl, beta_r=BETA_R,
                            n_burn=N_BURN, n_samples=N_BLOCKS * BLOCK_LENGTH, progress=False)

    for r, beta in enumerate(BETA_R):
        on_rung = run.loc[run["rung"] == r, "energy"].to_numpy()
        mc_mean, std_error = blocked_mean(values=on_rung)
        exact = exact_mean_energy(energies=energies, beta=beta)
        assert abs(mc_mean - exact) < 4 * std_error, (
            f"rung {r}: exact {exact:.4f}, annealing {mc_mean:.4f} +- {std_error:.4f}"
        )


# Density of states


# Inverse temperatures around T_c (beta_c = 0.4407) at which the <E> and C implied by a
# Wang-Landau ln g are checked against Kaufman's. The Wang-Landau tolerances below are about
# twice the worst error over 20 seeds.
WL_BETAS = (0.2, 0.3, 0.4, 0.4407, 0.5, 0.6)


def thermo_from_ln_g(ln_g, bin_energy, beta, n_sites):
    """Return <E> / N and C / N at beta from ln g, ignoring unvisited bins."""
    visited = np.isfinite(ln_g)
    log_w = ln_g[visited] - beta * bin_energy[visited]
    weights = np.exp(log_w - log_w.max())
    weights /= weights.sum()
    energies = bin_energy[visited]
    mean = (weights * energies).sum()
    variance = (weights * (energies - mean) ** 2).sum()
    return mean / n_sites, beta**2 * variance / n_sites


def check_thermo_against_kaufman(ln_g, bin_energy, lengths, mean_tol, c_rel_tol):
    """Assert that <E> / N and C / N from ln g match Kaufman's at every beta in WL_BETAS."""
    n_sites = lengths[0] * lengths[1]
    for beta in WL_BETAS:
        mean, c = thermo_from_ln_g(ln_g=ln_g, bin_energy=bin_energy, beta=beta,
                                   n_sites=n_sites)
        exact_mean, exact_c = kaufman_thermo(beta=beta, lengths=lengths)
        assert abs(mean - exact_mean) < mean_tol, (
            f"beta {beta}: <E> / N {mean:.4f}, exact {exact_mean:.4f}"
        )
        assert abs(c / exact_c - 1) < c_rel_tol, (
            f"beta {beta}: C / N {c:.4f}, exact {exact_c:.4f}"
        )


@pytest.mark.parametrize("n_walkers", [1, 4])
def test_wang_landau_matches_enumeration(n_walkers):
    """Wang-Landau finds exactly the occupied levels, ln g matches the exact counts, and
    <E> and C match Kaufman's."""
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells=shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    ln_g, _, _, _ = callers.wang_landau(
        starts=[(species, energy)] * n_walkers, rng=rng, model=mdl, e_min=e_min,
        bin_width=bin_width, n_bins=n_bins, progress=False
    )

    exact = np.full(n_bins, -np.inf)
    exact[np.round((levels - e_min) / bin_width).astype(int)] = np.log(counts)
    occupied = np.isfinite(exact)
    assert np.array_equal(np.isfinite(ln_g), occupied)

    # Tolerances: worst over 20 seeds ln g 0.048, <E> / N 0.014 and C 3.2% with 1 walker,
    # and 0.030, 0.008 and 1.8% with 4.
    # Both are fixed only up to a constant: compare relative to the lowest level.
    estimate, exact = ln_g[occupied] - ln_g[0], exact[occupied] - exact[0]
    assert np.allclose(estimate, exact, atol=0.1), f"estimated {estimate}, exact {exact}"

    bin_energy = e_min + bin_width * np.arange(n_bins)
    check_thermo_against_kaufman(ln_g=ln_g, bin_energy=bin_energy, lengths=LENGTHS_2D,
                                 mean_tol=0.03, c_rel_tol=0.065)


def test_wang_landau_sampler_matches_enumeration():
    """With the exact ln g, each level gets an equal share of the samples, and reweighting
    by exp(-beta E + ln g) gives the exact <E>, both within 4 blocking standard errors."""
    beta = 0.4
    shells, mdl, rng, species, energy = ising_flip_model()
    energies = all_energies(shells=shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1
    ln_g = np.full(n_bins, -np.inf)
    ln_g[np.round((levels - e_min) / bin_width).astype(int)] = np.log(counts)

    run = callers.wang_landau_sampler(
        species=species, energy=energy, rng=rng, model=mdl, e_min=e_min, bin_width=bin_width,
        n_bins=n_bins, ln_g=ln_g, n_burn=N_BURN, n_samples=N_BLOCKS * BLOCK_LENGTH,
        progress=False
    )
    samples = run["energy"].to_numpy()

    for level in levels:
        fraction, std_error = blocked_mean(values=(samples == level).astype(float))
        assert abs(fraction - 1 / len(levels)) < 4 * std_error, (
            f"E = {level}: visited {fraction:.3f} +- {std_error:.3f} of the time"
        )

    # Reweight within each block: <E> = sum(w E) / sum(w), w = exp(-beta E + ln g).
    log_w = -beta * samples + run["ln_g"].to_numpy()
    w = np.exp(log_w - log_w.max()).reshape(N_BLOCKS, BLOCK_LENGTH)
    block_means = (w * samples.reshape(N_BLOCKS, BLOCK_LENGTH)).sum(axis=1) / w.sum(axis=1)
    mc_mean, std_error = block_means.mean(), block_means.std(ddof=1) / np.sqrt(N_BLOCKS)
    exact = exact_mean_energy(energies=energies, beta=beta)
    assert abs(mc_mean - exact) < 4 * std_error, (
        f"exact {exact:.4f}, reweighted {mc_mean:.4f} +- {std_error:.4f}"
    )


def test_wang_landau_is_deterministic():
    """The same seed gives exactly the same ln g with one thread and with four."""
    shells, mdl, _, species, energy = ising_flip_model()
    levels = np.unique(all_energies(shells=shells))
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    ln_g_r = [
        callers.wang_landau(
            starts=[(species, energy)] * 4, rng=np.random.default_rng(1), model=mdl,
            e_min=e_min, bin_width=bin_width, n_bins=n_bins, max_sweeps=5_000,
            n_threads=n_threads, progress=False
        )[0]
        for n_threads in (1, 4)
    ]
    assert np.array_equal(ln_g_r[0], ln_g_r[1])


def test_wang_landau_budget():
    """With max_sweeps, every walker runs exactly max_sweeps sweeps, and each walker's
    returned energy matches a full recompute of its configuration."""
    shells, mdl, rng, species, energy = ising_flip_model()
    levels = np.unique(all_energies(shells=shells))
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1

    _, sweeps_done, _, walkers = callers.wang_landau(
        starts=[(species, energy)] * 4, rng=rng, model=mdl, e_min=e_min, bin_width=bin_width,
        n_bins=n_bins, max_sweeps=5_000, progress=False
    )

    assert sweeps_done[-1] == 5_000
    for walker_species, walker_energy in walkers:
        recomputed = hamiltonian.total_energy(
            species=walker_species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
            V=V_ISING
        )
        assert np.isclose(walker_energy, recomputed)


# Transition matrix


def test_ln_g_from_transitions_exact_counts():
    """From the counts of every possible flip of every 3 x 3 state, the transition-matrix
    ln g is the exact one, to 1e-10, and -inf on empty bins."""
    shells = lattice.shell_neighbours_2d(lengths=LENGTHS_2D)
    energies = all_energies(shells=shells)
    n_sites = shells.table.shape[0]
    levels, g = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1
    bin_of = np.round((energies - e_min) / bin_width).astype(int)

    # State k has the binary digits of k as its spins, so flipping site i gives k ^ 2^i.
    # Flips are symmetric proposals, so these are the counts of an infinite run, rescaled.
    counts = np.zeros((n_bins, n_bins), dtype=np.int64)
    for k in range(len(energies)):
        for i in range(n_sites):
            counts[bin_of[k], bin_of[k ^ (1 << i)]] += 1

    ln_g = callers.ln_g_from_transitions(counts=counts)

    exact = np.full(n_bins, -np.inf)
    exact[np.round((levels - e_min) / bin_width).astype(int)] = np.log(g)
    occupied = np.isfinite(exact)
    assert np.array_equal(np.isfinite(ln_g), occupied)
    assert np.allclose(ln_g[occupied] - ln_g[0], exact[occupied] - exact[0], rtol=0,
                       atol=1e-10)


def test_ln_g_from_transitions_hand_example():
    """Three bins with ln g = (0, ln 2, 2 ln 2), to 1e-12, and a fourth bin entered but
    never left is not linked, so -inf."""
    # Each of bins 0-2 proposes 100 moves. Bin b sends 50 up and gets 25 back down, so
    # g doubles from each bin to the next. Bin 2 also proposes 10 into bin 3, which only
    # proposes moves within itself.
    counts = np.array([
        [50, 50, 0, 0],
        [25, 25, 50, 0],
        [0, 25, 65, 10],
        [0, 0, 0, 5],
    ])

    ln_g = callers.ln_g_from_transitions(counts=counts)

    assert np.allclose(ln_g[:3], [0, np.log(2), 2 * np.log(2)], rtol=0, atol=1e-12)
    assert ln_g[3] == -np.inf


# Configurations kept by the sampler


def test_sampler_keeps_configurations():
    """Keeping configurations leaves the samples unchanged; each kept configuration's
    stored energy matches a recompute and lies in its bin; each bin keeps min(4, its
    samples), and the empty slots have NaN energy."""
    n_kept = 4
    shells, _, _, _, _ = ising_flip_model()
    energies = all_energies(shells=shells)
    levels, counts = np.unique(energies, return_counts=True)
    e_min, bin_width = levels[0], np.diff(levels).min()
    n_bins = int(np.rint((levels[-1] - e_min) / bin_width)) + 1
    ln_g = np.full(n_bins, -np.inf)
    ln_g[np.round((levels - e_min) / bin_width).astype(int)] = np.log(counts)

    runs = []
    for configs_per_bin in (0, n_kept):
        # A fresh start and seed for each run: the sampler changes `species` in place.
        _, mdl, rng, species, energy = ising_flip_model()
        runs.append(callers.wang_landau_sampler(
            species=species, energy=energy, rng=rng, model=mdl, e_min=e_min,
            bin_width=bin_width, n_bins=n_bins, ln_g=ln_g, n_burn=N_BURN, n_samples=20_000,
            configs_per_bin=configs_per_bin, progress=False
        ))
    samples, (samples_kept, configs, config_energy) = runs

    assert samples.equals(samples_kept)

    in_bin = np.bincount(
        np.round((samples["energy"].to_numpy() - e_min) / bin_width).astype(int),
        minlength=n_bins
    )
    for b in range(n_bins):
        stored = config_energy[b]
        kept = ~np.isnan(stored)
        assert kept.sum() == min(n_kept, in_bin[b])
        assert np.isnan(stored[kept.sum():]).all()   # slots fill in order
        for config, e in zip(configs[b][kept], stored[kept]):
            recomputed = hamiltonian.total_energy(
                species=config, neighbours=shells.table,
                shell_of_column=shells.shell_of_column, V=V_ISING
            )
            assert recomputed == e
            assert round((e - e_min) / bin_width) == b


# The lattice for the check against Kaufman beyond enumeration: 2^64 states.
LENGTHS_KAUFMAN = (8, 8)


@pytest.mark.slow
@pytest.mark.parametrize("n_walkers", [1, 4])
def test_wang_landau_matches_kaufman(n_walkers):
    """On 8 x 8, too large to enumerate, Wang-Landau finds exactly the possible levels,
    and <E> and C match Kaufman's."""
    shells = lattice.shell_neighbours_2d(lengths=LENGTHS_KAUFMAN)
    mdl = model.Model(kind="flip", move=model.flip, V=V_ISING, shell_table=shells)
    rng = np.random.default_rng(0)
    species = rng.integers(0, 2, size=mdl.n_sites)
    energy = hamiltonian.total_energy(
        species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
        V=V_ISING
    )
    # 2N bonds, so E runs from -2N to 2N in steps of 4: one bin per level.
    e_min, bin_width, n_bins = -2.0 * mdl.n_sites, 4.0, mdl.n_sites + 1

    ln_g, _, _, _ = callers.wang_landau(
        starts=[(species, energy)] * n_walkers, rng=rng, model=mdl, e_min=e_min,
        bin_width=bin_width, n_bins=n_bins, log_f_fin=0, max_sweeps=600_000, progress=False
    )

    # Every level is possible except -2N + 4 and 2N - 4: one flip from a ground state
    # breaks 4 bonds, not 2.
    possible = np.ones(n_bins, dtype=bool)
    possible[[1, -2]] = False
    assert np.array_equal(np.isfinite(ln_g), possible)

    # Tolerances: worst over 20 seeds <E> / N 0.0058 and C 1.1% with 1 walker, and 0.0025
    # and 0.7% with 4.
    bin_energy = e_min + bin_width * np.arange(n_bins)
    check_thermo_against_kaufman(ln_g=ln_g, bin_energy=bin_energy, lengths=LENGTHS_KAUFMAN,
                                 mean_tol=0.01, c_rel_tol=0.02)
