"""Checks on picking configurations over energy and on Boltzmann reweighting."""

import numpy as np
from test_sweeps import LENGTHS_2D, all_energies, kaufman_thermo

from pybrawl import analysis, lattice, units

# Energies out of order, with NaN for empty slots.
ENERGY = np.array([5, np.nan, 0, 10, 2.1, 1, np.nan, 9, 2])


def test_spread_over_energy_picks():
    """Three picks are the entries nearest 0, 5 and 10, sorted by energy."""
    idx = analysis.spread_over_energy(energy=ENERGY, n=3)
    assert idx.tolist() == [2, 0, 3]


def test_spread_over_energy_all():
    """Asking for more than there are returns every non-NaN entry, sorted by energy."""
    idx = analysis.spread_over_energy(energy=ENERGY, n=20)
    assert idx.tolist() == [2, 5, 8, 4, 0, 7, 3]


def test_reweighting_matches_kaufman():
    """With every 3 x 3 Ising state once and ln g = 0, the reweighted <E> / N and C / N
    match Kaufman's to 1e-6, and averages keep the shape of each sample's values."""
    shells = lattice.shell_neighbours_2d(lengths=LENGTHS_2D)
    energies = all_energies(shells=shells)
    n_sites = shells.table.shape[0]
    ln_g = np.zeros_like(energies)
    betas = np.array([0.2, 0.4407, 0.6])
    T = 1 / (units.K_B * betas)

    mean = analysis.reweighted_mean(energy=energies, ln_g=ln_g, T=T, values=energies)
    c = analysis.reweighted_specific_heat(energy=energies, ln_g=ln_g, T=T, n_sites=n_sites)

    # 1e-6 is the accuracy of Kaufman's finite differences; the agreement is about 1e-8.
    for k, beta in enumerate(betas):
        exact_mean, exact_c = kaufman_thermo(beta=beta, lengths=LENGTHS_2D)
        assert abs(mean[k] / n_sites - exact_mean) < 1e-6
        assert abs(c[k] - exact_c) < 1e-6

    values = np.broadcast_to(energies[:, None, None], (len(energies), 2, 2))
    mean_2x2 = analysis.reweighted_mean(energy=energies, ln_g=ln_g, T=T, values=values)
    assert mean_2x2.shape == (len(T), 2, 2)
    assert np.allclose(mean_2x2, mean[:, None, None], rtol=1e-12, atol=0)
