"""Checks on the Warren-Cowley short-range order parameters."""

import numpy as np

from pybrawl import lattice, observables


def test_warren_cowley_b2_order():
    """Perfect B2 order on bcc (4 x 4 x 4 cells, 2 shells): every first-shell neighbour is
    on the other sublattice and every second-shell neighbour on the same one, so
    alpha_1 = +1 for like and -1 for unlike pairs, and alpha_2 the reverse, to 1e-12."""
    shells = lattice.shell_neighbours_3d((4, 4, 4), n_shells=2, name="bcc")
    # Site i is basis atom i % 2: the corner or the body centre of its cell.
    species = np.arange(shells.table.shape[0]) % 2

    alpha = observables.warren_cowley(species, shells.table, shells.shell_of_column, 2)

    like, unlike = np.eye(2, dtype=bool), ~np.eye(2, dtype=bool)
    assert np.allclose(alpha[0][like], 1.0, atol=1e-12)
    assert np.allclose(alpha[0][unlike], -1.0, atol=1e-12)
    assert np.allclose(alpha[1][like], -1.0, atol=1e-12)
    assert np.allclose(alpha[1][unlike], 1.0, atol=1e-12)


def test_warren_cowley_random_mean_is_zero():
    """Random configurations of a 40/30/20/10% quaternary on bcc (16 x 16 x 16 cells, 8192
    atoms, 2 shells): the mean of alpha over 20 of them is within 0.06 of 0 for every
    entry. One configuration spreads by at most 0.060 per entry (the 10% species), so the
    mean of 20 by about 0.013, and 0.06 is about 4.5 standard deviations; the finite-size
    bias is at most 0.004. The uneven composition catches dividing by c_p in place of c_q,
    which would shift entries by up to 3."""
    shells = lattice.shell_neighbours_3d((16, 16, 16), n_shells=2, name="bcc")
    n_sites = shells.table.shape[0]
    counts = np.round(np.array([0.4, 0.3, 0.2, 0.1]) * n_sites).astype(int)
    base = np.repeat(np.arange(4), counts)
    rng = np.random.default_rng(0)

    mean = np.mean([
        observables.warren_cowley(rng.permutation(base), shells.table, shells.shell_of_column, 4)
        for _ in range(20)
    ], axis=0)

    assert np.abs(mean).max() < 0.06, f"largest |mean alpha| {np.abs(mean).max():.4f}"


def test_warren_cowley_symmetric():
    """For a random 40/30/20/10% quaternary on bcc (6 x 6 x 6 cells, 2 shells), alpha is
    symmetric in p and q to 1e-12: every bond is counted from both ends, so the p-q and q-p
    pair counts are equal, and the normalisation N / (z_n N_p N_q) is symmetric. The uneven
    composition makes this non-trivial, since P_n(q | p) itself is not symmetric."""
    shells = lattice.shell_neighbours_3d((6, 6, 6), n_shells=2, name="bcc")
    n_sites = shells.table.shape[0]
    counts = np.round(np.array([0.4, 0.3, 0.2, 0.1]) * n_sites).astype(int)
    species = np.random.default_rng(0).permutation(np.repeat(np.arange(4), counts))

    alpha = observables.warren_cowley(species, shells.table, shells.shell_of_column, 4)

    assert np.allclose(alpha, alpha.transpose(0, 2, 1), rtol=0, atol=1e-12)
