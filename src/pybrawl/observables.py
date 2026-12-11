"""Observables measured during a run: per-site energy, magnetisation and Warren-Cowley
short-range order."""

import numpy as np
from numba import njit


def energy_per_site(energy, n_sites):
    """Return the energy per site.

    Parameters
    ----------
    energy : float or ndarray
        Total energy, meV.
    n_sites : int
        Number of lattice sites.

    Returns
    -------
    float or ndarray
        Energy per site, meV, with the shape of `energy`.
    """
    return energy / n_sites


def magnetisation(species, n_species):
    """Return the Potts magnetisation of a configuration.

    m = (n f_max - 1) / (n - 1), with f_max the largest species fraction and
    n = n_species >= 2: 0 for an even mix, 1 for a single species.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    n_species : int
        Number of species, at least 2.

    Returns
    -------
    float
        The magnetisation m, in [0, 1].

    Raises
    ------
    ValueError
        If `n_species` < 2.
    """
    if n_species < 2:
        raise ValueError(f"n_species must be at least 2, got {n_species}")

    f_max = np.bincount(species, minlength=n_species).max() / species.shape[0]

    return (n_species * f_max - 1) / (n_species - 1)


@njit(cache=True)
def _pair_counts(species, neighbours, shell_of_column, n_shells, n_species):
    """Return counts[n, p, q] of (species-p site, shell-n species-q neighbour) pairs.

    Each bond is counted from both ends.
    """
    counts = np.zeros((n_shells, n_species, n_species), dtype=np.int64)
    for i in range(neighbours.shape[0]):
        p = species[i]
        for k in range(neighbours.shape[1]):
            counts[shell_of_column[k], p, species[neighbours[i, k]]] += 1
    return counts


def warren_cowley(species, neighbours, shell_of_column, n_species):
    """Return the Warren-Cowley short-range order parameters of each shell.

    alpha is 0 for a random alloy, negative for pairs found more often than at random and
    positive for pairs found less often (1 for a pair never found). It is symmetric in p
    and q. In a box too small for its shells, a site's own periodic images are counted as
    neighbours, as the Hamiltonian counts them.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z_total) ndarray of int64
        Neighbour table of the ShellTable (or `Model.neighbours`).
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `neighbours`.
    n_species : int
        Number of species.

    Returns
    -------
    (n_shells, n_species, n_species) ndarray
        alpha[n, p, q] = 1 - P_n(q | p) / c_q, with P_n(q | p) the fraction of the
        shell-n neighbours of p atoms that are q, and c_q the concentration of q.

    Raises
    ------
    ValueError
        If some species is absent from `species`.

    References
    ----------
    .. [1] J. M. Cowley, Phys. Rev. 77, 669 (1950).
    """
    n_of = np.bincount(species, minlength=n_species)
    if (n_of == 0).any():
        raise ValueError(f"every species must be present, got counts {n_of}")
    shell_sizes = np.bincount(shell_of_column)
    counts = _pair_counts(species, neighbours, shell_of_column, len(shell_sizes), n_species)
    conditional = counts / (n_of[None, :, None] * shell_sizes[:, None, None])
    concentration = n_of / species.shape[0]
    return 1.0 - conditional / concentration[None, None, :]
