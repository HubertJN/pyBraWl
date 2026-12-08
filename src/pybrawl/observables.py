"""Observables measured during a run: per-site energy, magnetisation and Warren-Cowley
short-range order."""

import numpy as np
from numba import njit


def energy_per_site(energy, n_sites):
    """Return the energy per site."""
    return energy / n_sites


def magnetisation(species, n_species):
    """Return the Potts magnetisation m = (n f_max - 1) / (n - 1), with f_max the largest
    species fraction and n = n_species >= 2. 0 for an even mix, 1 for a single species."""
    if n_species < 2:
        raise ValueError(f"n_species must be at least 2, got {n_species}")

    f_max = np.bincount(species, minlength=n_species).max() / species.shape[0]

    return (n_species * f_max - 1) / (n_species - 1)


@njit(cache=True)
def _pair_counts(species, neighbours, shell_of_column, n_shells, n_species):
    """Return counts[n, p, q]: the number of (site of species p, shell-n neighbour of
    species q) pairs, each bond counted from both ends."""
    counts = np.zeros((n_shells, n_species, n_species), dtype=np.int64)
    for i in range(neighbours.shape[0]):
        p = species[i]
        for k in range(neighbours.shape[1]):
            counts[shell_of_column[k], p, species[neighbours[i, k]]] += 1
    return counts


def warren_cowley(species, neighbours, shell_of_column, n_species):
    """Return the Warren-Cowley short-range order parameters, shape (n_shells, n_species,
    n_species): alpha[n, p, q] = 1 - P_n(q | p) / c_q, with P_n(q | p) the fraction of the
    shell-n neighbours of p atoms that are q, and c_q the concentration of q.

    alpha is 0 for a random alloy, negative for pairs found more often than at random and
    positive for pairs found less often (1 for a pair never found). It is symmetric in p
    and q. `neighbours` and `shell_of_column` are those of the ShellTable (or Model). In a
    box too small for its shells, a site's own periodic images are counted as neighbours,
    as the Hamiltonian counts them.

    Cowley, Phys. Rev. 77, 669 (1950).
    """
    n_of = np.bincount(species, minlength=n_species)
    if (n_of == 0).any():
        raise ValueError(f"every species must be present, got counts {n_of}")
    shell_sizes = np.bincount(shell_of_column)
    counts = _pair_counts(species, neighbours, shell_of_column, len(shell_sizes), n_species)
    conditional = counts / (n_of[None, :, None] * shell_sizes[:, None, None])
    concentration = n_of / species.shape[0]
    return 1.0 - conditional / concentration[None, None, :]
