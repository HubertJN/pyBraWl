"""Pair-interaction Hamiltonian E = sum over bonds of V[shell, s_i, s_j], jitted.

V is an (n_shells, n, n) stack of symmetric pair-energy matrices.
"""

from numba import njit


@njit(cache=True)
def total_energy(species, neighbours, shell_of_column, V):
    """Return the total energy; each bond is visited from both ends, so the sum is halved."""
    bond_sum = 0.0
    for i in range(neighbours.shape[0]):
        a = species[i]
        for k in range(neighbours.shape[1]):
            bond_sum += V[shell_of_column[k], a, species[neighbours[i, k]]]
    return 0.5 * bond_sum


@njit(cache=True)
def delta_energy_swap(species, neighbours, shell_of_column, V, i, j):
    """Return the energy change from swapping the species on any two sites i and j.

    The i-j bond and the self-bonds of an undersized box are unchanged by a swap, so
    they are skipped.
    """
    a = species[i]
    b = species[j]
    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        s = shell_of_column[k]
        n = neighbours[i, k]
        if n != j and n != i:
            delta += V[s, b, species[n]] - V[s, a, species[n]]
        n = neighbours[j, k]
        if n != i and n != j:
            delta += V[s, a, species[n]] - V[s, b, species[n]]
    return delta


@njit(cache=True)
def delta_energy_flip(species, neighbours, shell_of_column, V, i, new_species):
    """Return the energy change from changing the species on site i to `new_species`."""
    a = species[i]
    b = new_species

    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        s = shell_of_column[k]
        n = neighbours[i, k]
        if n != i:
            delta += V[s, b, species[n]] - V[s, a, species[n]]

    return delta


@njit(cache=True)
def delta_energy_flip_no_self(species, neighbours, shell_of_column, V, i, new_species):
    """As `delta_energy_flip`, for tables where no site is its own neighbour. Skipping that
    check makes a flip move about 25% faster; `Model` picks this version when it applies."""
    a = species[i]
    b = new_species

    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        c = species[neighbours[i, k]]
        delta += V[shell_of_column[k], b, c] - V[shell_of_column[k], a, c]

    return delta