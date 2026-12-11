"""Pair-interaction Hamiltonian E = sum over bonds of V[shell, s_i, s_j], jitted.

V is an (n_shells, n, n) stack of symmetric pair-energy matrices.
"""

from numba import njit


@njit(cache=True)
def total_energy(species, neighbours, shell_of_column, V):
    """Return the total energy of a configuration.

    Each bond is visited from both ends, so the sum is halved.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z_total) ndarray of int64
        Neighbour table, `ShellTable.table`.
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `neighbours`.
    V : (n_shells, n_species, n_species) ndarray
        Pair energies, meV per bond, symmetric in the last two axes.

    Returns
    -------
    float
        Total energy over all sites, meV.
    """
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
    they are skipped. `species` is not changed.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z_total) ndarray of int64
        Neighbour table, `ShellTable.table`.
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `neighbours`.
    V : (n_shells, n_species, n_species) ndarray
        Pair energies, meV per bond, symmetric in the last two axes.
    i, j : int
        The two sites; they need not be neighbours.

    Returns
    -------
    float
        Change in total energy, meV.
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
    """Return the energy change from changing the species on site i to `new_species`.

    In a box too small for its shells, site i is its own neighbour; each such column
    counts half a bond, as in `total_energy`. `species` is not changed.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z_total) ndarray of int64
        Neighbour table, `ShellTable.table`.
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `neighbours`.
    V : (n_shells, n_species, n_species) ndarray
        Pair energies, meV per bond, symmetric in the last two axes.
    i : int
        The site.
    new_species : int
        Species index to put on site i.

    Returns
    -------
    float
        Change in total energy, meV.
    """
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
        else:
            # A self-column is a bond of i with itself, half counted in total_energy.
            delta += 0.5 * (V[s, b, b] - V[s, a, a])

    return delta


@njit(cache=True)
def delta_energy_flip_no_self(species, neighbours, shell_of_column, V, i, new_species):
    """Return the energy change of a flip, as `delta_energy_flip`, when no site is its own neighbour.

    Skipping that check makes a flip move about 25% faster; `Model` picks this version
    when it applies.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z_total) ndarray of int64
        Neighbour table, `ShellTable.table`.
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `neighbours`.
    V : (n_shells, n_species, n_species) ndarray
        Pair energies, meV per bond, symmetric in the last two axes.
    i : int
        The site.
    new_species : int
        Species index to put on site i.

    Returns
    -------
    float
        Change in total energy, meV.
    """
    a = species[i]
    b = new_species

    if a == b:
        return 0.0

    delta = 0.0
    for k in range(neighbours.shape[1]):
        c = species[neighbours[i, k]]
        delta += V[shell_of_column[k], b, c] - V[shell_of_column[k], a, c]

    return delta