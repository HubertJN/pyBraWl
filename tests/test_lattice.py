"""Physics checks on lattice construction and the Ising energy."""

import numpy as np
import pytest

from pybrawl import hamiltonian, lattice

# Textbook coordination numbers of the first three shells.
COORDINATION_3D = {
    "cubic": [6, 12, 8],
    "bcc": [8, 6, 12],
    "fcc": [12, 6, 24],
}

# Cells per axis. Large enough that no site sees a periodic image of itself.
L = 4

# Ising model: species 0 is spin -1 and species 1 is spin +1. The energy
# E = -J sum_<ij> s_i s_j becomes a single-shell pair-energy matrix V[0, a, b] = -J s_a s_b.
J = 1.0
SPIN = np.array([-1, 1])
V_ISING = (-J * np.outer(SPIN, SPIN))[None, :, :]


# Coordination numbers


def check_rows(table, z):
    """Every row lists z distinct sites, none of them the site itself."""
    for i, row in enumerate(table):
        assert len(row) == z
        assert len(set(row)) == z
        assert i not in row


@pytest.mark.parametrize("name", list(COORDINATION_3D))
def test_coordination_numbers_3d(name):
    sizes = COORDINATION_3D[name]
    shells = lattice.shell_neighbours_3d((L, L, L), len(sizes), name)

    assert shells.shell_sizes.tolist() == sizes
    check_rows(shells.table, sum(sizes))


def test_coordination_number_square():
    shells = lattice.shell_neighbours_2d((L, L))

    assert shells.shell_sizes.tolist() == [4]
    check_rows(shells.table, 4)


# Symmetry: bonds are mutual


def check_symmetric(shells):
    """If j is a shell-s neighbour of i, then i is a shell-s neighbour of j."""
    table, shell_of_column = shells.table, shells.shell_of_column
    for i, row in enumerate(table):
        for j, s in zip(row, shell_of_column):
            assert i in table[j, shell_of_column == s]


@pytest.mark.parametrize("name", list(COORDINATION_3D))
def test_neighbours_symmetric_3d(name):
    shells = lattice.shell_neighbours_3d((L, L, L), 3, name)
    check_symmetric(shells)


def test_neighbours_symmetric_square():
    shells = lattice.shell_neighbours_2d((L, L))
    check_symmetric(shells)


# Ising energy against a direct sum over bonds


def manual_energy_2d(spins):
    """Sum -J s s over each bond once: right and up neighbours, wrapped periodically."""
    Lx, Ly = spins.shape
    energy = 0.0
    for x in range(Lx):
        for y in range(Ly):
            s = spins[x, y]
            energy += -J * s * spins[(x + 1) % Lx, y]
            energy += -J * s * spins[x, (y + 1) % Ly]
    return energy


def manual_energy_3d(spins):
    """Sum -J s s over each bond once: the +x, +y and +z neighbours, wrapped periodically."""
    Lx, Ly, Lz = spins.shape
    energy = 0.0
    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                s = spins[x, y, z]
                energy += -J * s * spins[(x + 1) % Lx, y, z]
                energy += -J * s * spins[x, (y + 1) % Ly, z]
                energy += -J * s * spins[x, y, (z + 1) % Lz]
    return energy


def builtin_energy(shells, species):
    return hamiltonian.total_energy(species, shells.table, shells.shell_of_column, V_ISING)


def test_ising_energy_2d():
    lengths = (4, 5)
    shells = lattice.shell_neighbours_2d(lengths)
    species = np.random.default_rng(0).integers(0, 2, size=4 * 5)

    expected = manual_energy_2d(SPIN[species].reshape(lengths))
    assert np.isclose(builtin_energy(shells, species), expected)


def test_ising_energy_3d():
    lengths = (4, 5, 6)
    shells = lattice.shell_neighbours_3d(lengths, 1, "cubic")
    species = np.random.default_rng(0).integers(0, 2, size=4 * 5 * 6)

    expected = manual_energy_3d(SPIN[species].reshape(lengths))
    assert np.isclose(builtin_energy(shells, species), expected)


def test_ising_ground_2d():
    lengths = (4, 5)
    shells = lattice.shell_neighbours_2d(lengths)
    species = np.full(4 * 5, 1)

    expected = -J * species.shape[0] * 4 / 2
    assert np.isclose(builtin_energy(shells, species), expected)


def test_ising_ground_3d():
    lengths = (4, 5, 6)
    shells = lattice.shell_neighbours_3d(lengths, 1, "cubic")
    species = np.full(4 * 5 * 6, 1)

    expected = -J * species.shape[0] * 6 / 2
    assert np.isclose(builtin_energy(shells, species), expected)
