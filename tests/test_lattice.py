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


@pytest.mark.parametrize(("name", "lengths", "n_shells"),
                         [("cubic", (3, 3, 1), 1), ("fcc", (1, 1, 1), 2)])
def test_flip_delta_with_self_neighbours(name, lengths, n_shells):
    """delta_energy_flip matches the total-energy difference in a box where sites are their
    own neighbours."""
    shells = lattice.shell_neighbours_3d(lengths=lengths, n_shells=n_shells, name=name)
    sites = np.arange(shells.table.shape[0])[:, None]
    assert np.any(shells.table == sites)   # the case under test
    rng = np.random.default_rng(0)
    V = rng.normal(size=(n_shells, 3, 3))
    V = (V + V.transpose(0, 2, 1)) / 2
    species = rng.integers(0, 3, size=shells.table.shape[0]).astype(np.int8)

    def total(s):
        return hamiltonian.total_energy(species=s, neighbours=shells.table,
                                        shell_of_column=shells.shell_of_column, V=V)

    for _ in range(100):
        i = int(rng.integers(len(species)))
        new = int((species[i] + rng.integers(1, 3)) % 3)
        flipped = species.copy()
        flipped[i] = new
        delta = hamiltonian.delta_energy_flip(
            species=species, neighbours=shells.table, shell_of_column=shells.shell_of_column,
            V=V, i=i, new_species=new)
        # Sums of O(1) pair energies: agreement to 1e-9 meV is rounding only.
        assert abs(delta - (total(flipped) - total(species))) < 1e-9
        species = flipped


# Site positions


def check_positions(positions, supercell, shells):
    """Every shell-k neighbour of every site lies at the shell-k distance, to the nearest
    periodic image, to 1e-12."""
    assert len(positions) == shells.table.shape[0]
    separation = positions[shells.table] - positions[:, None, :]
    # Minimum image: subtract whole box vectors, found in box coordinates.
    separation -= np.round(separation @ np.linalg.inv(supercell)) @ supercell
    distance = np.linalg.norm(separation, axis=-1)
    for k, shell_distance in enumerate(shells.shell_distances):
        assert np.allclose(distance[:, shells.shell_of_column == k], shell_distance,
                           rtol=0, atol=1e-12), f"shell {k + 1}"


@pytest.mark.parametrize("name", ["cubic", "bcc", "fcc"])
def test_site_positions_3d(name):
    """Site positions fit the neighbour tables on a 4 x 3 x 5 box, whose unequal sides
    catch a wrong axis order."""
    lengths = (4, 3, 5)
    positions, supercell = lattice.site_positions_3d(lengths=lengths, name=name)
    shells = lattice.shell_neighbours_3d(lengths=lengths, n_shells=2, name=name)

    assert np.array_equal(supercell, np.diag(lengths))
    check_positions(positions=positions, supercell=supercell, shells=shells)


def test_site_positions_square():
    """Site positions fit the neighbour table on a 3 x 4 square lattice."""
    lengths = (3, 4)
    positions, supercell = lattice.site_positions_2d(lengths=lengths, name="square")
    shells = lattice.shell_neighbours_2d(lengths=lengths)

    assert np.array_equal(supercell, np.diag(lengths))
    check_positions(positions=positions, supercell=supercell, shells=shells)


# Shell search on a non-orthogonal cell


def brute_force_shells(cell, basis, n_shells, reach):
    """Shell sizes and radii seen by basis atom 0, counted over all cells within `reach`."""
    grid = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"),
                    axis=-1).reshape(-1, 3)
    squared = np.concatenate(
        [np.sum(((grid + basis[b] - basis[0]) @ cell) ** 2, axis=1) for b in range(len(basis))]
    )
    squared = np.sort(squared[squared > 1e-9])
    # Shells of the cells tested here are at least 1e-3 apart in squared distance, so 1e-9
    # separates them cleanly from rounding.
    distinct = squared[np.concatenate([[True], np.diff(squared) > 1e-9])][:n_shells]
    sizes = [int(np.sum(np.abs(squared - d2) <= 1e-9)) for d2 in distinct]

    return sizes, np.sqrt(distinct)


@pytest.mark.parametrize("c_over_a", [1.5, 1.58, np.sqrt(8 / 3)])
def test_shell_offsets_hexagonal_cell(c_over_a):
    """The first 18 shells of a two-site hexagonal cell match a brute-force count, which
    needs the search to look beyond the shortest cell vector."""
    cell = np.array([[1.0, 0.0, 0.0],
                     [-0.5, np.sqrt(3) / 2, 0.0],
                     [0.0, 0.0, c_over_a]])
    basis = np.array([[0.0, 0.0, 0.0],
                      [1 / 3, 2 / 3, 0.5]])
    n_shells = 18

    # Shell 18 lies within 3.3 lattice constants and 8 cells reach 6.9, so the brute-force
    # count is complete.
    sizes, distances = brute_force_shells(cell=cell, basis=basis, n_shells=n_shells, reach=8)
    _, shell_sizes, shell_distances = lattice.shell_offsets_3d(cell=cell, basis=basis,
                                                               n_shells=n_shells)

    assert shell_sizes.tolist() == sizes
    # Both radii are square roots of sums of a few O(1) products: 1e-12 is rounding only.
    assert np.allclose(shell_distances, distances, rtol=0, atol=1e-12)
