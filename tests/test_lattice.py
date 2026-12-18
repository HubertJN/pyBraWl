"""Physics checks on lattice construction and the Ising energy."""

import itertools
from pathlib import Path

import numpy as np
import pytest

from pybrawl import alloy, hamiltonian, lattice

# Textbook coordination numbers of the first three shells; hcp at the ideal axial ratio.
COORDINATION_3D = {
    "cubic": [6, 12, 8],
    "bcc": [8, 6, 12],
    "fcc": [12, 6, 24],
    "hcp": [12, 6, 2],
}

B19_FILE = Path(__file__).parent.parent / "tutorial" / "alloys" / "example_hcp_b19.toml"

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


# hcp


@pytest.mark.parametrize(("c_over_a", "nearest"),
                         [(1.58, np.sqrt(1 / 3 + 1.58**2 / 4)), (1.70, 1.0)])
def test_hcp_shells_off_ideal(c_over_a, nearest):
    """Away from the ideal axial ratio the 12 nearest neighbours of hcp are two shells of 6,
    the closer first: the adjacent planes below ideal, the basal plane above it."""
    shells = lattice.shell_neighbours_3d(lengths=(L, L, L), n_shells=3, name="hcp",
                                         c_over_a=c_over_a)

    assert shells.shell_sizes.tolist() == [6, 6, 6]
    # A square root of a sum of two O(1) terms: 1e-12 is rounding only.
    assert abs(shells.shell_distances[0] - nearest) < 1e-12


@pytest.mark.parametrize("c_over_a", [None, 1.58])
def test_site_positions_hcp(c_over_a):
    """hcp site positions fit the neighbour tables on a 5 x 6 x 4 box, at the ideal axial
    ratio and away from it."""
    lengths = (5, 6, 4)
    positions, supercell = lattice.site_positions_3d(lengths=lengths, name="hcp",
                                                     c_over_a=c_over_a)
    shells = lattice.shell_neighbours_3d(lengths=lengths, n_shells=3, name="hcp",
                                         c_over_a=c_over_a)
    cell, _ = lattice.structure_3d(name="hcp", c_over_a=c_over_a)

    assert np.array_equal(supercell, np.array(lengths)[:, None] * cell)
    # check_positions rounds in box coordinates, which finds the nearest image on this
    # skewed box only because it is wide enough: 4.3 lattice constants between its closest
    # faces against a third-shell radius of at most 1.64.
    check_positions(positions=positions, supercell=supercell, shells=shells)


def pair_sum_energy(species, positions, supercell, V, shell_distances):
    """Energy from a direct sum over every pair of sites and the 27 nearest periodic images,
    matching each separation to a shell radius."""
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3))) @ supercell
    energy = 0.0
    for i in range(len(species)):
        separation = positions[:, None, :] - positions[i] + shifts[None, :, :]
        distance = np.linalg.norm(separation, axis=-1)
        for shell, radius in enumerate(shell_distances):
            # Shell radii differ by more than 1e-2, so 1e-7 picks out one shell.
            bonds = np.sum(np.abs(distance - radius) < 1e-7, axis=1)
            energy += 0.5 * np.sum(V[shell, species[i], species] * bonds)

    return energy


@pytest.mark.parametrize("c_over_a", [None, 1.58])
def test_hcp_energy_against_pair_sum(c_over_a):
    """total_energy on hcp matches a direct sum over pairs of sites, for three species with
    random pair energies on 3 shells."""
    lengths = (5, 6, 4)
    n_shells = 3
    shells = lattice.shell_neighbours_3d(lengths=lengths, n_shells=n_shells, name="hcp",
                                         c_over_a=c_over_a)
    positions, supercell = lattice.site_positions_3d(lengths=lengths, name="hcp",
                                                     c_over_a=c_over_a)
    rng = np.random.default_rng(0)
    V = rng.normal(size=(n_shells, 3, 3))
    V = (V + V.transpose(0, 2, 1)) / 2
    species = rng.integers(0, 3, size=shells.table.shape[0]).astype(np.int8)

    energy = hamiltonian.total_energy(species=species, neighbours=shells.table,
                                      shell_of_column=shells.shell_of_column, V=V)
    # The box is at least 4.3 lattice constants across, so images beyond the nearest 27
    # are out of reach of every shell.
    expected = pair_sum_energy(species=species, positions=positions, supercell=supercell,
                               V=V, shell_distances=shells.shell_distances)

    # Sums of about 2500 O(1) pair energies in different orders; they differ by 1e-11 or
    # less here.
    assert abs(energy - expected) < 1e-9


def test_b19_ground_state():
    """Of all equiatomic configurations of the tutorial hcp alloy on a 2 x 2 x 2 box, the
    lowest are exactly the six B19 arrangements, at -35 meV per atom."""
    spec = alloy.load_alloy(path=B19_FILE)
    lengths = (2, 2, 2)
    # In this box a site meets some neighbours more than once through the periodic images.
    # The table counts every meeting, so the energy per atom is that of the infinite crystal.
    shells = lattice.shell_neighbours_3d(lengths=lengths, n_shells=spec.n_shells,
                                         name=spec.lattice, c_over_a=spec.c_over_a)
    V = spec.pair_matrices()
    n_sites = shells.table.shape[0]

    configs, energies = [], []
    for ones in itertools.combinations(range(n_sites), n_sites // 2):
        species = np.zeros(n_sites, dtype=np.int8)
        species[list(ones)] = 1
        configs.append(species)
        energies.append(hamiltonian.total_energy(
            species=species, neighbours=shells.table,
            shell_of_column=shells.shell_of_column, V=V))
    energies = np.array(energies)

    # Every energy is a whole multiple of 5 meV, so the levels are far apart on this scale.
    assert abs(energies.min() - (-35.0 * n_sites)) < 1e-9
    lowest = {tuple(configs[k]) for k in np.flatnonzero(energies < energies.min() + 1e-9)}

    # B19 has rows of like atoms along one of the three close-packed directions of the basal
    # plane (a1, a2 or a1 + a2), alternating A and B from row to row.
    x, y, _, b = np.unravel_index(np.arange(n_sites), (*lengths, shells.n_basis))
    rows = [y % 2, (x + b) % 2, (x + y + b) % 2]
    b19 = {tuple(pattern) for row in rows for pattern in (row, 1 - row)}

    assert len(b19) == 6
    assert lowest == b19
