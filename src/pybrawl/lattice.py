"""Periodic lattice geometry: neighbour tables grouped into coordination shells.

The box is Lx x Ly x Lz cells: the conventional cubic cell for sc, bcc and fcc (1, 2 or 4
sites) and the primitive hexagonal cell for hcp (2 sites). Site (x, y, z, b) has flat index
((x * Ly + y) * Lz + z) * n_basis + b. Distances are in units of the lattice constant a.

The hcp cell vectors are (1, 0, 0), (-1/2, sqrt(3)/2, 0) and (0, 0, c/a), so the box is a
prism on a 120 degree rhombus. The axial ratio c/a defaults to the ideal sqrt(8/3) and can
be set with `c_over_a`. Shells are grouped by distance alone. At the ideal ratio the 12
nearest neighbours form one shell; at any other ratio they split into the 6 in the basal
plane, at distance 1, and the 6 in the adjacent planes, at sqrt(1/3 + (c/a)^2 / 4), which
come first below the ideal ratio and second above it.

A box smaller than 2 * max|dn| + 1 cells on an axis lets a site see periodic images of
itself, so bonds are over-counted; shells 1-3 of a cubic lattice need L >= 3.
"""

from typing import NamedTuple

import numpy as np

# Axial ratio of hcp at which the 12 nearest neighbours are equidistant.
HCP_IDEAL_C_OVER_A = np.sqrt(8.0 / 3.0)

# Lattice name -> (cell matrix with the cell vectors as rows, fractional basis positions).
# The hcp entry holds the ideal axial ratio; `structure_3d` rescales it on request.
LATTICES_3D = {
    "cubic": (np.eye(3), np.array([[0.0, 0.0, 0.0]])),
    "bcc": (np.eye(3), np.array([[0.0, 0.0, 0.0],
                                 [0.5, 0.5, 0.5]])),
    "fcc": (np.eye(3), np.array([[0.0, 0.0, 0.0],
                                 [0.0, 0.5, 0.5],
                                 [0.5, 0.0, 0.5],
                                 [0.5, 0.5, 0.0]])),
    "hcp": (np.array([[1.0, 0.0, 0.0],
                      [-0.5, np.sqrt(3.0) / 2.0, 0.0],
                      [0.0, 0.0, HCP_IDEAL_C_OVER_A]]),
            np.array([[0.0, 0.0, 0.0],
                      [1.0 / 3.0, 2.0 / 3.0, 0.5]])),
}

LATTICES_2D = {
    "square": (np.eye(2), np.array([[0.0, 0.0]])),
}

# Tolerance on squared distances for deciding that two neighbours belong to the same shell.
# For the cubic lattices above every squared distance is an exact multiple of 0.25, so
# shells are separated by wide exact gaps and this is only insurance. For hcp it also sets
# how close to ideal the axial ratio must be for the nearest neighbours to stay one shell:
# c/a = 1.633 is not close enough.
SHELL_TOL = 1e-9


class ShellTable(NamedTuple):
    """Neighbour table of a periodic lattice, grouped into coordination shells.

    Row i of `table` lists the neighbours of site i shell by shell, and `shell_of_column`
    gives the 0-based shell of each column, for indexing V.

    Attributes
    ----------
    table : (n_sites, z_total) ndarray of int64
        Flat indices of the neighbours of each site; z_total is the sum of `shell_sizes`.
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `table`.
    shell_sizes : (n_shells,) ndarray of int64
        Coordination number of each shell.
    shell_distances : (n_shells,) ndarray
        Radius of each shell, in lattice constants.
    n_basis : int
        Number of sites per conventional cell.
    """

    table: np.ndarray
    shell_of_column: np.ndarray
    shell_sizes: np.ndarray
    shell_distances: np.ndarray
    n_basis: int


def site_index(x, y, z, Lx, Ly, Lz, b=0, n_basis=1):
    """Return the flat index of basis atom b in cell (x, y, z), wrapping the cell.

    Parameters
    ----------
    x, y, z : int
        Cell coordinates; wrapped periodically into the box.
    Lx, Ly, Lz : int
        Box size in cells along each axis.
    b : int, default 0
        Basis atom within the cell.
    n_basis : int, default 1
        Number of sites per cell.

    Returns
    -------
    int
        ((x * Ly + y) * Lz + z) * n_basis + b, with x, y, z wrapped.
    """
    x = x % Lx
    y = y % Ly
    z = z % Lz

    return ((x * Ly + y) * Lz + z) * n_basis + b


def structure_3d(name, c_over_a=None):
    """Return the cell and fractional basis of a 3D lattice.

    Parameters
    ----------
    name : str
        A key of `LATTICES_3D`: "cubic", "bcc", "fcc" or "hcp".
    c_over_a : float or None, default None
        Axial ratio of hcp; None is the ideal sqrt(8/3). Not allowed for other lattices.

    Returns
    -------
    cell : (3, 3) ndarray
        Cell vectors as rows, in lattice constants.
    basis : (n_basis, 3) ndarray
        Fractional positions of the basis atoms.

    Raises
    ------
    ValueError
        If `name` is not a key of `LATTICES_3D`, if `c_over_a` is given for a lattice
        other than hcp, or if it is not a positive finite number.
    """
    if name not in LATTICES_3D:
        raise ValueError(f"unknown lattice {name!r}, expected one of {tuple(LATTICES_3D)}")

    cell, basis = LATTICES_3D[name]
    if c_over_a is None:
        return cell, basis

    if name != "hcp":
        raise ValueError(f"c_over_a is only meaningful for hcp, not {name!r}")
    if not np.isfinite(c_over_a) or c_over_a <= 0:
        raise ValueError(f"c_over_a must be a positive finite number, got {c_over_a!r}")

    cell = cell.copy()
    cell[2, 2] = c_over_a

    return cell, basis


def structure_2d(name):
    """Return the cell and fractional basis of a 2D lattice.

    Parameters
    ----------
    name : str
        A key of `LATTICES_2D`: "square".

    Returns
    -------
    cell : (2, 2) ndarray
        Cell vectors as rows, in lattice constants.
    basis : (n_basis, 2) ndarray
        Fractional positions of the basis atoms.

    Raises
    ------
    ValueError
        If `name` is not a key of `LATTICES_2D`.
    """
    if name not in LATTICES_2D:
        raise ValueError(f"unknown lattice {name!r}, expected one of {tuple(LATTICES_2D)}")

    cell, basis = LATTICES_2D[name]

    return cell, basis


def site_positions_3d(lengths, name, c_over_a=None):
    """Return the site positions and box vectors of a 3D lattice of `lengths` cells.

    Parameters
    ----------
    lengths : tuple of int
        Box size in cells, (Lx, Ly, Lz).
    name : str
        A key of `LATTICES_3D`.
    c_over_a : float or None, default None
        Axial ratio of hcp; None is the ideal sqrt(8/3). Not allowed for other lattices.

    Returns
    -------
    positions : (n_sites, 3) ndarray
        Site positions in lattice constants; row i is the site with flat index i.
    supercell : (3, 3) ndarray
        Box vectors as rows, in lattice constants.
    """
    cell, basis = structure_3d(name, c_over_a)
    origins = np.stack(np.meshgrid(*[np.arange(L) for L in lengths], indexing="ij"),
                       axis=-1).reshape(-1, 3)
    positions = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3) @ cell
    return positions, np.asarray(lengths)[:, None] * cell


def site_positions_2d(lengths, name):
    """Return the site positions and box vectors of a 2D lattice of `lengths` cells.

    Parameters
    ----------
    lengths : tuple of int
        Box size in cells, (Lx, Ly).
    name : str
        A key of `LATTICES_2D`.

    Returns
    -------
    positions : (n_sites, 2) ndarray
        Site positions in lattice constants; row i is the site with flat index i.
    supercell : (2, 2) ndarray
        Box vectors as rows, in lattice constants.
    """
    cell, basis = structure_2d(name)
    origins = np.stack(np.meshgrid(*[np.arange(L) for L in lengths], indexing="ij"),
                       axis=-1).reshape(-1, 2)
    positions = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 2) @ cell
    return positions, np.asarray(lengths)[:, None] * cell


def _group_by_distance(squared):
    """Return the distinct squared distances, clustered within SHELL_TOL and sorted."""
    distinct = []
    for d2 in sorted(squared):
        if not distinct or d2 - distinct[-1] > SHELL_TOL:
            distinct.append(d2)

    return distinct


def shell_offsets_3d(cell, basis, n_shells):
    """Return the neighbour offsets, sizes and radii of the first `n_shells` shells.

    Every basis atom must see the same shells.

    Parameters
    ----------
    cell : (3, 3) ndarray
        Cell vectors as rows, in lattice constants.
    basis : (n_basis, 3) ndarray
        Fractional positions of the basis atoms.
    n_shells : int
        Number of shells to find.

    Returns
    -------
    offsets : list of list of tuple
        offsets[b] lists (dn, b') for basis atom b, shell by shell, with dn a tuple of 3
        ints (the cell offset) and b' the neighbour's basis atom.
    shell_sizes : (n_shells,) ndarray of int64
        Coordination number of each shell.
    shell_distances : (n_shells,) ndarray
        Radius of each shell, in lattice constants.

    Raises
    ------
    ValueError
        If `n_shells` < 1, if basis atoms see different shell sizes, or if the shells are
        not resolved within a radius of 8 cells.
    """
    if n_shells < 1:
        raise ValueError(f"n_shells must be at least 1, got {n_shells}")

    n_basis = basis.shape[0]
    # Distance between opposite faces of the cell along each axis. It equals the length of
    # the cell vector only when the cell is orthogonal.
    spacings = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    radius = 1
    while True:
        # A shell is only trustworthy if it lies strictly inside the search box, since a
        # larger radius could still contribute to it. The box reaches `radius` face
        # spacings from the origin.
        safe = radius * spacings.min()
        per_basis, sizes, distances = [], None, None
        complete = True

        for b in range(n_basis):
            found = {}
            for n1 in range(-radius, radius + 1):
                for n2 in range(-radius, radius + 1):
                    for n3 in range(-radius, radius + 1):
                        for bp in range(n_basis):
                            dn = np.array([n1, n2, n3], dtype=float)
                            d = (dn + basis[bp] - basis[b]) @ cell
                            d2 = float(d @ d)
                            if d2 > SHELL_TOL:
                                found.setdefault(d2, []).append(((n1, n2, n3), bp))

            keys = [d2 for d2 in _group_by_distance(found) if d2 < safe * safe]
            if len(keys) < n_shells:
                complete = False
                break

            keys = keys[:n_shells]
            grouped = []
            for key in keys:
                # Collect every offset whose distance matches this shell.
                members = []
                for d2, entries in found.items():
                    if abs(d2 - key) <= SHELL_TOL:
                        members += entries
                grouped.append(members)

            b_sizes = [len(g) for g in grouped]
            if sizes is None:
                sizes, distances = b_sizes, [k**0.5 for k in keys]
            elif b_sizes != sizes:
                raise ValueError(
                    f"basis atom {b} has shell sizes {b_sizes} but basis atom 0 has "
                    f"{sizes}; only lattices whose sites are all equivalent are supported"
                )
            per_basis.append([entry for g in grouped for entry in g])

        if complete:
            return (per_basis,
                    np.array(sizes, dtype=np.int64),
                    np.array(distances, dtype=float))

        radius += 1
        if radius > 8:
            raise ValueError(f"could not resolve {n_shells} shells within a radius of 8 cells")


def shell_neighbours_3d(lengths, n_shells=1, name="cubic", c_over_a=None):
    """Return the ShellTable of a periodic 3D lattice of `lengths` cells.

    Parameters
    ----------
    lengths : tuple of int
        Box size in cells, (Lx, Ly, Lz).
    n_shells : int, default 1
        Number of coordination shells to include.
    name : str, default "cubic"
        A key of `LATTICES_3D`.
    c_over_a : float or None, default None
        Axial ratio of hcp; None is the ideal sqrt(8/3). Not allowed for other lattices.

    Returns
    -------
    pybrawl.lattice.ShellTable
        Neighbour table of the n_basis * Lx * Ly * Lz sites.
    """
    Lx, Ly, Lz = (int(length) for length in lengths)
    cell, basis = structure_3d(name, c_over_a)
    offsets, shell_sizes, shell_distances = shell_offsets_3d(cell, basis, n_shells)

    n_basis = basis.shape[0]
    n_sites = n_basis * Lx * Ly * Lz
    z_total = int(shell_sizes.sum())
    table = np.empty((n_sites, z_total), dtype=np.int64)
    shell_of_column = np.concatenate(
        [np.full(size, shell, dtype=np.int64) for shell, size in enumerate(shell_sizes)]
    )

    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                for b in range(n_basis):
                    i = site_index(x, y, z, Lx, Ly, Lz, b, n_basis)
                    for column, ((dx, dy, dz), bp) in enumerate(offsets[b]):
                        table[i, column] = site_index(
                            x + dx, y + dy, z + dz, Lx, Ly, Lz, bp, n_basis
                        )

    return ShellTable(table, shell_of_column, shell_sizes, shell_distances, n_basis)


def shell_neighbours_2d(lengths):
    """Return the nearest-neighbour ShellTable of a periodic square lattice.

    Parameters
    ----------
    lengths : tuple of int
        Box size in cells, (Lx, Ly).

    Returns
    -------
    pybrawl.lattice.ShellTable
        Neighbour table of the Lx * Ly sites, with one shell of 4 neighbours.
    """
    Lx, Ly = (int(length) for length in lengths)
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    n_basis = 1
    n_sites = n_basis * Lx * Ly
    z_total = len(offsets)
    table = np.empty((n_sites, z_total), dtype=np.int64)
    shell_of_column = np.full(z_total, 0, dtype=np.int64)
    shell_sizes = np.array([z_total], dtype=np.int64)
    shell_distances = np.array([1], dtype=float)

    for x in range(Lx):
        for y in range(Ly):
            i = site_index(x, y, 0, Lx, Ly, 1)
            for column, (dx, dy) in enumerate(offsets):
                table[i, column] = site_index(x + dx, y + dy, 0, Lx, Ly, 1)

    return ShellTable(table, shell_of_column, shell_sizes, shell_distances, n_basis)
