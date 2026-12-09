"""Periodic lattice geometry: neighbour tables grouped into coordination shells.

The box is Lx x Ly x Lz cells of the conventional cubic cell (1, 2 or 4 sites for sc, bcc,
fcc). Site (x, y, z, b) has flat index ((x * Ly + y) * Lz + z) * n_basis + b. Distances
are in units of the cubic lattice constant.

A box smaller than 2 * max|dn| + 1 cells on an axis lets a site see periodic images of
itself, so bonds are over-counted; shells 1-3 of a cubic lattice need L >= 3.
"""

from typing import NamedTuple

import numpy as np

# Lattice name -> (cell matrix with the cell vectors as rows, fractional basis positions).
LATTICES_3D = {
    "cubic": (np.eye(3), np.array([[0.0, 0.0, 0.0]])),
    "bcc": (np.eye(3), np.array([[0.0, 0.0, 0.0],
                                 [0.5, 0.5, 0.5]])),
    "fcc": (np.eye(3), np.array([[0.0, 0.0, 0.0],
                                 [0.0, 0.5, 0.5],
                                 [0.5, 0.0, 0.5],
                                 [0.5, 0.5, 0.0]])),
}

LATTICES_2D = {
    "square": (np.eye(2), np.array([[0.0, 0.0]])),
}

# Relative tolerance for deciding that two neighbour distances belong to the same shell.
# For the lattices above every squared distance is an exact multiple of 0.25, so shells
# are separated by wide exact gaps and this is only insurance.
SHELL_TOL = 1e-9


class ShellTable(NamedTuple):
    """Neighbour table: row i lists the neighbours of site i shell by shell, and
    `shell_of_column` gives the 0-based shell of each column, for indexing V."""

    table: np.ndarray
    shell_of_column: np.ndarray
    shell_sizes: np.ndarray
    shell_distances: np.ndarray
    n_basis: int


def site_index(x, y, z, Lx, Ly, Lz, b=0, n_basis=1):
    """Return the flat index of basis atom b in cell (x, y, z), wrapping the cell."""
    x = x % Lx
    y = y % Ly
    z = z % Lz

    return ((x * Ly + y) * Lz + z) * n_basis + b


def structure_3d(name):
    """Return (cell, fractional basis) for a key of LATTICES_3D."""
    if name not in LATTICES_3D:
        raise ValueError(f"unknown lattice {name!r}, expected one of {tuple(LATTICES_3D)}")

    cell, basis = LATTICES_3D[name]

    return cell, basis


def structure_2d(name):
    """Return (cell, fractional basis) for a key of LATTICES_2D."""
    if name not in LATTICES_2D:
        raise ValueError(f"unknown lattice {name!r}, expected one of {tuple(LATTICES_2D)}")

    cell, basis = LATTICES_2D[name]

    return cell, basis


def site_positions_3d(lengths, name):
    """Return (positions, supercell) of a 3D lattice of `lengths` cells, in lattice
    constants: positions (n_sites, 3), row i the site with flat index i, and supercell
    (3, 3), the box vectors as rows."""
    cell, basis = structure_3d(name)
    origins = np.stack(np.meshgrid(*[np.arange(L) for L in lengths], indexing="ij"),
                       axis=-1).reshape(-1, 3)
    positions = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3) @ cell
    return positions, np.asarray(lengths)[:, None] * cell


def site_positions_2d(lengths, name):
    """Return (positions, supercell) of a 2D lattice of `lengths` cells, as
    `site_positions_3d` does in 2D."""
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
    """Return (offsets, shell_sizes, shell_distances) for the first n_shells shells.

    offsets[b] lists (dn, b') for basis atom b, shell by shell. Every basis atom must see
    the same shells, or ValueError is raised.
    """
    if n_shells < 1:
        raise ValueError(f"n_shells must be at least 1, got {n_shells}")

    n_basis = basis.shape[0]
    radius = 1
    while True:
        # A shell is only trustworthy if it lies strictly inside the search box, since a
        # larger radius could still contribute to it.
        safe = radius * min(np.linalg.norm(v) for v in cell)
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


def shell_neighbours_3d(lengths, n_shells=1, name="cubic"):
    """Return the ShellTable of a periodic 3D lattice of `lengths` cells."""
    Lx, Ly, Lz = (int(length) for length in lengths)
    cell, basis = structure_3d(name)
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
    """Return the nearest-neighbour ShellTable of a periodic square lattice."""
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
