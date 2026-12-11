"""Configurations written for other programs.

write_extxyz  configurations as frames of one extended XYZ file (OVITO, ASE, VESTA)
"""

import numpy as np


def write_extxyz(path, species, elements, positions, supercell, lattice_constant, info):
    """Write configurations to `path` as extended XYZ, one frame per row of `species`.

    Positions and box vectors are written in angstrom, with periodic boundaries.

    Parameters
    ----------
    path : path-like
        File to write, overwritten if it exists.
    species : (n_frames, n_sites) array_like of int
        Configurations, indices into `elements`.
    elements : sequence of str
        Element symbols, indexed by species.
    positions : (n_sites, 3) array_like
        Site positions, lattice constants.
    supercell : (3, 3) array_like
        Box vectors as rows, lattice constants.
    lattice_constant : float
        Lattice constant, angstrom.
    info : sequence of dict
        One dict per frame of extra comment-line fields by name, such as energies.
    """
    species = np.asarray(species)
    xyz = np.asarray(positions, dtype=float) * lattice_constant
    lattice = " ".join(f"{x:.10g}" for x in np.asarray(supercell).ravel() * lattice_constant)
    symbols = np.asarray(elements)
    with open(path, "w") as f:
        for frame, fields in zip(species, info):
            comment = [f'Lattice="{lattice}"', "Properties=species:S:1:pos:R:3",
                       'pbc="T T T"']
            comment += [f"{name}={_value(value)}" for name, value in fields.items()]
            f.write(f"{len(frame)}\n{' '.join(comment)}\n")
            f.writelines(f"{symbol:<2} {x:16.10f} {y:16.10f} {z:16.10f}\n"
                         for symbol, (x, y, z) in zip(symbols[frame], xyz))


def _value(value):
    """Return a comment-line value as text: numbers to 10 significant figures."""
    if isinstance(value, (float, np.floating)):
        return f"{value:.10g}"
    return str(value)
