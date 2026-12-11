"""Model: the fixed parts of a simulation (geometry, V, move kind, proposal, energy
change), checked to fit together.

Proposals have the signature move(species, neighbours, site, u, n_species) -> (i, x),
with u uniform in [0, 1). For swaps x is the partner site; for flips the new species.
"""

import numpy as np
from numba import njit

from pybrawl import hamiltonian


@njit(cache=True)
def any_pair(species, neighbours, site, u, n_species):
    """Propose swapping `site` with a uniformly random site anywhere on the lattice.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z) ndarray of int64
        Neighbour table the proposal samples from (`Model.move_neighbours`).
    site : int
        Site the move starts from.
    u : float
        Uniform random number in [0, 1).
    n_species : int
        Number of species.

    Returns
    -------
    i : int
        `site`.
    x : int
        Partner site, possibly `site` itself.
    """
    return site, int(u * neighbours.shape[0])


@njit(cache=True)
def nearest_neighbour(species, neighbours, site, u, n_species):
    """Propose swapping `site` with a uniformly random nearest neighbour (Kawasaki dynamics).

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z) ndarray of int64
        Neighbour table the proposal samples from (`Model.move_neighbours`).
    site : int
        Site the move starts from.
    u : float
        Uniform random number in [0, 1).
    n_species : int
        Number of species.

    Returns
    -------
    i : int
        `site`.
    x : int
        Partner site, a column of row `site` of `neighbours`.
    """
    return site, neighbours[site, int(u * neighbours.shape[1])]


@njit(cache=True)
def flip(species, neighbours, site, u, n_species):
    """Propose changing `site` to a uniformly random different species.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index of each site.
    neighbours : (n_sites, z) ndarray of int64
        Neighbour table the proposal samples from (`Model.move_neighbours`).
    site : int
        Site the move starts from.
    u : float
        Uniform random number in [0, 1).
    n_species : int
        Number of species.

    Returns
    -------
    i : int
        `site`.
    x : int
        New species index, different from species[site].
    """
    old = species[site]
    new = int(u * (n_species - 1))
    if new >= old:
        new += 1
    return site, new


# Kind -> proposals that produce that kind of move.
MOVES_OF_KIND = {
    "swap": (any_pair, nearest_neighbour),
    "flip": (flip,),
}

# Kind -> energy-change function used when none is given.
DEFAULT_DELTA = {
    "swap": hamiltonian.delta_energy_swap,
    "flip": hamiltonian.delta_energy_flip,
}


class Model:
    """The fixed parts of a simulation, checked to fit together.

    Parameters
    ----------
    kind : str
        "swap" (conserves composition) or "flip".
    move : callable
        Proposal of that kind: `any_pair` or `nearest_neighbour` for swaps, `flip` for flips.
    V : (n_shells, n_species, n_species) ndarray
        Pair energies, meV per bond, symmetric in the last two axes.
    shell_table : pybrawl.lattice.ShellTable
        Neighbour table with the same number of shells as `V`.
    delta_fn : callable or None, default None
        Numba @njit energy-change function with the signature of
        `hamiltonian.delta_energy_swap`; None picks the default for `kind`.

    Attributes
    ----------
    kind : str
        "swap" or "flip".
    move : callable
        The proposal.
    delta_fn : callable
        The energy-change function, meV.
    V : (n_shells, n_species, n_species) ndarray
        Pair energies, meV per bond.
    n_species : int
        Number of species.
    neighbours : (n_sites, z_total) ndarray of int64
        Full neighbour table, `shell_table.table`.
    shell_of_column : (z_total,) ndarray of int64
        0-based shell of each column of `neighbours`.
    move_neighbours : (n_sites, z) ndarray of int64
        Table the proposal samples from: the first shell only for `nearest_neighbour`,
        the whole table otherwise.

    Raises
    ------
    ValueError
        If the pieces do not fit together.
    """

    def __init__(self, kind, move, V, shell_table, delta_fn=None):
        if kind not in MOVES_OF_KIND:
            raise ValueError(f"kind must be one of {tuple(MOVES_OF_KIND)}, got {kind!r}")

        if move not in MOVES_OF_KIND[kind]:
            names = [m.__name__ for m in MOVES_OF_KIND[kind]]
            raise ValueError(
                f"{kind} dynamics needs one of the moves {names}, got "
                f"{getattr(move, '__name__', move)!r}"
            )

        if V.ndim != 3 or V.shape[1] != V.shape[2]:
            raise ValueError(f"V must have shape (n_shells, n, n), got {V.shape}")

        n_shells = shell_table.shell_sizes.size
        if V.shape[0] != n_shells:
            raise ValueError(f"V has {V.shape[0]} shells but shell_table has {n_shells}")

        if not np.allclose(V, V.transpose(0, 2, 1)):
            raise ValueError("V must be symmetric in its last two axes")

        n_species = V.shape[1]
        if kind == "flip" and n_species < 2:
            raise ValueError("flip dynamics needs at least 2 species")

        if delta_fn is None:
            delta_fn = DEFAULT_DELTA[kind]
            # Without self-images (a box large enough for its shells) flips can skip the
            # check for them.
            sites = np.arange(shell_table.table.shape[0])[:, None]
            if kind == "flip" and not np.any(shell_table.table == sites):
                delta_fn = hamiltonian.delta_energy_flip_no_self
        elif not hasattr(delta_fn, "py_func"):
            raise ValueError("delta_fn must be a numba @njit function")

        self.kind = kind
        self.move = move
        self.delta_fn = delta_fn
        self.V = V
        self.n_species = n_species
        self.neighbours = shell_table.table
        self.shell_of_column = shell_table.shell_of_column

        table = shell_table.table
        if move is nearest_neighbour:
            table = np.ascontiguousarray(table[:, :shell_table.shell_sizes[0]])
        self.move_neighbours = table

    @property
    def is_flip(self):
        """True for flip dynamics, False for swap."""
        return self.kind == "flip"

    @property
    def n_sites(self):
        """Number of lattice sites."""
        return self.neighbours.shape[0]
