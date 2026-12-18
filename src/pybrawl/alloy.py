"""An alloy read from a TOML file: elements, composition and pair energies.

V[i, j] is meV per bond between elements[i] and elements[j], one matrix per shell,
given contiguously from shell 1. See `tutorial/alloys/` for examples.
"""

import tomllib
from dataclasses import dataclass

import numpy as np

from pybrawl import lattice as lattice_module

# `species` is int8, so this is the hard ceiling on the number of elements.
MAX_SPECIES = 127

SYMMETRY_TOL = 1e-9
COMPOSITION_TOL = 1e-9


@dataclass(frozen=True)
class Alloy:
    """A validated alloy definition.

    Attributes
    ----------
    name : str
        Alloy name; empty if the file gives none.
    elements : tuple of str
        Element symbols; species i is elements[i].
    composition : (n_species,) ndarray
        Requested atom fractions, summing to 1.
    lattice : str
        Lattice name, a key of `LATTICES_3D` or `LATTICES_2D`.
    shells : dict
        Maps the 1-based shell index to its (n_species, n_species) pair matrix, meV per bond.
    units : str
        Energy units of the pair matrices; always "meV".
    path : str
        File the alloy was read from, or the `source` given to `alloy_from_text`.
    c_over_a : float or None
        Axial ratio of an hcp lattice; None for the ideal sqrt(8/3) and for other lattices.
    """

    name: str
    elements: tuple
    composition: np.ndarray
    lattice: str
    shells: dict
    units: str
    path: str
    c_over_a: float | None = None

    @property
    def n_species(self):
        """Number of elements."""
        return len(self.elements)

    @property
    def n_shells(self):
        """Number of coordination shells the interactions cover."""
        return len(self.shells)

    def pair_matrices(self):
        """Return the pair energies of all shells stacked, as `hamiltonian` expects.

        Returns
        -------
        (n_shells, n_species, n_species) ndarray
            V[s] is the pair matrix of shell s + 1, meV per bond.
        """
        return np.stack([self.shells[shell] for shell in sorted(self.shells)])

    def pair_matrix(self, shell=1):
        """Return the pair-energy matrix of one shell.

        Parameters
        ----------
        shell : int, default 1
            1-based shell index, 1 being nearest neighbour.

        Returns
        -------
        (n_species, n_species) ndarray
            Pair energies, meV per bond.

        Raises
        ------
        KeyError
            If the alloy gives no interactions for `shell`.
        """
        if shell not in self.shells:
            raise KeyError(
                f"{self.path}: no interactions given for shell {shell}; "
                f"have {sorted(self.shells)}"
            )

        return self.shells[shell]

    def initial_species(self, n_sites, rng):
        """Return a random configuration with the alloy's composition.

        The counts are rounded by largest remainder, so they sum to exactly `n_sites`.

        Parameters
        ----------
        n_sites : int
            Number of lattice sites.
        rng : numpy.random.Generator
            Random generator used for the shuffle.

        Returns
        -------
        (n_sites,) ndarray of int8
            Species index of each site, shuffled.
        """
        exact = self.composition * n_sites
        counts = np.floor(exact).astype(np.int64)
        leftover = n_sites - int(counts.sum())
        if leftover > 0:
            # Hand out the remaining sites to the largest fractional parts.
            order = np.argsort(-(exact - counts), kind="stable")
            counts[order[:leftover]] += 1

        species = np.repeat(np.arange(self.n_species, dtype=np.int8), counts)
        rng.shuffle(species)

        return species

    def realised_composition(self, species):
        """Return the atom fractions actually present in a configuration.

        Parameters
        ----------
        species : (n_sites,) ndarray of int8
            Species index of each site.

        Returns
        -------
        (n_species,) ndarray
            Fraction of sites holding each species.
        """
        return np.bincount(species, minlength=self.n_species) / species.shape[0]

    def provenance(self, species=None):
        """Return the fields identifying this alloy in output files.

        Parameters
        ----------
        species : (n_sites,) ndarray of int8 or None, default None
            If given, its realised composition is included.

        Returns
        -------
        dict
            Field name to value (str, or int for "n_shells").
        """
        fields = {
            "alloy_file": self.path,
            "alloy_name": self.name,
            "elements": " ".join(self.elements),
            "composition_requested": " ".join(f"{x:.6g}" for x in self.composition),
        }
        if species is not None:
            fields["composition_realised"] = " ".join(
                f"{x:.6g}" for x in self.realised_composition(species)
            )
        fields["alloy_lattice"] = self.lattice
        if self.c_over_a is not None:
            fields["c_over_a"] = f"{self.c_over_a:.10g}"
        fields["n_shells"] = self.n_shells

        return fields


def describe_run(alloy, lengths, shell_table):
    """Return two lines describing the lattice, the atom count and the shells.

    Parameters
    ----------
    alloy : pybrawl.alloy.Alloy
        The alloy being simulated.
    lengths : sequence of int
        Box size in cells.
    shell_table : pybrawl.lattice.ShellTable
        Neighbour table of the box.

    Returns
    -------
    str
        Two newline-separated lines; shell distances are in lattice constants.
    """
    sizes = " x ".join(str(L) for L in lengths)
    n_sites = shell_table.table.shape[0]
    shells = ", ".join(
        f"d = {d:.4f} (z = {z})"
        for d, z in zip(shell_table.shell_distances, shell_table.shell_sizes)
    )
    elements = "-".join(alloy.elements)
    name = alloy.lattice
    if alloy.c_over_a is not None:
        name += f" (c/a = {alloy.c_over_a:.6g})"

    lines = [
        (f"{elements} on {name}, {shell_table.n_basis} site(s)/cell, "
         f"{sizes} cells -> {n_sites} atoms"),
        f"{alloy.n_shells} interaction shell(s): {shells}",
    ]

    return "\n".join(lines)


def _require(table, key, where, path):
    """Return table[key], or raise ValueError naming the file and the missing field."""
    if key not in table:
        raise ValueError(f"{path}: missing '{key}' in [{where}]")

    return table[key]


def load_alloy(path):
    """Read and validate an alloy TOML file.

    Parameters
    ----------
    path : path-like
        The TOML file.

    Returns
    -------
    pybrawl.alloy.Alloy
        The validated alloy.

    Raises
    ------
    ValueError
        If a field is missing or invalid; the message names the file and the field.
    """
    path = str(path)
    with open(path, "rb") as f:
        try:
            doc = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path}: {e}") from None

    return _alloy_from_doc(doc, path)


def alloy_from_text(text, source="<text>"):
    """Validate an alloy from the text of a TOML file, as `load_alloy` does.

    Parameters
    ----------
    text : str
        Contents of an alloy TOML file.
    source : str, default "<text>"
        Names the text in error messages and becomes the alloy's `path`.

    Returns
    -------
    pybrawl.alloy.Alloy
        The validated alloy.

    Raises
    ------
    ValueError
        If a field is missing or invalid; the message names `source` and the field.
    """
    return _alloy_from_doc(tomllib.loads(text), source)


def _is_number(x):
    """Return True for an int or float that is not a bool."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _alloy_from_doc(doc, path):
    """Return the validated Alloy of a parsed TOML document; `path` names it in errors."""
    alloy = doc.get("alloy")
    if alloy is None:
        raise ValueError(f"{path}: missing the [alloy] table")
    interactions = doc.get("interactions")
    if interactions is None:
        raise ValueError(f"{path}: missing the [interactions] table")

    elements = _require(alloy, "elements", "alloy", path)
    if not isinstance(elements, list) or not all(isinstance(e, str) and e for e in elements):
        raise ValueError(f"{path}: 'elements' must be a list of element symbols, "
                         f"got {elements!r}")
    elements = tuple(elements)
    if not elements:
        raise ValueError(f"{path}: 'elements' is empty")
    if len(set(elements)) != len(elements):
        raise ValueError(f"{path}: 'elements' has repeated entries: {elements}")
    if len(elements) > MAX_SPECIES:
        raise ValueError(f"{path}: {len(elements)} elements exceeds the limit of {MAX_SPECIES}")
    n = len(elements)

    composition = _require(alloy, "composition", "alloy", path)
    if not isinstance(composition, list) or not all(_is_number(c) for c in composition):
        raise ValueError(f"{path}: 'composition' must be a list of numbers, "
                         f"got {composition!r}")
    composition = np.asarray(composition, dtype=float)
    if composition.shape != (n,):
        raise ValueError(
            f"{path}: 'composition' has {composition.shape[0]} entries "
            f"but there are {n} elements"
        )
    if not np.all(np.isfinite(composition)):
        raise ValueError(f"{path}: 'composition' has non-finite entries: {composition}")
    if np.any(composition < 0):
        raise ValueError(f"{path}: 'composition' has negative entries: {composition}")
    if abs(composition.sum() - 1.0) > COMPOSITION_TOL:
        raise ValueError(f"{path}: 'composition' sums to {composition.sum()}, not 1")

    lattice = _require(alloy, "lattice", "alloy", path)
    if lattice not in lattice_module.LATTICES_3D and lattice not in lattice_module.LATTICES_2D:
        raise ValueError(
            f"{path}: unknown lattice {lattice!r}, expected one of "
            f"{tuple(lattice_module.LATTICES_3D)} or {tuple(lattice_module.LATTICES_2D)}"
        )

    c_over_a = alloy.get("c_over_a")
    if c_over_a is not None:
        if lattice != "hcp":
            raise ValueError(f"{path}: 'c_over_a' is only meaningful for the hcp lattice, "
                             f"not {lattice!r}")
        if not _is_number(c_over_a) or not np.isfinite(c_over_a) or c_over_a <= 0:
            raise ValueError(f"{path}: 'c_over_a' must be a positive number, "
                             f"got {c_over_a!r}")
        c_over_a = float(c_over_a)

    units = interactions.get("units", "meV")
    if units != "meV":
        raise ValueError(f"{path}: 'units' must be 'meV', got {units!r}")

    shell_tables = interactions.get("shells")
    if not shell_tables:
        raise ValueError(f"{path}: no [[interactions.shells]] entries")
    if not isinstance(shell_tables, list) or not all(isinstance(e, dict) for e in shell_tables):
        raise ValueError(f"{path}: 'shells' must be [[interactions.shells]] tables")

    shells = {}
    for entry in shell_tables:
        index = _require(entry, "shell", "interactions.shells", path)
        if not isinstance(index, int) or isinstance(index, bool) or index < 1:
            raise ValueError(f"{path}: shell index must be an integer >= 1, got {index!r}")
        if index in shells:
            raise ValueError(f"{path}: shell {index} is given more than once")

        V = _require(entry, "V", "interactions.shells", path)
        if (not isinstance(V, list) or not all(isinstance(row, list) for row in V)
                or not all(_is_number(x) for row in V for x in row)):
            raise ValueError(f"{path}: shell {index} matrix must be a list of rows of "
                             f"numbers, got {V!r}")
        if any(len(row) != n for row in V) or len(V) != n:
            raise ValueError(
                f"{path}: shell {index} matrix has rows of lengths {[len(r) for r in V]}, "
                f"expected {n} rows of {n} for elements {elements}"
            )
        V = np.asarray(V, dtype=float)
        if not np.all(np.isfinite(V)):
            raise ValueError(f"{path}: shell {index} matrix has non-finite entries")
        if not np.allclose(V, V.T, atol=SYMMETRY_TOL):
            raise ValueError(
                f"{path}: shell {index} matrix is not symmetric; V[i, j] is the energy "
                "of one bond and cannot depend on which end you read it from"
            )

        shells[index] = V

    if sorted(shells) != list(range(1, len(shells) + 1)):
        raise ValueError(
            f"{path}: shells {sorted(shells)} are not contiguous from 1. Give every "
            "shell up to the furthest one you need, using a matrix of zeros where an "
            "interaction vanishes."
        )

    name = alloy.get("name", "")
    if not isinstance(name, str):
        raise ValueError(f"{path}: 'name' must be text, got {name!r}")  # noqa: TRY004

    return Alloy(
        name=name,
        elements=elements,
        composition=composition,
        lattice=lattice,
        shells=shells,
        units=units,
        path=path,
        c_over_a=c_over_a,
    )
