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
    """A validated alloy definition. `shells` maps 1-based shell index to its (n, n)
    pair matrix in meV per bond."""

    name: str
    elements: tuple
    composition: np.ndarray
    lattice: str
    shells: dict
    units: str
    path: str

    @property
    def n_species(self):
        """Number of elements."""
        return len(self.elements)

    @property
    def n_shells(self):
        """Number of coordination shells the interactions cover."""
        return len(self.shells)

    def pair_matrices(self):
        """Return the pair energies as one (n_shells, n, n) array, as hamiltonian expects."""
        return np.stack([self.shells[shell] for shell in sorted(self.shells)])

    def pair_matrix(self, shell=1):
        """Return the (n, n) pair-energy matrix of one shell, 1 being nearest neighbour."""
        if shell not in self.shells:
            raise KeyError(
                f"{self.path}: no interactions given for shell {shell}; "
                f"have {sorted(self.shells)}"
            )

        return self.shells[shell]

    def initial_species(self, n_sites, rng):
        """Return a shuffled int8 configuration with the composition rounded by largest
        remainder, so the counts sum to exactly `n_sites`."""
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
        """Return the atom fractions actually present in a configuration."""
        return np.bincount(species, minlength=self.n_species) / species.shape[0]

    def provenance(self, species=None):
        """Return the fields identifying this alloy in output files, including the
        realised composition if `species` is given."""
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
        fields["n_shells"] = self.n_shells

        return fields


def describe_run(alloy, lengths, shell_table):
    """Return two lines describing the lattice, the atom count and the shells."""
    sizes = " x ".join(str(L) for L in lengths)
    n_sites = shell_table.table.shape[0]
    shells = ", ".join(
        f"d = {d:.4f} (z = {z})"
        for d, z in zip(shell_table.shell_distances, shell_table.shell_sizes)
    )
    elements = "-".join(alloy.elements)

    lines = [
        (f"{elements} on {alloy.lattice}, {shell_table.n_basis} site(s)/cell, "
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
    """Read and validate an alloy TOML file, raising ValueError naming any bad field."""
    path = str(path)
    with open(path, "rb") as f:
        doc = tomllib.load(f)

    return _alloy_from_doc(doc, path)


def alloy_from_text(text, source="<text>"):
    """Validate an alloy from the text of a TOML file, as `load_alloy` does; `source`
    names it in error messages and becomes its `path`."""
    return _alloy_from_doc(tomllib.loads(text), source)


def _alloy_from_doc(doc, path):
    """Return the validated Alloy of a parsed TOML document; `path` names it in errors."""
    alloy = doc.get("alloy")
    if alloy is None:
        raise ValueError(f"{path}: missing the [alloy] table")
    interactions = doc.get("interactions")
    if interactions is None:
        raise ValueError(f"{path}: missing the [interactions] table")

    elements = tuple(_require(alloy, "elements", "alloy", path))
    if not elements:
        raise ValueError(f"{path}: 'elements' is empty")
    if len(set(elements)) != len(elements):
        raise ValueError(f"{path}: 'elements' has repeated entries: {elements}")
    if len(elements) > MAX_SPECIES:
        raise ValueError(f"{path}: {len(elements)} elements exceeds the limit of {MAX_SPECIES}")
    n = len(elements)

    composition = np.asarray(_require(alloy, "composition", "alloy", path), dtype=float)
    if composition.shape != (n,):
        raise ValueError(
            f"{path}: 'composition' has {composition.shape[0]} entries "
            f"but there are {n} elements"
        )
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

    units = interactions.get("units", "meV")
    if units != "meV":
        raise ValueError(f"{path}: 'units' must be 'meV', got {units!r}")

    shell_tables = interactions.get("shells")
    if not shell_tables:
        raise ValueError(f"{path}: no [[interactions.shells]] entries")

    shells = {}
    for entry in shell_tables:
        index = _require(entry, "shell", "interactions.shells", path)
        if not isinstance(index, int) or index < 1:
            raise ValueError(f"{path}: shell index must be an integer >= 1, got {index!r}")
        if index in shells:
            raise ValueError(f"{path}: shell {index} is given more than once")

        V = np.asarray(_require(entry, "V", "interactions.shells", path), dtype=float)
        if V.shape != (n, n):
            raise ValueError(
                f"{path}: shell {index} matrix has shape {V.shape}, expected ({n}, {n}) "
                f"for elements {elements}"
            )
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

    return Alloy(
        name=alloy.get("name", ""),
        elements=elements,
        composition=composition,
        lattice=lattice,
        shells=shells,
        units=units,
        path=path,
    )
