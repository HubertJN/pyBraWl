"""One HDF5 file per Wang-Landau run: the alloy, the lattice, ln g and the flat-histogram
samples, with the kept configurations if any.

save_wang_landau  write a run
load_wang_landau  read it back, the samples as the DataFrame the sampler returns and as
                  plain arrays
describe          a printable summary of what a file holds

Layout: root attrs `pybrawl_version`, `created`, `seed`; `/settings` attrs; `/alloy` attr
`toml`; `/lattice` attrs `name`, `lengths`, `n_sites` and datasets `positions`, `supercell`;
`/wang_landau` attrs `e_min`, `bin_width`,
`n_bins` and datasets `ln_g`, `halving_sweeps`, `halving_log_f`; `/samples` one dataset per
column (not `ln_g`, rebuilt on load); `/configs` datasets `species`, `energy`.

Units: a dataset's are its `units` attribute, an attribute's the attribute `<name>_units`
beside it. Energies are totals over all sites, in meV, not per atom.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import pybrawl
from pybrawl import alloy, lattice

TOTAL_ENERGY = "meV, total over all sites (not per atom)"


def save_wang_landau(path, alloy_file, lengths, n_sites, e_min, bin_width, n_bins, ln_g,
                     halving_sweeps, halving_log_f, samples, configs=None,
                     config_energy=None, seed=None, settings=None, units=None):
    """Write a Wang-Landau run and its sampler output to the HDF5 file `path`.

    The alloy is stored as its TOML text, not its path. Site positions and the supercell are
    built from the alloy's lattice and stored with them. The `ln_g` column of `samples` is
    not stored; `load_wang_landau` rebuilds it.

    Parameters
    ----------
    path : path-like
        HDF5 file to write, overwritten if it exists.
    alloy_file : path-like
        TOML alloy definition of the run.
    lengths : tuple of int
        Unit cells per side, 2 or 3 entries.
    n_sites : int
        Number of lattice sites.
    e_min : float
        Centre of bin 0, meV, total over all sites.
    bin_width : float
        Energy bin width, meV, total over all sites.
    n_bins : int
        Number of energy bins.
    ln_g : (n_bins,) ndarray
        ln of the number of states in each bin, up to a constant; -inf for unvisited bins.
    halving_sweeps : ndarray
        Sweeps per walker at each halving of log f and at the end, from
        `callers.wang_landau`.
    halving_log_f : ndarray
        log f at each halving and at the end.
    samples : pandas.DataFrame
        Samples from `callers.wang_landau_sampler`, one row per sample.
    configs : (n_bins, configs_per_bin, n_sites) ndarray of int or None, default None
        Kept configurations, indices into the alloy's elements.
    config_energy : (n_bins, configs_per_bin) ndarray or None, default None
        Energies of `configs`, meV, total over all sites; NaN for empty slots.
    seed : int or None, default None
        Random seed of the run.
    settings : dict or None, default None
        Run settings by name, each stored as an attribute (paths as text).
    units : dict or None, default None
        Units of settings and of sample columns other than energy, by name, e.g.
        {"T_MAX": "K"}.

    Raises
    ------
    ValueError
        If the lattice with `lengths` does not have `n_sites` sites.
    """
    units = units or {}
    # Written beside `path` and moved into place at the end, so a failed save leaves no
    # partial file and any earlier file at `path` untouched.
    path = Path(path)
    part = path.with_name(path.name + ".part")
    try:
        with h5py.File(part, "w") as f:
            f.attrs["pybrawl_version"] = pybrawl.__version__
            f.attrs["created"] = datetime.now(UTC).isoformat(timespec="seconds")
            if seed is not None:
                f.attrs["seed"] = seed

            group = f.create_group("settings")
            for name, value in (settings or {}).items():
                _attribute(group, name, str(value) if isinstance(value, Path) else value,
                           units.get(name))

            toml = Path(alloy_file).read_text()
            f.create_group("alloy").attrs["toml"] = toml

            # Site positions in the order of the species arrays, ready to build structures from.
            spec = alloy.alloy_from_text(toml, source=str(alloy_file))
            name = spec.lattice
            if len(lengths) == 3:
                positions, supercell = lattice.site_positions_3d(
                    lengths=lengths, name=name, c_over_a=spec.c_over_a)
            else:
                positions, supercell = lattice.site_positions_2d(lengths=lengths, name=name)
            if len(positions) != n_sites:
                raise ValueError(f"{name} with lengths {tuple(lengths)} has {len(positions)} "
                                 f"sites, but n_sites is {n_sites}")
            group = f.create_group("lattice")
            group.attrs["name"] = name
            _attribute(group, "lengths", np.asarray(lengths), "unit cells per side")
            _attribute(group, "n_sites", n_sites, "sites")
            _dataset(group, "positions", positions, "lattice constants; row i is site i of every "
                     "species array", compress=False)
            _dataset(group, "supercell", supercell, "lattice constants; the box vectors as rows",
                     compress=False)

            group = f.create_group("wang_landau")
            _attribute(group, "e_min", e_min, TOTAL_ENERGY + "; the centre of bin 0")
            _attribute(group, "bin_width", bin_width, TOTAL_ENERGY)
            _attribute(group, "n_bins", n_bins, "bins")
            _dataset(group, "ln_g", ln_g, "dimensionless: ln of the number of states in each "
                     "bin, up to a constant; -inf for unvisited bins", compress=False)
            _dataset(group, "halving_sweeps", halving_sweeps, "sweeps per walker", compress=False)
            _dataset(group, "halving_log_f", halving_log_f, "dimensionless", compress=False)

            group = f.create_group("samples")
            columns = [name for name in samples.columns if name != "ln_g"]
            group.attrs["columns"] = columns
            for name in columns:
                values = np.stack(samples[name].to_list())
                # Energies stay float64 so the bins rebuilt on load are exact.
                if name != "energy" and np.issubdtype(values.dtype, np.floating):
                    values = values.astype(np.float32)
                _dataset(group, name, values, TOTAL_ENERGY if name == "energy" else units.get(name))

            if configs is not None:
                group = f.create_group("configs")
                _dataset(group, "species", configs, "index into the alloy's elements")
                _dataset(group, "energy", config_energy, TOTAL_ENERGY + "; NaN for empty slots")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, path)


def load_wang_landau(path):
    """Return a run written by `save_wang_landau` as a dict.

    The `ln_g` column of `samples` is rebuilt from the stored ln g and each sample's energy
    bin, and `alloy` from the stored TOML text.

    Parameters
    ----------
    path : path-like
        HDF5 file written by `save_wang_landau`.

    Returns
    -------
    run : dict
        With the keys:

        - file: `pybrawl_version` (str), `created` (str, ISO 8601 UTC), `seed` (int or
          None), `settings` (dict of the run settings by name).
        - alloy: `alloy_toml` (str, the TOML text), `alloy` (`Alloy` rebuilt from it).
        - lattice: `lattice` (str, its name), `lengths` (tuple of int, unit cells per side),
          `n_sites` (int), `positions` ((n_sites, d) ndarray, lattice constants, row i the
          site with flat index i), `supercell` ((d, d) ndarray, box vectors as rows, lattice
          constants), with d = 2 or 3.
        - Wang-Landau: `e_min` (float, centre of bin 0, meV), `bin_width` (float, meV),
          `n_bins` (int), `ln_g` ((n_bins,) ndarray, -inf for unvisited bins),
          `halving_sweeps` and `halving_log_f` (ndarray, sweeps per walker and log f at
          each halving and at the end).
        - samples: `samples` (pandas.DataFrame as `callers.wang_landau_sampler` returns it,
          with its `ln_g` column), `sample_arrays` (dict of each stored column as one
          array, e.g. `energy` of shape (n_samples,) and `asro` of shape (n_samples,
          n_shells, n_species, n_species)).
        - configurations: `configs` ((n_bins, configs_per_bin, n_sites) ndarray of int,
          indices into the alloy's elements) and `config_energy` ((n_bins,
          configs_per_bin) ndarray, meV, NaN for empty slots); both None if not kept.
        - `units` (dict of unit strings by path, such as "wang_landau/e_min").

        Energies are meV, total over all sites.
    """
    with h5py.File(path, "r") as f:
        run = {
            "pybrawl_version": f.attrs["pybrawl_version"],
            "created": f.attrs["created"],
            "seed": f.attrs.get("seed"),
            "settings": {name: _plain(value) for name, value in f["settings"].attrs.items()
                         if not name.endswith("_units")},
            "alloy_toml": f["alloy"].attrs["toml"],
            "lattice": f["lattice"].attrs["name"],
            "lengths": tuple(int(x) for x in f["lattice"].attrs["lengths"]),
            "n_sites": int(f["lattice"].attrs["n_sites"]),
            "positions": f["lattice"]["positions"][()],
            "supercell": f["lattice"]["supercell"][()],
        }
        wl = f["wang_landau"]
        run |= {name: _plain(wl.attrs[name]) for name in ("e_min", "bin_width", "n_bins")}
        run |= {name: wl[name][()] for name in ("ln_g", "halving_sweeps", "halving_log_f")}

        run["sample_arrays"] = {name: f["samples"][name][()]
                                for name in f["samples"].attrs["columns"]}
        # The DataFrame holds a multi-dimensional observable as one array per row.
        columns = {name: values if values.ndim == 1 else list(values)
                   for name, values in run["sample_arrays"].items()}
        if "configs" in f:
            run["configs"] = f["configs"]["species"][()]
            run["config_energy"] = f["configs"]["energy"][()]
        else:
            run["configs"] = run["config_energy"] = None
        run["units"] = _units(f)

    # The sampler's binning of each sample's energy.
    bins = np.floor((columns["energy"] - run["e_min"]) / run["bin_width"] + 0.5)
    run["samples"] = pd.DataFrame(columns | {"ln_g": run["ln_g"][bins.astype(np.int64)]})
    run["alloy"] = alloy.alloy_from_text(run["alloy_toml"], source=f"{path}:/alloy")
    return run


def describe(path):
    """Return a printable summary of an HDF5 file.

    Lists every group with its attributes, and every dataset with its shape, type and size
    on disk, each with its units in brackets.

    Parameters
    ----------
    path : path-like
        HDF5 file, such as one written by `save_wang_landau`.

    Returns
    -------
    str
        The summary, one line per group, attribute and dataset.
    """
    lines = [f"{path}  ({_size(Path(path).stat().st_size)})"]

    def attributes(obj, indent):
        for name, value in obj.attrs.items():
            if name.endswith("_units") or (name == "units" and isinstance(obj, h5py.Dataset)):
                continue
            if isinstance(value, str) and "\n" in value:
                value = f"<text, {value.count(chr(10)) + 1} lines>"
            unit = obj.attrs.get(f"{name}_units")
            lines.append(f"{indent}@{name} = {_plain(value)}" + (f"  [{unit}]" if unit else ""))

    def visit(group, indent):
        attributes(group, indent)
        for name, obj in group.items():
            if isinstance(obj, h5py.Group):
                lines.append(f"{indent}{name}/")
                visit(obj, indent + "    ")
            else:
                size = _size(obj.id.get_storage_size())
                unit = obj.attrs.get("units")
                lines.append(f"{indent}{name}  {obj.shape} {obj.dtype}, {size}"
                             + (f"  [{unit}]" if unit else ""))

    with h5py.File(path, "r") as f:
        visit(f, "    ")
    return "\n".join(lines)


def _attribute(group, name, value, unit=None):
    """Set an attribute, and `<name>_units` beside it if a unit is given."""
    group.attrs[name] = value
    if unit:
        group.attrs[f"{name}_units"] = unit


def _dataset(group, name, data, unit=None, compress=True):
    """Write a dataset, gzip-compressed unless `compress` is False, with its units."""
    options = {"compression": "gzip", "chunks": True} if compress else {}
    dataset = group.create_dataset(name, data=data, **options)
    if unit:
        dataset.attrs["units"] = unit


def _units(f):
    """Return every unit stored in the open file, by path such as "wang_landau/e_min"."""
    found = {}

    def visit(name, obj):
        for key, value in obj.attrs.items():
            if key.endswith("_units"):
                found[f"{name}/{key[:-len('_units')]}"] = value
            elif key == "units" and isinstance(obj, h5py.Dataset):
                found[name] = value

    visit("", f)
    f.visititems(visit)
    return {name.lstrip("/"): value for name, value in found.items()}


def _size(n_bytes):
    """Return a size in bytes as text, in kB below 1 MB."""
    return f"{n_bytes / 1e3:.1f} kB" if n_bytes < 1e6 else f"{n_bytes / 1e6:.1f} MB"


def _plain(value):
    """Return an HDF5 attribute as a plain Python value: numbers, str, or lists."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
