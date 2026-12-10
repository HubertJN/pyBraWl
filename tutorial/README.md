# pyBraWl tutorial

A full run from the command line, on the equiatomic AlTiCrMo high-entropy alloy (bcc, pair
interactions over six shells). It orders on cooling in two steps, near 1600 K and 400 K.

- `alloys/`: example alloy definitions (TOML)
- `runs/`: run files for `pybrawl-run`
- `example_alticrmo.ipynb`: the same run from a notebook, with the results read back in Python

Install pyBraWl first (see the main README). That installs the commands `pybrawl-run` and
`pybrawl-plot` in the virtual environment, so activate it before running them. Every command
below is run from this folder.

## 1. Run

```bash
pybrawl-run runs/example_alticrmo.toml --n-proc 8
```

This takes under a minute on 8 cores. It runs these steps in order:

1. **Anneal** a random configuration from `T_max` down to `T_min`. The lowest energy seen,
   and the spread of energies at `T_max`, set the energy range for Wang-Landau.
2. **Wang-Landau** estimates the density of states g(E) over that range. `--n-proc` walkers
   share one estimate, each on its own core.
3. **Flat-histogram sampling** with g(E) fixed records the energy and the Warren-Cowley
   short-range order at every sample, and keeps a few configurations per energy bin.
4. **Save** the whole run to one HDF5 file, `runs/alticrmo_run.h5` (the run file's
   `output`).

The command prints as it goes: the lattice, the energy range and bins, how many bins
Wang-Landau visited, the sweeps in all, and finally a summary of the saved file.

- `--n-proc N` is the number of Wang-Landau walkers, one core each (default 1). It can't be
  more than the cores available. The result depends on it, and on the seed in the run file,
  but on nothing else. To reproduce a run, use the same run file and the same `--n-proc`.
- The command never overwrites an existing output file: it stops before simulating. Add
  `--force` to replace it.
- `pybrawl-run -h` lists the options.

## 2. Plot

```bash
pybrawl-plot runs/alticrmo_run.h5 --shells 1 2
```

This reweights the samples to the Boltzmann distribution at each temperature. For every shell
in `--shells` (1 = nearest neighbours), it plots the specific heat C_V per atom with the
short-range order parameters α of every pair of elements on a second axis. All the figures
share the same α axis. They are written to `runs/alticrmo_run_figures/asro_shell<n>.svg` and
`.pdf`. The command also prints the temperatures of the C_V peaks:

```
C_V peaks at T = 356 K, 770 K, 1589 K
```

α is 0 for a random alloy, negative for pairs found more often than at random, and positive
for pairs found less often. Options, with their defaults:

| option | meaning | default |
|---|---|---|
| `--shells N ...` | shells to plot, one figure each | `1` |
| `--out DIR` | folder for the figures | `<database name>_figures` beside the database |
| `--t-min K`, `--t-max K` | temperature range, kelvin | the run's `T_min`, `T_max` |
| `--n-temperatures N` | temperatures on the grid | `300` |
| `--latex` | render the text with LaTeX (needs a LaTeX installation) | off |
| `--figsize W H` | figure size, inches | `8 5` |
| `--fontsize N` | base font size, points | `15` |

## 3. Your own run

Copy `runs/example_alticrmo.toml`, then change the alloy, the lattice size and the output
name. Every key is required, and unknown keys are an error, so a typo can't go unnoticed.
Paths are relative to the run file.

| table | key | meaning |
|---|---|---|
| `[run]` | `alloy` | the alloy file |
| | `lengths` | unit cells per side, three whole numbers |
| | `seed` | seed of the random number generator |
| | `output` | the HDF5 file to write |
| `[annealing]` | `T_max`, `T_min` | hottest and coldest temperature, kelvin |
| | `n_temperatures` | temperatures, geometrically spaced from `T_max` to `T_min` |
| | `n_burn`, `n_samples` | sweeps per temperature, before and while sampling |
| `[wang_landau]` | `n_bins` | energy bins, including two spare below the lowest annealing energy |
| | `setup` | sweeps per walker |
| | `warm_up` | Metropolis sweeps at `T_max` before Wang-Landau |
| `[sampler]` | `n_burn` | sweeps before sampling |
| | `n_samples` | samples, one per sweep |
| | `configs_per_bin` | configurations kept per energy bin |

A sweep is one proposed move per atom. Atoms swap places, so the composition stays fixed.

An alloy file (see `alloys/`) gives the elements, their composition, the lattice (`cubic`,
`bcc` or `fcc`), and one symmetric matrix of pair energies V in meV per bond for each
shell, starting from shell 1:

```toml
[alloy]
name        = "Copper Zinc"
elements    = ["Cu", "Zn"]
composition = [0.5, 0.5]
lattice     = "bcc"

[interactions]
units = "meV"

[[interactions.shells]]
shell = 1
V = [[ 25.1, -25.1],
     [-25.1,  25.1]]
```

## 4. Reading a run in Python

```python
from pybrawl import database

run = database.load_wang_landau(path="runs/alticrmo_run.h5")
print(database.describe(path="runs/alticrmo_run.h5"))
```

`run` holds everything saved: ln g on the energy bins, every sample (`run["samples"]`, also
as plain arrays in `run["sample_arrays"]`), the configurations kept per bin, the settings,
and the alloy. Energies are totals over all atoms in meV, not per atom. `example_alticrmo.ipynb`
does this step by step: it plots ln g, the flat histogram, configurations spread over energy,
and the specific heat with the short-range order.
