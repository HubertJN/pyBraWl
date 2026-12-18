# pyBraWl tutorial

This tutorial presents a full simulation from the command line, using the equiatomic high-entropy bcc alloy AlTiCrMo as an example. The pair interactions for this alloy extend up to six shells. It orders on cooling in two steps, the first near 1600 K and the second near 400 K. These temperatures are qualitative rather than quantitative descriptions of the ordering of AlTiCrMo, and should be treated with appropriate caution.

The `tutorial` directory contains:
- [`example_alticrmo.ipynb`](example_alticrmo.ipynb): the same simulation from a notebook, with the results analysed in Python.
- [`example_cuzn.py`](example_cuzn.py): a short example of using the library from Python, calculating the specific heat of CuZn.
- `alloys/`: example alloy files.
- `runs/`: the example run file.

Before starting, install `pyBraWl` by following the instructions in the [main README](../README.md#installation). This provides the commands `pybrawl-run`, `pybrawl-plot` and `pybrawl-configs`, which are available whenever the virtual environment is active. All of the commands below should be run from the `tutorial` directory.

## 1. Running the simulation

The simulation is run using the command
```bash
pybrawl-run runs/example_alticrmo.toml --n-proc 8
```
which takes under a minute on 8 cores. It performs the following steps, in order:

1. **Simulated annealing** of a random configuration from `T_max` down to `T_min`. The lowest energy found, and the spread of energies at `T_max`, set the energy range for Wang-Landau sampling.
2. **Wang-Landau sampling** of the density of states, $g(E)$, over that range. The `--n-proc` walkers share one estimate, with each running on its own core.
3. **Flat-histogram sampling** with $g(E)$ fixed. The energy and the Warren-Cowley short-range order parameters are recorded at every sample, and a few configurations are kept in each energy bin.
4. **Saving** the whole run to a single HDF5 file, `runs/alticrmo_run.h5`, as specified by `output` in the run file.

As it runs, the command prints the details of the lattice, the energy range and bins, the number of bins visited by Wang-Landau sampling, the total number of sweeps, and a summary of the saved file.

The command has two options:
- `--n-proc N` sets the number of Wang-Landau walkers, one core each (default 1). This can't exceed the number of cores available. The result depends on the number of walkers as well as the run file, so both must be the same to reproduce a run.
- `--force` replaces the output file if it already exists. Without it, the command stops before simulating, so existing results are never overwritten by accident.

## 2. Plotting the results

The specific heat and short-range order are plotted using the command
```bash
pybrawl-plot runs/alticrmo_run.h5 --shells 1 2
```
This reweights the samples to the Boltzmann distribution at each temperature. For each coordination shell given by `--shells` (1 = nearest neighbours), it plots the specific heat per atom, $C_V$, with the short-range order parameters, $\alpha$, of every pair of elements on a second axis. All of the figures share the same $\alpha$ axis. The parameters are zero for a random alloy, negative for pairs found more often than at random, and positive for pairs found less often.

The figures are written to `runs/alticrmo_run_figures/` as `asro_shell<n>.svg` and `asro_shell<n>.pdf`. The command also prints the temperatures of the peaks in the specific heat:
```
C_V peaks at T = 336 K, 839 K, 1589 K
```

The available options are:

| Option | Meaning | Default |
|---|---|---|
| `--shells N ...` | Coordination shells to plot, one figure each | `1` |
| `--out DIR` | Directory for the figures | `<database name>_figures` beside the database |
| `--t-min K`, `--t-max K` | Temperature range, in kelvin | `T_min` and `T_max` of the run |
| `--n-temperatures N` | Number of temperatures | `300` |
| `--latex` | Render the text using LaTeX (requires a LaTeX installation) | Off |
| `--figsize W H` | Figure size, in inches | `8 5` |
| `--fontsize N` | Base font size, in points | `15` |

## 3. Exporting configurations

Configurations are exported for use with other packages using the command
```bash
pybrawl-configs runs/alticrmo_run.h5 --lattice-constant 3.1
```
From the configurations kept in each energy bin, this selects 50 spread evenly over the energy range. They are written to a single extended XYZ file, `runs/alticrmo_run_configs.xyz`, with one frame per configuration sorted by energy. The file can be viewed using, _e.g._, OVITO or ASE.

Positions and the simulation box are in ångström, and are scaled by the lattice constant $a$, `--lattice-constant`. This option is required, as the lattice constant is not specified in the alloy file. The value of 3.1 Å used here is an estimate for bcc AlTiCrMo.

The command also prints a table with one row per configuration, and writes it to `runs/alticrmo_run_configs.csv`. Two of its rows are:
```
 frame  bin  energy_meV  energy_per_atom_meV  T_most_likely_K
     1    8   -12352.65               -96.51           246.80
    30  154    -5326.85               -41.62          1601.03
```

The final column, `T_most_likely_K`, is the temperature at which the energy of the configuration, $E$, is most likely. This is the temperature, $T$, which maximises

$$P(E \mid T) = \frac{g(E)\,e^{-E/k_B T}}{Z(T)},$$

where $Z(T)$ is the partition function, and is the temperature at which the mean energy is equal to $E$. Near a peak in the specific heat the mean energy changes rapidly with temperature, so configurations with a wide range of energies have similar most likely temperatures. If the most likely temperature is outside the range `T_min` to `T_max`, where the run does not support reweighting, the value is left empty in the table and is NaN in the XYZ file.

The values in the table are also included in the comment line of each frame of the XYZ file.

The available options are:

| Option | Meaning | Default |
|---|---|---|
| `--lattice-constant A` | Lattice constant $a$, in ångström | Required |
| `--n N` | Number of configurations to write | `50` |
| `--out FILE` | The XYZ file. The table is written beside it, with the extension `.csv` | `<database name>_configs.xyz` beside the database |
| `--t-min K`, `--t-max K` | Temperature range for the most likely temperature, in kelvin | `T_min` and `T_max` of the run |
| `--n-temperatures N` | Number of temperatures | `1000` |

## 4. Input files

To run your own simulation, copy `runs/example_alticrmo.toml` and change the alloy, system size and output file.

### Run file

The run file contains the settings of each stage of the simulation. Every setting is required, and any unrecognised setting is reported as an error. Paths are relative to the run file.

| Table | Setting | Meaning |
|---|---|---|
| `[run]` | `alloy` | Path to the alloy file |
| | `lengths` | Number of unit cells along each side, as three whole numbers |
| | `seed` | Seed of the random number generator |
| | `output` | The HDF5 file to write |
| `[annealing]` | `T_max`, `T_min` | Highest and lowest temperatures, in kelvin |
| | `n_temperatures` | Number of temperatures, geometrically spaced from `T_max` to `T_min` |
| | `n_burn`, `n_samples` | Sweeps at each temperature, before and during sampling |
| `[wang_landau]` | `n_bins` | Number of energy bins, including two spare bins below the lowest annealing energy |
| | `setup` | Sweeps per walker |
| | `warm_up` | Metropolis sweeps at `T_max` before Wang-Landau sampling |
| `[sampler]` | `n_burn` | Sweeps before sampling |
| | `n_samples` | Number of samples, one per sweep |
| | `configs_per_bin` | Number of configurations to keep in each energy bin |

A sweep is one proposed move per atom. Each move swaps a pair of atoms, so the composition is fixed.

### Alloy file

The alloy file contains the elements, their composition, the lattice (`cubic`, `bcc`, `fcc` or `hcp`) and the pair interactions. For each coordination shell, starting from the nearest neighbours, the interactions are given as a symmetric matrix, $V$, in meV per bond. For example:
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

The `hcp` lattice is built from the primitive hexagonal cell, which has two sites, so `lengths = [4, 4, 4]` gives 128 atoms. Its axial ratio, $c/a$, is set by the optional `c_over_a` key of `[alloy]` and defaults to the ideal value, $\sqrt{8/3} \approx 1.633$. Shells are ordered by distance alone. At the ideal ratio the 12 nearest neighbours share one matrix. At any other ratio they split into two shells of six, those in the same basal plane and those in the adjacent planes, with the closer set first: the adjacent planes below the ideal ratio and the basal plane above it. `pybrawl-run` prints the distance and coordination number of every shell, which shows the order in use. [`alloys/example_hcp_b19.toml`](alloys/example_hcp_b19.toml) is a two-shell example that orders into the B19 structure near 500 K.

Further examples can be found in the `alloys` directory.

## 5. Reading the results in Python

The results of a run can be read in Python using
```python
from pybrawl import database

run = database.load_wang_landau(path="runs/alticrmo_run.h5")
print(database.describe(path="runs/alticrmo_run.h5"))
```
Here, `run` is a dictionary containing everything in the HDF5 file: the density of states as $\ln g(E)$, every sample, the configurations kept in each energy bin, the settings and the alloy. The samples are in `run["samples"]`, and are also available as plain arrays in `run["sample_arrays"]`. Energies are totals over all atoms, in meV.

The notebook [`example_alticrmo.ipynb`](example_alticrmo.ipynb) demonstrates how to use these results to plot the density of states, the flat histogram, configurations spread over energy, and the specific heat with the short-range order parameters.
