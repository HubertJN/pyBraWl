# pyBraWl

[![Tests](https://github.com/HubertJN/pyBraWl/actions/workflows/tests.yml/badge.svg)](https://github.com/HubertJN/pyBraWl/actions/workflows/tests.yml)
[![License: LGPL v3+](https://img.shields.io/badge/License-LGPLv3+-yellow.svg)](https://www.gnu.org/licenses/lgpl-3.0)

`pyBraWl` — a Python package for Wang-Landau sampling of lattice alloys with a Bragg-Williams pair interaction Hamiltonian. It also implements Metropolis Monte Carlo and simulated annealing, which prepare configurations and find the energy range for Wang-Landau sampling. `pyBraWl` is a successor to the Fortran package [BraWl](https://github.com/ChrisWoodgate/BraWl).

> **Version 0.1.** The interface may still change between versions.

## Background

The Bragg-Williams Hamiltonian is an on-lattice Ising-like Hamiltonian describing the internal energy of a general substitutional alloy. The configuration of the alloy is specified by the *site occupation numbers*, $\{\xi_{i\alpha}\}$, where $\xi_{i\alpha}=1$ if site $i$ is occupied by an atom of species $\alpha$, and $\xi_{i\alpha}=0$ otherwise. (These can be thought of as a little like the 'spins' of the Ising model.) Each lattice site must be constrained to have one (and only one) atom sitting on it, expressed as

$$\sum_\alpha \xi_{i\alpha}=1$$

for all lattice sites $i$. The overall concentration of a chemical species, $c_\alpha$ is given by

$$c_\alpha = \frac{1}{N} \sum_i \xi_{i\alpha},$$

where $N$ is the total number of lattice sites in the system. The energy associated with an atom of species $\alpha$ on site $i$ interacting with an atom of species $\alpha'$ on site $j$, referred to as an atom-atom *effective pair interaction* is denoted $V_{i\alpha; j\alpha'}$. The Bragg-Williams Hamiltonian is then written

$$H(\{\xi_{i\alpha}\}) = \frac{1}{2}\sum_{i \alpha; j\alpha'} V_{i\alpha; j\alpha'} \xi_{i \alpha} \xi_{j \alpha'},$$

where the factor of $\frac{1}{2}$ accounts for double-counting.

In practice, it is assumed that interactions are isotropic (direction-independent) and homogeneous (translationally invariant). Moreover, it is assumed that interactions have some finite range (a 'cutoff' radius), beyond which they are set to zero. The Hamiltonian is therefore re-written as

$$H(\{\xi_{i\alpha}\}) = \frac{1}{2}\sum_{i} \sum_{n} \left(\sum_{j \in n(i)} \sum_{\alpha \alpha'} V_{\alpha \alpha'}^{(n)} \xi_{i \alpha} \xi_{j \alpha'} \right),$$

where $n(i)$ denotes the set of lattice sites which are $n$ th nearest-neighbours to site $i$, and $V_{\alpha \alpha'}^{(n)}$ denotes the interaction between species $\alpha$ and $\alpha'$ on coordination shell $n$. This is the description with which BraWl works internally.

## Features

- Simple cubic, bcc, fcc and hcp lattices with any number of coordination shells, hcp with any axial ratio, and a nearest-neighbour square lattice in 2D.
- Alloys with any number of species, defined in TOML files.
- Atom swaps (any pair, or nearest neighbours) at fixed composition, or single-site species changes (flips).
- Sampling algorithms:
  - **Metropolis Monte Carlo** and **simulated annealing**.
  - **Wang-Landau sampling** of the density of states, $g(E)$, with the $1/t$ schedule. Several walkers can share one estimate in parallel threads, and the counts of moves proposed between energy bins (the transition matrix) are used to refine it.
  - **Flat-histogram sampling** with $g(E)$ fixed, which gives the energy, specific heat or any other observable at any temperature in the sampled range by reweighting.
- Warren-Cowley short-range order parameters.
- Runs saved to a single HDF5 file, and configurations exported as extended XYZ.

## Dependencies

`pyBraWl` requires Python 3.11 or later. The following packages are installed automatically by `pip`:
- `numpy`
- `numba`
- `pandas`
- `tqdm`
- `h5py`
- `matplotlib`

There are two optional sets of dependencies:
- `notebooks`: what the tutorial notebook needs to run in Jupyter.
- `dev`: `pytest` and `ruff`, for testing and linting.

## Installation

It is recommended to install `pyBraWl` within a virtual environment:
```bash
git clone https://github.com/HubertJN/pyBraWl.git
cd pyBraWl
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```
To include the optional dependencies, replace the last command with
```bash
pip install -e ".[notebooks,dev]"
```

## Running the code

Installing the package provides three commands, available whenever the virtual environment is active. Run from the `tutorial` directory, this example simulates the AlTiCrMo high-entropy alloy:
```bash
cd tutorial
pybrawl-run runs/example_alticrmo.toml --n-proc 8
pybrawl-plot runs/alticrmo_run.h5 --shells 1 2
pybrawl-configs runs/alticrmo_run.h5 --lattice-constant 3.1
```

- `pybrawl-run` anneals the alloy, estimates the density of states by Wang-Landau sampling, samples with it fixed, and saves the run to an HDF5 file. `--n-proc` sets the number of Wang-Landau walkers, one core each, and can't exceed the number of cores available. An existing output file is only replaced if `--force` is given.
- `pybrawl-plot` plots the specific heat and the Warren-Cowley short-range order parameters against temperature, with one figure per coordination shell (SVG and PDF).
- `pybrawl-configs` writes configurations spread evenly over the energy range to an extended XYZ file, with a CSV table of their energies and most likely temperatures. The lattice constant is in ångström.

Use the `--help` option of each command to list its options.

### Input files

A simulation is defined by two TOML files:
- A **run file**, containing the system size, random seed, output file and the settings of each stage, _e.g._ [`tutorial/runs/example_alticrmo.toml`](tutorial/runs/example_alticrmo.toml). It is the argument to `pybrawl-run`.
- An **alloy file**, containing the elements, composition, lattice and pair interactions, _e.g._ [`tutorial/alloys/example_alticrmo.toml`](tutorial/alloys/example_alticrmo.toml). The run file gives the path to it.

Both formats are described in full in the [tutorial](tutorial/README.md).

## Using the library

The commands cover 3D lattices with swaps of any pair of atoms. Everything else is available from Python: see [`tutorial/example_cuzn.py`](tutorial/example_cuzn.py) for a short, commented example.

## Examples

The `tutorial` directory contains:
- [`README.md`](tutorial/README.md): a full run from the command line, with every setting explained.
- [`example_alticrmo.ipynb`](tutorial/example_alticrmo.ipynb): the same run from a notebook, with the results analysed in Python.
- [`example_cuzn.py`](tutorial/example_cuzn.py): a short example of using the library from Python, calculating the specific heat of CuZn.
- `alloys/`: example alloy files. As well as AlTiCrMo and CuZn, there are 2D and 3D Ising models.
- `runs/`: the example run file.

## Tests

The `tests` directory contains tests which verify the code's core functionality, including checks of the sampling algorithms against exact enumeration of small systems. With the `dev` dependencies installed, run them from the main directory using
```bash
pytest
```
The slower tests are skipped by default, and can be run using `pytest -m slow`. All of the tests are run automatically using GitHub Actions. You can find full details in `.github/workflows/`.

## Citations

There is not yet an article on `pyBraWl` itself. If you use it in your research, please cite this repository and the article on its predecessor, `BraWl`:
* H. J. Naguszewski, L. B. Partay, D. Quigley, C. D. Woodgate, [Journal of Open Source Software **10**, 8346 (2025).](https://doi.org/10.21105/joss.08346)

The methods implemented are described in:
* Wang-Landau sampling: F. Wang, D. P. Landau, [Physical Review Letters **86**, 2050 (2001).](https://doi.org/10.1103/PhysRevLett.86.2050)
* The $1/t$ schedule: R. E. Belardinelli, V. D. Pereyra, [Journal of Chemical Physics **127**, 184105 (2007).](https://doi.org/10.1063/1.2803061)
* Density of states from the transition matrix: M. K. Fenwick, [Journal of Chemical Physics **125**, 144905 (2006).](https://doi.org/10.1063/1.2358345)
* Short-range order parameters: J. M. Cowley, [Physical Review **77**, 669 (1950).](https://doi.org/10.1103/PhysRev.77.669)

## Authors

- Hubert J. Naguszewski ([@HubertJN](https://github.com/HubertJN), University of Warwick)

## Contributing

Contributions are welcome via pull requests. Please check that `pytest` and `ruff check .` both pass, and write docstrings in NumPy style.

## License

This software is released under the GNU Lesser General Public License, version 3 or later. See the files `COPYING.LESSER` and `COPYING` for details.

## Questions and feedback

Please [open an issue](https://github.com/HubertJN/pyBraWl/issues) if you have any questions, comments, or feedback.
