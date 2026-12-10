# pyBraWl

Wang-Landau sampling of lattice alloys whose internal energy is a Bragg-Williams (pair
interaction) Hamiltonian, written in Python with numba kernels. pyBraWl is a successor to
[BraWl](https://github.com/ChrisWoodgate/BraWl), the Fortran package for lattice-based
simulations of alloys with a Bragg-Williams Hamiltonian.

> **Version 0.1.** The interface may still change between versions.

## Features

- Simple cubic, bcc and fcc lattices (and a square lattice in 2D), with any number of
  neighbour shells, and alloys of any number of species defined in TOML files.
- Atom swaps (any pair, or nearest neighbours) at fixed composition, or spin flips.
- Metropolis trajectories and simulated annealing, to prepare configurations and find the
  energy range.
- Wang-Landau estimation of the density of states g(E) with the 1/t schedule, serial or
  with several walkers sharing one estimate in parallel threads.
- Transition-matrix estimation of g(E) from the counts of moves proposed between energy
  bins, fed back into Wang-Landau.
- A flat-histogram sampler with g(E) fixed, giving thermodynamics at any temperature by
  reweighting (energy, specific heat, any observable), and keeping configurations per
  energy bin to pick a set spread evenly over the energy range.
- Warren-Cowley short-range order parameters as an observable.

## Install

pyBraWl needs Python 3.11 or later.

```bash
git clone https://github.com/HubertJN/pyBraWl.git
cd pyBraWl
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[notebooks,dev]"
pytest
```

`notebooks` adds what the tutorial notebook needs (Jupyter), and `dev` adds
pytest and ruff.

## Quick start

```python
import numpy as np

from pybrawl import alloy, analysis, callers, hamiltonian, lattice, model, units

# Equiatomic CuZn on a 4 x 4 x 4 bcc supercell (128 atoms), atoms swapping places.
spec = alloy.load_alloy("tutorial/alloys/example_cuzn.toml")
shells = lattice.shell_neighbours_3d((4, 4, 4), n_shells=spec.n_shells, name=spec.lattice)
mdl = model.Model("swap", model.any_pair, spec.pair_matrices(), shells)
rng = np.random.default_rng(0)
species = spec.initial_species(mdl.n_sites, rng)
energy = hamiltonian.total_energy(species, shells.table, shells.shell_of_column, mdl.V)

# Anneal from 3000 K to 100 K to find the energy range.
betas = [units.beta_from_kelvin(T) for T in np.geomspace(3000, 100, 20)]
anneal = callers.annealing(species, energy, rng, mdl, betas, n_burn=200, n_samples=200)
n_bins = 100
e_min, e_max = anneal["energy"].min(), anneal["energy"].max()
bin_width = (e_max - e_min) / (n_bins - 1)
energy = hamiltonian.total_energy(species, shells.table, shells.shell_of_column, mdl.V)

# Density of states with 4 parallel walkers, then flat-histogram samples with ln g fixed,
# keeping 2 configurations per energy bin.
ln_g, _, _, walkers = callers.wang_landau(
    [(species, energy)] * 4, rng, mdl, e_min, bin_width, n_bins, log_f_fin=1e-4
)
start, start_energy = walkers[0]
samples, configs, config_energy = callers.wang_landau_sampler(
    start, start_energy, rng, mdl, e_min, bin_width, n_bins, ln_g=ln_g, n_samples=20_000,
    configs_per_bin=2
)

# Specific heat at 1000 K, reweighting the samples to the Boltzmann distribution.
beta = units.beta_from_kelvin(1000)
log_w = -beta * samples["energy"] + samples["ln_g"]
w = np.exp(log_w - log_w.max())
mean = np.average(samples["energy"], weights=w)
c = beta**2 * np.average((samples["energy"] - mean) ** 2, weights=w) / mdl.n_sites
print(f"C / (N k_B) at 1000 K: {c:.2f}")

# 50 configurations spread evenly over the energy range.
idx = analysis.spread_over_energy(config_energy, 50)
chosen = configs.reshape(-1, mdl.n_sites)[idx]
```

`tutorial/example_alticrmo.ipynb` goes through a full run on the four-component
AlTiCrMo alloy: annealing, density of states, flat-histogram sampling, specific heat and
short-range order against temperature, and a set of configurations saved for DFT.

## Layout

- `src/pybrawl/` - the library; `src/pybrawl/__init__.py` lists its modules
- `tutorial/` - the tutorial: `alloys/` (example alloy definitions, TOML), `runs/` (run
  files for `pybrawl-run`) and `example_alticrmo.ipynb` (an example run)
- `tests/` - pytest tests, checking the samplers against exact enumeration of small
  systems

## Licence

pyBraWl is free software under the GNU Lesser General Public License, version 3 or later:
see `COPYING.LESSER` and `COPYING`.
