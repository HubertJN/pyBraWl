# pyBraWl

> **Work in progress.** pyBraWl is a successor to
> [BraWl](https://github.com/ChrisWoodgate/BraWl), the Fortran package for lattice-based
> simulations of alloys with a Bragg-Williams Hamiltonian. It is under active development:
> features are incomplete and the interface may change.

Wang-Landau sampling of lattice alloys whose internal energy is a Bragg-Williams (pair
interaction) Hamiltonian, written in Python with numba kernels. Simulated annealing is
included for preparing configurations and estimating energy ranges.

The library started from the `latdyn` package in
[lattice-dynamics](https://github.com/HubertJN/lattice-dynamics), keeping its lattice,
alloy, Hamiltonian, Metropolis and Wang-Landau parts.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Layout

- `src/pybrawl/` - the library
- `alloys/` - example alloy definitions (TOML)
- `tests/` - pytest tests
