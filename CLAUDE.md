# pyBraWl

Instructions for Claude working in this repo. `pybrawl` is a fixed-lattice Monte Carlo library built around Wang-Landau sampling of alloys with a Bragg-Williams (pair interaction) Hamiltonian, with Metropolis and simulated annealing for preparation, on sc, fcc and bcc lattices. Alloys are defined in TOML files.

## Commands

Activate the venv first (`source .venv/bin/activate`). Setup from scratch:

- `python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`

Everyday:

- Tests: `pytest`, or one test with `pytest tests/test_sweeps.py -k name`
- Lint: `ruff check .` (line length 100)

## Architecture

- `src/pybrawl/`: the library (lattice geometry, alloy loading, numba energy and move kernels, Metropolis and Wang-Landau sweeps, run loops, analysis).
- `tutorial/`: `alloys/` (TOML alloy definitions), `runs/` (run files for `pybrawl-run`) and the tutorial notebook `example_alticrmo.ipynb`.
- `tests/`: covers `lattice` and the sweeps (Metropolis, annealing and Wang-Landau against exact enumeration).

## Conventions

- Plain functions and NumPy arrays. Existing classes are fine; ask before adding new ones.
- Numba `@njit` functions take only arrays, scalars and tuples, not arbitrary Python objects.
- Keep the module list in `src/pybrawl/__init__.py` in sync when modules are added or removed.
- Commit messages: short, past tense (e.g. "Adjusted docstring").
- Docstrings in NumPy style: a one-line summary, then Parameters/Returns (with shapes and units)
  and Raises for public functions; private helpers get the summary line only. Test docstrings
  stay one or two lines on what the test checks. Tolerances, measured errors and derivations go
  in comments, not docstrings.
- In tests as well as user centric parts, pass arguments by name in every call to pybrawl functions and test helpers
  (`callers.wang_landau(starts=..., rng=rng, model=mdl, ...)`).

## How to work with me

- Tests: before writing any test, describe it to me (what it checks, on which system, with what tolerance) and wait for my approval. Never add tests automatically, even alongside code I asked for.
- Keep code simple. Ask before adding abstractions or dependencies. Prefer a sibling function over generalising an existing one, unless I choose otherwise.
- Don't edit, rewrite or tidy files I haven't asked about.
- Use SKILLS.md as a knowledge repository and use it as a working "memory". Do not duplicate information from CLAUDE.md within this file.
