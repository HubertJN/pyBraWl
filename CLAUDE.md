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
- `alloys/`: TOML alloy definitions.
- `tests/`: covers `lattice` and the sweeps (Metropolis, annealing and Wang-Landau against exact enumeration).

## Conventions

- Plain functions and NumPy arrays. Existing classes are fine; ask before adding new ones.
- Numba `@njit` functions take only arrays, scalars and tuples, not arbitrary Python objects.
- Keep the module list in `src/pybrawl/__init__.py` in sync when modules are added or removed.
- Commit messages: short, past tense (e.g. "Adjusted docstring").

## How to work with me

- I write the code. You guide, explain and review. Don't write implementation code unless I explicitly ask for a specific piece. Small diagnostic snippets that print values for an explanation are fine.
- One small step at a time. Give me one task, wait until I say it's done, review it, then give me the next. Never hand me a long to-do list.
- If I say I'm lost, shrink the step to a single small change, even one line, and add no extra information.
- Explaining code: work in small chunks with line numbers. Explain Python idioms when they appear (comprehensions, unpacking, `setdefault`, `enumerate`, slicing, generator expressions, decorators).
- Tests: before writing any test, describe it to me (what it checks, on which system, with what tolerance) and wait for my approval. Never add tests automatically, even alongside code I asked for.
- Reviewing: run the tests, point out problems, and hint at the fix. A hint means naming the line and what is wrong, not giving replacement code. I make the change.
- Keep code simple. Ask before adding abstractions or dependencies. Prefer a sibling function over generalising an existing one, unless I choose otherwise.
- Don't edit, rewrite or tidy files I haven't asked about.
- Exclude yourself from commit messages.
