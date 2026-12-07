"""Run loops that call the sweeps in `pybrawl.sweeps` and collect their results.

metropolis           Metropolis trajectory at one beta, one sample per sweep
annealing            Metropolis down a ladder of betas, hottest first, one sample per sweep
wang_landau          density of states by Wang-Landau, halving log f to log_f_fin
wang_landau_sampler  flat-histogram trajectory with ln g fixed, one sample per sweep

The trajectories are DataFrames with an `energy` column and one column per entry of
`observables`, a dict of name -> function(species) -> number evaluated at each sample.
"""

import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from pybrawl import sweeps


def _sample_columns(n_samples, observables):
    """Return an empty energy array and an empty list per observable. Lists let pandas
    keep each observable's own type, such as int for a magnetisation."""
    columns = {"energy": np.empty(n_samples, dtype=float)}
    for name in observables:
        columns[name] = []
    return columns


def _record(columns, t, energy, species, observables):
    """Store sample t: the energy and every observable of `species`."""
    columns["energy"][t] = energy
    for name, fn in observables.items():
        columns[name].append(fn(species))


def metropolis(species, energy, rng, model, beta, n_burn, n_samples, observables=None,
               progress=True):
    """Return a Metropolis trajectory at `beta`, one sample per sweep after n_burn sweeps.
    `species` is changed in place."""
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        energy, _ = sweeps.metropolis(species, beta, energy, rng, model)
        if i >= n_burn:
            _record(columns, i - n_burn, energy, species, observables)

    return pd.DataFrame(columns)


def annealing(species, energy, rng, model, beta_r, n_burn, n_samples, observables=None,
              progress=True):
    """Return a simulated-annealing trajectory: Metropolis at each beta of `beta_r` in turn,
    hottest (smallest beta) first, carrying the configuration from one to the next.

    Each beta gets n_burn sweeps then n_samples samples, one per sweep. `rung` is the index
    into beta_r the sample was taken at. `species` is changed in place.
    """
    observables = observables or {}
    order = np.argsort(beta_r)
    columns = _sample_columns(len(order) * n_samples, observables)
    rung = np.empty(len(order) * n_samples, dtype=np.int64)

    t = 0
    for r in tqdm(order, disable=not progress):
        for i in range(n_burn + n_samples):
            energy, _ = sweeps.metropolis(species, beta_r[r], energy, rng, model)
            if i >= n_burn:
                _record(columns, t, energy, species, observables)
                rung[t] = r
                t += 1

    return pd.DataFrame(columns | {"rung": rung})


def wang_landau(species, energy, rng, model, e_min, bin_width, n_bins, log_f0=1.0,
                log_f_fin=1e-5, flat=0.8, check_every=100, max_sweeps=10**8, progress=True,
                one_over_t=False, all_visited=False):
    """Estimate ln g(E), the log density of states, by Wang-Landau.

    Returns (ln_g, sweeps, log_f): ln_g on bins centred on e_min + b * bin_width, and the
    sweep count and new log f at each halving and at the last sweep. Every `check_every`
    sweeps the histogram is tested for flatness over every bin visited so far (smallest
    count above `flat` times the mean); if flat it is reset and log f halves. Stops when
    log f falls below log_f_fin, or warns and stops after max_sweeps. ln_g is fixed up to a
    constant, shifted so its smallest entry is 0, and is -inf on bins never visited.
    `species` is changed in place.

    With `one_over_t`, once log f falls below N_E / t, where t is the number of moves so
    far and N_E the number of bins visited, it is set to N_E / t after every sweep and the
    histogram is no longer checked. The error then keeps falling instead of freezing, and
    the cost is fixed: N_E / log_f_fin moves, or max_sweeps without a warning.

    With `all_visited`, the check every `check_every` sweeps instead halves log f when every
    bin known at the previous check has been visited since the last halving (Belardinelli
    and Pereyra's rule); `flat` is then ignored. Bins found during an interval must be
    revisited after the next halving, so the first halving needs at least two checks.

    Wang and Landau, Phys. Rev. Lett. 86, 2050 (2001); 1/t: Belardinelli and Pereyra,
    J. Chem. Phys. 127, 184105 (2007).
    """
    ln_g = np.zeros(n_bins)
    hist = np.zeros(n_bins, dtype=np.int64)
    seen = np.zeros(n_bins, dtype=bool)
    log_f = log_f0
    n_moves = 0
    in_one_over_t = False

    halving_sweeps, halving_log_f = [], []
    n_sweeps = 0
    with tqdm(total=max_sweeps, disable=not progress, postfix={"log_f": log_f}) as bar:
        while log_f > log_f_fin and n_sweeps < max_sweeps:
            energy, _ = sweeps.wang_landau(
                species, energy, rng, model, ln_g, hist, log_f, e_min, bin_width
            )
            n_sweeps += 1
            n_moves += species.shape[0]
            bar.update()

            if in_one_over_t:
                seen |= hist > 0
                log_f = seen.sum() / n_moves
                if n_sweeps % check_every == 0:
                    bar.set_postfix(log_f=log_f)
            elif n_sweeps % check_every == 0:
                if all_visited:
                    ready = seen.any() and hist[seen].min() > 0
                    seen |= hist > 0
                else:
                    seen |= hist > 0
                    ready = hist[seen].min() > flat * hist[seen].mean()
                if ready:
                    hist[:] = 0
                    log_f /= 2.0
                    if one_over_t and log_f < seen.sum() / n_moves:
                        in_one_over_t = True
                        log_f = seen.sum() / n_moves
                    halving_sweeps.append(n_sweeps)
                    halving_log_f.append(log_f)
                    bar.set_postfix(log_f=log_f)

    if log_f > log_f_fin and not in_one_over_t:
        warnings.warn(f"stopped after {max_sweeps} sweeps with log f = {log_f}, above "
                      f"log_f_fin = {log_f_fin}", stacklevel=2)
    if not halving_sweeps or halving_sweeps[-1] != n_sweeps:
        halving_sweeps.append(n_sweeps)
        halving_log_f.append(log_f)

    seen |= hist > 0
    ln_g[seen] -= ln_g[seen].min()
    ln_g[~seen] = -np.inf
    return ln_g, np.array(halving_sweeps), np.array(halving_log_f)


def wang_landau_sampler(species, energy, rng, model, e_min, bin_width, n_bins, ln_g=None,
                        n_burn=1000, n_samples=10000, log_f_fin=1e-5, flat=0.8,
                        check_every=100, observables=None, progress=True):
    """Return a flat-histogram (multicanonical) trajectory, one sample per sweep.

    Wang-Landau sweeps with ln_g held fixed, so every energy is visited about equally
    often. If `ln_g` is None it is first estimated by `wang_landau` on a copy of `species`,
    with the same rng, log_f_fin, flat and check_every. Bins with ln_g = -inf are never
    entered. A configuration is sampled with probability proportional to 1 / g(E), so the
    `ln_g` column holds ln g at each sample's energy, and a Boltzmann average at any beta
    is the average weighted by exp(-beta E + ln_g). `species` is changed in place.
    """
    if ln_g is None:
        ln_g, _, _ = wang_landau(
            species.copy(), energy, rng, model, e_min, bin_width, n_bins,
            log_f_fin=log_f_fin, flat=flat, check_every=check_every, progress=progress
        )
    # A move into a bin with ln_g = +inf has acceptance exp(-inf) = 0: unvisited bins
    # stay unvisited. With -inf the walker would enter them and never leave.
    fixed_ln_g = np.where(np.isfinite(ln_g), ln_g, np.inf)
    hist = np.zeros(n_bins, dtype=np.int64)
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        energy, _ = sweeps.wang_landau(
            species, energy, rng, model, fixed_ln_g, hist, 0.0, e_min, bin_width
        )
        if i >= n_burn:
            _record(columns, i - n_burn, energy, species, observables)

    bins = np.floor((columns["energy"] - e_min) / bin_width + 0.5).astype(np.int64)
    return pd.DataFrame(columns | {"ln_g": ln_g[bins]})
