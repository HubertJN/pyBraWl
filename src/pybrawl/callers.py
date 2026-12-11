"""Run loops that call the sweeps in `pybrawl.sweeps` and collect their results.

metropolis           Metropolis trajectory at one beta, one sample per sweep
annealing            Metropolis down a ladder of betas, hottest first, one sample per sweep
wang_landau          density of states by Wang-Landau, with parallel walkers sharing ln g
                     and ln g reset from the transition matrix in the 1/t stage
ln_g_from_transitions  ln g from counts of moves proposed between bins
wang_landau_sampler  flat-histogram trajectory with ln g fixed, one sample per sweep

The trajectories are DataFrames with an `energy` column and one column per entry of
`observables`, a dict of name -> function(species) -> number evaluated at each sample.
"""

import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from pybrawl import sweeps


def _sample_columns(n_samples, observables):
    """Return an empty energy array and an empty list per observable.

    Lists let pandas keep each observable's own type, such as int for a magnetisation.
    """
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
    """Return a Metropolis trajectory at `beta`, one sample per sweep after `n_burn` sweeps.

    `species` is changed in place.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Starting configuration, species index per site; changed in place.
    energy : float
        Energy of `species`, meV, total over all sites.
    rng : numpy.random.Generator
        Source of random numbers.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change.
    beta : float
        Inverse temperature, 1/meV.
    n_burn : int
        Sweeps run before sampling.
    n_samples : int
        Samples to record, one per sweep.
    observables : dict or None, default None
        Name -> callable(species) -> number, evaluated at each sample.
    progress : bool, default True
        Show a tqdm progress bar.

    Returns
    -------
    pandas.DataFrame
        One row per sample: `energy` (meV, total over all sites) and one column per
        observable.
    """
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        energy, _ = sweeps.metropolis(species, beta, energy, rng, model)
        if i >= n_burn:
            _record(columns, i - n_burn, energy, species, observables)

    return pd.DataFrame(columns)


def annealing(species, energy, rng, model, beta_r, n_burn, n_samples, observables=None,
              progress=True):
    """Return a Metropolis trajectory down `beta_r`, hottest first.

    The configuration carries from one beta to the next. Each beta gets `n_burn` sweeps,
    then `n_samples` samples. `species` is changed in place.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Starting configuration, species index per site; changed in place.
    energy : float
        Energy of `species`, meV, total over all sites.
    rng : numpy.random.Generator
        Source of random numbers.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change.
    beta_r : (n_T,) ndarray
        Inverse temperatures, 1/meV, in any order; run from smallest to largest.
    n_burn : int
        Sweeps run at each beta before sampling.
    n_samples : int
        Samples to record at each beta, one per sweep.
    observables : dict or None, default None
        Name -> callable(species) -> number, evaluated at each sample.
    progress : bool, default True
        Show a tqdm progress bar.

    Returns
    -------
    pandas.DataFrame
        One row per sample: `energy` (meV, total over all sites), one column per
        observable, and `rung`, the index into `beta_r` of the sample's beta.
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


def wang_landau(starts, rng, model, e_min, bin_width, n_bins, log_f0=1.0, log_f_fin=1e-5,
                sync_every=100, max_sweeps=10**8, n_threads=None, progress=True):
    """Estimate ln g(E) by Wang-Landau, with walkers sharing ln g in parallel threads.

    One walker is the serial case. The result depends only on the seed, not on
    `n_threads`. Stops once log f reaches `log_f_fin` or after `max_sweeps` per walker.

    Parameters
    ----------
    starts : list of tuple
        One (species, energy) per walker: (n_sites,) ndarray of int8 and its energy, meV,
        total over all sites. The arrays are copied, not changed.
    rng : numpy.random.Generator
        Spawns one generator per walker.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change.
    e_min, bin_width : float
        Centre of bin 0 and bin width, meV; bin b is centred on e_min + b * bin_width.
    n_bins : int
        Number of energy bins.
    log_f0 : float, default 1.0
        Starting ln f, dimensionless.
    log_f_fin : float, default 1e-5
        ln f at which to stop.
    sync_every : int, default 100
        Sweeps per walker between merges of ln g.
    max_sweeps : int, default 10**8
        Most sweeps per walker.
    n_threads : int or None, default None
        Threads to run walkers in; None for min(n_walkers, CPU count).
    progress : bool, default True
        Show a tqdm progress bar.

    Returns
    -------
    ln_g : (n_bins,) ndarray
        ln g per bin, smallest entry 0 and -inf where never visited.
    sweeps : ndarray of int
        Sweeps per walker at each halving of log f and at the end.
    log_f : ndarray of float
        ln f after each halving and at the end, matching `sweeps`.
    walkers : list of tuple
        Each walker's final (species, energy).

    Warns
    -----
    UserWarning
        If `max_sweeps` is reached with log f above `log_f_fin` before the 1/t stage.

    Notes
    -----
    Walkers run `sync_every` sweeps on copies of ln g, then merge in walker order. log f
    halves once every known bin has been revisited, until it falls below N_E / t, then
    follows N_E / t (N_E bins visited, t moves proposed over all walkers). In that stage,
    and once at the end, ln g is reset from the counts of proposed moves
    (`ln_g_from_transitions`).

    References
    ----------
    .. [1] Wang and Landau, Phys. Rev. Lett. 86, 2050 (2001).
    .. [2] Belardinelli and Pereyra, J. Chem. Phys. 127, 184105 (2007) (1/t).
    """
    walkers = [(species.copy(), energy) for species, energy in starts]
    rngs = rng.spawn(len(walkers))
    n_moves_per_sweep = len(walkers) * model.n_sites
    if n_threads is None:
        n_threads = min(len(walkers), os.cpu_count() or 1)

    ln_g = np.full(n_bins, -np.inf)
    counts = np.zeros([len(walkers), n_bins, n_bins], dtype=np.int64)
    hist = np.zeros(n_bins, dtype=np.int64)
    seen = np.zeros(n_bins, dtype=bool)
    log_f = log_f0
    n_moves = 0
    in_one_over_t = False

    def run_walker(w, n):
        """Run walker w for n sweeps on a copy of ln g; return (energy, ln g, histogram)."""
        species, energy = walkers[w]
        local_ln_g = ln_g.copy()
        local_hist = np.zeros(n_bins, dtype=np.int64)
        energy, _ = sweeps.wang_landau(
            species, energy, rngs[w], model, local_ln_g, counts[w], local_hist, log_f, e_min,
            bin_width, n_sweeps=n
        )
        return energy, local_ln_g, local_hist

    halving_sweeps, halving_log_f = [], []
    n_sweeps = 0
    with (ThreadPoolExecutor(max_workers=n_threads) as pool,
          tqdm(total=max_sweeps, disable=not progress, postfix={"log_f": log_f}) as bar):
        while log_f > log_f_fin and n_sweeps < max_sweeps:
            n = min(sync_every, max_sweeps - n_sweeps)
            results = list(pool.map(run_walker, range(len(walkers)), [n] * len(walkers)))

            # Merge in walker order, so the sum does not depend on which thread ran what.
            round_hist = np.zeros(n_bins, dtype=np.int64)
            for w, (energy, local_ln_g, local_hist) in enumerate(results):
                walkers[w] = (walkers[w][0], energy)
                first = (local_ln_g > -np.inf) & (ln_g == -np.inf)
                ln_g[first] = local_ln_g[first] - log_f * local_hist[first]
                round_hist += local_hist
            ln_g += log_f * round_hist
            hist += round_hist
            n_sweeps += n
            n_moves += n * n_moves_per_sweep
            if in_one_over_t:
                tm = ln_g_from_transitions(counts.sum(axis=0))
                placed = np.isfinite(tm) & np.isfinite(ln_g)
                ln_g[placed] = tm[placed] - tm[placed].mean() + ln_g[placed].mean()
            bar.update(n)

            if in_one_over_t:
                seen |= hist > 0
                log_f = seen.sum() / n_moves
                bar.set_postfix(log_f=log_f, refresh=False)
            else:
                # Ready once every bin known at the previous round has been visited since
                # the last halving; then add the bins found since.
                ready = seen.any() and hist[seen].min() > 0
                seen |= hist > 0
                if ready:
                    hist[:] = 0
                    log_f /= 2.0
                    if log_f < seen.sum() / n_moves:
                        in_one_over_t = True
                        log_f = seen.sum() / n_moves
                    halving_sweeps.append(n_sweeps)
                    halving_log_f.append(log_f)
                    bar.set_postfix(log_f=log_f, refresh=False)

    if log_f > log_f_fin and not in_one_over_t:
        warnings.warn(f"stopped after {max_sweeps} sweeps with log f = {log_f}, above "
                      f"log_f_fin = {log_f_fin}", stacklevel=2)
    if not halving_sweeps or halving_sweeps[-1] != n_sweeps:
        halving_sweeps.append(n_sweeps)
        halving_log_f.append(log_f)

    tm = ln_g_from_transitions(counts.sum(axis=0))
    placed = np.isfinite(tm) & np.isfinite(ln_g)
    ln_g[placed] = tm[placed] - tm[placed].mean() + ln_g[placed].mean()
    seen |= hist > 0
    ln_g[seen] -= ln_g[seen].min()
    ln_g[~seen] = -np.inf
    return ln_g, np.array(halving_sweeps), np.array(halving_log_f), walkers


def ln_g_from_transitions(counts):
    """Estimate ln g from `counts[b, b']` of moves proposed from bin b to bin b'.

    Weighted least squares on the pairs of bins with moves proposed both ways.

    Parameters
    ----------
    counts : (n_bins, n_bins) ndarray of int64
        Counts of moves proposed from bin b to bin b'.

    Returns
    -------
    (n_bins,) ndarray
        ln g with smallest entry 0, and -inf on bins not linked to the busiest one.

    References
    ----------
    .. [1] Fenwick, J. Chem. Phys. 125, 144905 (2006).
    """
    C = counts.astype(float)
    n_bins = len(C)
    R = C.sum(axis=1)
    both = (C > 0) & (C.T > 0)
    np.fill_diagonal(both, False)

    linked = np.zeros(n_bins, dtype=bool)
    linked[np.argmax(R)] = True
    frontier = linked.copy()
    while frontier.any():
        frontier = both[frontier].any(axis=0) & ~linked
        linked |= frontier
    idx = np.nonzero(linked)[0]
    n = len(idx)

    ln_g = np.full(n_bins, -np.inf)
    if n == 1:
        ln_g[idx] = 0.0
        return ln_g

    # Each pair once, from the full matrix: a pair with one bin linked has both linked.
    # Indexing pairs rather than copying the linked block of C saves most of the time.
    i, j = np.nonzero(np.triu(both, k=1) & linked[:, None])
    r = np.log(C[i, j]) - np.log(C[j, i]) - np.log(R[i]) + np.log(R[j])
    w = 1 / (1 / C[i, j] + 1 / C[j, i])
    position = np.cumsum(linked) - 1    # of each linked bin within idx
    i, j = position[i], position[j]

    W = np.zeros((n, n))
    W[i, j] = w
    W[j, i] = w                             # symmetric
    L = np.diag(W.sum(axis=1)) - W          # = Aᵀ W A
    s = np.zeros(n)
    np.add.at(s, i, -w * r)                 # = Aᵀ W r
    np.add.at(s, j, w * r)

    x = np.zeros(n)
    x[1:] = np.linalg.solve(L[1:, 1:], s[1:])
    ln_g[idx] = x - x.min()
    return ln_g


def wang_landau_sampler(species, energy, rng, model, e_min, bin_width, n_bins, ln_g,
                        n_burn=1000, n_samples=10000, observables=None, configs_per_bin=0,
                        progress=True):
    """Return a flat-histogram trajectory with `ln_g` fixed, one sample per sweep.

    Samples have probability proportional to 1 / g(E), so a Boltzmann average at beta
    weights them by exp(-beta E + ln_g), ln_g being their `ln_g` column. Bins with
    ln_g = -inf are never entered. `species` is changed in place.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Starting configuration, species index per site; changed in place.
    energy : float
        Energy of `species`, meV, total over all sites.
    rng : numpy.random.Generator
        Source of random numbers.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change.
    e_min, bin_width : float
        Centre of bin 0 and bin width, meV; bin b is centred on e_min + b * bin_width.
    n_bins : int
        Number of energy bins.
    ln_g : (n_bins,) ndarray
        ln g per bin from `wang_landau`, dimensionless; -inf where never visited.
    n_burn : int, default 1000
        Sweeps run before sampling.
    n_samples : int, default 10000
        Samples to record, one per sweep.
    observables : dict or None, default None
        Name -> callable(species) -> number, evaluated at each sample.
    configs_per_bin : int, default 0
        Configurations m to keep per bin by reservoir sampling; 0 keeps none.
    progress : bool, default True
        Show a tqdm progress bar.

    Returns
    -------
    samples : pandas.DataFrame
        One row per sample: `energy` (meV, total over all sites), one column per
        observable, and `ln_g`, ln g of the sample's bin. Returned alone when
        `configs_per_bin` is 0.
    configs : (n_bins, m, n_sites) ndarray of int8
        Kept configurations per bin; returned only when `configs_per_bin` = m > 0.
    config_energy : (n_bins, m) ndarray
        Their energies, meV, total over all sites; NaN for empty slots. Returned only when
        `configs_per_bin` = m > 0.

    Raises
    ------
    ValueError
        If `configs_per_bin` is negative.
    """
    # A move into a bin with ln_g = +inf has acceptance exp(-inf) = 0: unvisited bins
    # stay unvisited. With -inf the walker would enter them and never leave.
    fixed_ln_g = np.where(np.isfinite(ln_g), ln_g, np.inf)
    hist = np.zeros(n_bins, dtype=np.int64)
    observables = observables or {}
    columns = _sample_columns(n_samples, observables)
    if configs_per_bin < 0:
        raise ValueError(f"configs_per_bin must be at least 0, got {configs_per_bin}")
    if configs_per_bin:
        # A separate stream, so keeping configurations does not change the trajectory.
        config_rng = rng.spawn(1)[0]
        configs = np.zeros((n_bins, configs_per_bin, species.shape[0]), dtype=species.dtype)
        config_energy = np.full((n_bins, configs_per_bin), np.nan)
        in_bin = np.zeros(n_bins, dtype=np.int64)

    for i in tqdm(range(n_burn + n_samples), disable=not progress):
        energy, _ = sweeps.flat_histogram(
            species, energy, rng, model, fixed_ln_g, hist, 0.0, e_min, bin_width
        )
        if i >= n_burn:
            _record(columns, i - n_burn, energy, species, observables)
            if configs_per_bin:
                # Reservoir sampling: the k-th sample in a bin replaces a random one of the
                # m kept with probability m / k, so each is kept with equal probability.
                b = int(np.floor((energy - e_min) / bin_width + 0.5))
                in_bin[b] += 1
                if in_bin[b] <= configs_per_bin:
                    j = in_bin[b] - 1
                else:
                    j = config_rng.integers(in_bin[b])
                if j < configs_per_bin:
                    configs[b, j] = species
                    config_energy[b, j] = energy

    bins = np.floor((columns["energy"] - e_min) / bin_width + 0.5).astype(np.int64)
    samples = pd.DataFrame(columns | {"ln_g": ln_g[bins]})
    if configs_per_bin:
        return samples, configs, config_energy
    return samples
