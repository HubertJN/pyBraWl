"""Run loops that call the sweeps in `pybrawl.sweeps` and collect their results.

metropolis           Metropolis trajectory at one beta, one sample per sweep
annealing            Metropolis down a ladder of betas, hottest first, one sample per sweep
wang_landau          density of states by Wang-Landau, halving log f to log_f_fin
wang_landau_parallel the same with several walkers sharing ln g, merged in rounds
wang_landau_tm       wang_landau with ln g reset from the transition matrix in the 1/t stage
wang_landau_tm_parallel  the same for wang_landau_parallel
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
                log_f_fin=1e-5, check_every=100, max_sweeps=10**8, progress=True):
    """Estimate ln g(E), the log density of states, by Wang-Landau.

    Returns (ln_g, sweeps, log_f): ln_g on bins centred on e_min + b * bin_width, and the
    sweep count and new log f at each halving and at the last sweep. ln_g is fixed up to a
    constant, shifted so its smallest entry is 0, and is -inf on bins never visited.
    `species` is changed in place.

    ln g starts at -inf everywhere. A bin entered for the first time starts from the ln g of
    the bin the walker came from (see `sweeps.wang_landau`), so new bins do not trap the
    walker.

    The schedule is Belardinelli and Pereyra's: Wang-Landau with the 1/t switch, and no
    flatness test. At first, every `check_every` sweeps, log f halves (and the histogram is
    reset) if every bin known at the previous check has been visited since the last
    halving. Bins found during an interval must be revisited after the next halving, so the
    first halving needs at least two checks. Once log f falls below N_E / t, where t is the
    number of moves so far and N_E the number of bins visited, it is set to N_E / t after
    every sweep and the histogram is no longer checked. The error then keeps falling instead
    of freezing, and the cost is fixed: the run stops when log f falls below log_f_fin,
    after N_E / log_f_fin moves, or at max_sweeps. It warns only if it reaches max_sweeps
    before the 1/t stage.

    Wang and Landau, Phys. Rev. Lett. 86, 2050 (2001); 1/t: Belardinelli and Pereyra,
    J. Chem. Phys. 127, 184105 (2007).
    """
    ln_g = np.full(n_bins, -np.inf)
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
                # Ready once every bin known at the previous check has been visited since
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


def wang_landau_parallel(starts, rng, model, e_min, bin_width, n_bins, log_f0=1.0,
                         log_f_fin=1e-5, check_every=100, sync_every=100, max_sweeps=10**8,
                         n_threads=None, progress=True):
    """Wang-Landau with several walkers sharing one ln g, run in parallel threads.

    `starts` holds one (species, energy) per walker (copied). Walkers run in rounds on
    copies of ln g; after each round their histograms are summed into the shared ln g.
    Rounds are check_every sweeps, then sync_every after the 1/t switch: short rounds
    while log f is large stop walkers overshooting a shared bin. The schedule is that of
    `wang_landau` on the combined statistics. Sweep counts are per walker. The result
    depends only on the seed, not on n_threads.

    A bin first entered during a round is filled inside the walker's copy (see
    `sweeps.wang_landau`). At the merge it takes the value the first walker, in walker
    order, filled it with, less that walker's increments; then every walker's increments
    are added as for any other bin.

    Returns (ln_g, sweeps, log_f, walkers), walkers being the final (species, energy).
    """
    walkers = [(species.copy(), energy) for species, energy in starts]
    rngs = rng.spawn(len(walkers))
    n_moves_per_sweep = len(walkers) * model.n_sites
    if n_threads is None:
        n_threads = min(len(walkers), os.cpu_count() or 1)

    ln_g = np.full(n_bins, -np.inf)
    hist = np.zeros(n_bins, dtype=np.int64)
    seen = np.zeros(n_bins, dtype=bool)
    log_f = log_f0
    n_moves = 0
    in_one_over_t = False

    def run_walker(w, n):
        """Run walker w for n sweeps on a copy of ln g; return (energy, its ln g, its
        histogram)."""
        species, energy = walkers[w]
        local_ln_g = ln_g.copy()
        local_hist = np.zeros(n_bins, dtype=np.int64)
        energy, _ = sweeps.wang_landau(
            species, energy, rngs[w], model, local_ln_g, local_hist, log_f, e_min,
            bin_width, n_sweeps=n
        )
        return energy, local_ln_g, local_hist

    halving_sweeps, halving_log_f = [], []
    n_sweeps = 0
    with (ThreadPoolExecutor(max_workers=n_threads) as pool,
          tqdm(total=max_sweeps, disable=not progress, postfix={"log_f": log_f}) as bar):
        while log_f > log_f_fin and n_sweeps < max_sweeps:
            n = min(sync_every if in_one_over_t else check_every, max_sweeps - n_sweeps)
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
            bar.update(n)

            if in_one_over_t:
                seen |= hist > 0
                log_f = seen.sum() / n_moves
                bar.set_postfix(log_f=log_f)
            else:
                # Ready once every bin known at the previous check has been visited since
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
    return ln_g, np.array(halving_sweeps), np.array(halving_log_f), walkers


def wang_landau_tm_parallel(starts, rng, model, e_min, bin_width, n_bins, log_f0=1.0,
                         log_f_fin=1e-5, check_every=100, sync_every=100, max_sweeps=10**8,
                         n_threads=None, progress=True):
    """`wang_landau_parallel`, also counting every proposed move between bins (summed over
    walkers). Once in the 1/t stage, after each round's merge, ln g on the bins the counts
    place is reset from `ln_g_from_transitions`, shifted to keep its mean there; other bins
    keep their Wang-Landau value. Before that, plain Wang-Landau explores the range. The
    same reset is done once more at the end, whichever stage the run stopped in.

    Returns (ln_g, sweeps, log_f, walkers), as `wang_landau_parallel`.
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
        """Run walker w for n sweeps on a copy of ln g; return (energy, its ln g, its
        histogram)."""
        species, energy = walkers[w]
        local_ln_g = ln_g.copy()
        local_hist = np.zeros(n_bins, dtype=np.int64)
        energy, _ = sweeps.wang_landau_tm(
            species, energy, rngs[w], model, local_ln_g, counts[w], local_hist, log_f, e_min,
            bin_width, n_sweeps=n
        )
        return energy, local_ln_g, local_hist

    halving_sweeps, halving_log_f = [], []
    n_sweeps = 0
    with (ThreadPoolExecutor(max_workers=n_threads) as pool,
          tqdm(total=max_sweeps, disable=not progress, postfix={"log_f": log_f}) as bar):
        while log_f > log_f_fin and n_sweeps < max_sweeps:
            n = min(sync_every if in_one_over_t else check_every, max_sweeps - n_sweeps)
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
                bar.set_postfix(log_f=log_f)
            else:
                # Ready once every bin known at the previous check has been visited since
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
                    bar.set_postfix(log_f=log_f)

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


def wang_landau_tm(species, energy, rng, model, e_min, bin_width, n_bins, log_f0=1.0,
                log_f_fin=1e-5, check_every=100, max_sweeps=10**8, progress=True):
    """`wang_landau`, also counting every proposed move between bins. Once in the 1/t stage,
    every check_every sweeps, ln g on the bins the counts place is reset from
    `ln_g_from_transitions`, shifted to keep its mean there; other bins keep their
    Wang-Landau value. Before that, plain Wang-Landau explores the range. The same reset is
    done once more at the end, whichever stage the run stopped in.

    Returns (ln_g, sweeps, log_f), as `wang_landau`.
    """
    ln_g = np.full(n_bins, -np.inf)
    counts = np.zeros([n_bins, n_bins], dtype=np.int64)
    hist = np.zeros(n_bins, dtype=np.int64)
    seen = np.zeros(n_bins, dtype=bool)
    log_f = log_f0
    n_moves = 0
    in_one_over_t = False

    halving_sweeps, halving_log_f = [], []
    n_sweeps = 0
    with tqdm(total=max_sweeps, disable=not progress, postfix={"log_f": log_f}) as bar:
        while log_f > log_f_fin and n_sweeps < max_sweeps:
            energy, _ = sweeps.wang_landau_tm(
                species, energy, rng, model, ln_g, counts, hist, log_f, e_min, bin_width
            )
            n_sweeps += 1
            n_moves += species.shape[0]
            if in_one_over_t and n_sweeps % check_every == 0:
                tm = ln_g_from_transitions(counts)
                placed = np.isfinite(tm) & np.isfinite(ln_g)
                ln_g[placed] = tm[placed] - tm[placed].mean() + ln_g[placed].mean()
            bar.update()

            if in_one_over_t:
                seen |= hist > 0
                log_f = seen.sum() / n_moves
                if n_sweeps % check_every == 0:
                    bar.set_postfix(log_f=log_f)
            elif n_sweeps % check_every == 0:
                # Ready once every bin known at the previous check has been visited since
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
                    bar.set_postfix(log_f=log_f)

    if log_f > log_f_fin and not in_one_over_t:
        warnings.warn(f"stopped after {max_sweeps} sweeps with log f = {log_f}, above "
                      f"log_f_fin = {log_f_fin}", stacklevel=2)
    if not halving_sweeps or halving_sweeps[-1] != n_sweeps:
        halving_sweeps.append(n_sweeps)
        halving_log_f.append(log_f)

    tm = ln_g_from_transitions(counts)
    placed = np.isfinite(tm) & np.isfinite(ln_g)
    ln_g[placed] = tm[placed] - tm[placed].mean() + ln_g[placed].mean()
    seen |= hist > 0
    ln_g[seen] -= ln_g[seen].min()
    ln_g[~seen] = -np.inf
    return ln_g, np.array(halving_sweeps), np.array(halving_log_f)


def ln_g_from_transitions(counts):
    """Estimate ln g from counts[b, b'] of moves proposed from bin b into bin b' (as
    `sweeps.wang_landau_tm` counts them).

    With symmetric proposals, each pair of bins with moves proposed both ways gives
    ln g(b') - ln g(b) = ln C[b, b'] - ln C[b', b] - ln R_b + ln R_b', R_b being all moves
    proposed from b. These are fitted by least squares, weighted by 1 / (1/C[b, b'] +
    1/C[b', b]). Returns ln g shifted so its smallest finite entry is 0, and -inf on bins
    not linked to the busiest bin by such pairs.

    Fenwick, J. Chem. Phys. 125, 144905 (2006).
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


def wang_landau_sampler(species, energy, rng, model, e_min, bin_width, n_bins, ln_g=None,
                        n_burn=1000, n_samples=10000, log_f_fin=1e-5,
                        check_every=100, observables=None, configs_per_bin=0, progress=True):
    """Return a flat-histogram (multicanonical) trajectory, one sample per sweep.

    Wang-Landau sweeps with ln_g held fixed, so every energy is visited about equally
    often. If `ln_g` is None it is first estimated by `wang_landau` on a copy of `species`,
    with the same rng, log_f_fin and check_every. Bins with ln_g = -inf are never
    entered. A configuration is sampled with probability proportional to 1 / g(E), so the
    `ln_g` column holds ln g at each sample's energy, and a Boltzmann average at any beta
    is the average weighted by exp(-beta E + ln_g). `species` is changed in place.

    With configs_per_bin = m > 0, up to m configurations are also kept per bin, each a
    uniform random pick among the samples in that bin (reservoir sampling), so memory does
    not grow with n_samples. Within a bin, samples are uniform over its configurations.
    Returns (samples, configs, config_energy) then: configs[b, j] is a configuration in bin
    b, config_energy[b, j] its energy, NaN where a bin has fewer than m samples. See
    `analysis.spread_over_energy` to pick a subset.
    """
    if ln_g is None:
        ln_g, _, _ = wang_landau(
            species.copy(), energy, rng, model, e_min, bin_width, n_bins,
            log_f_fin=log_f_fin, check_every=check_every, progress=progress
        )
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
        energy, _ = sweeps.wang_landau(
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
