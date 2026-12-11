"""Sweep algorithms over a `pybrawl.model.Model`. A sweep is N proposed moves.

metropolis      accept each move with probability min(1, exp(-beta dE))
wang_landau     accept each move with probability min(1, g(E) / g(E')), updating g and
                counting proposed moves between bins
flat_histogram  the same without the counts, for sampling with g fixed
"""

import functools

import numpy as np
from numba import njit

# Largest number of moves passed to a kernel at once; the random numbers for a block take
# 24 bytes per move, so about 25 MB.
MOVES_PER_CALL = 2**20


def metropolis(species, beta, energy, rng, model):
    """Run one Metropolis sweep on `species` in place; return (new_energy, n_accepted).

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index on each site; changed in place.
    beta : float
        Inverse temperature, 1/meV.
    energy : float
        Energy of `species`, meV, total over all sites.
    rng : numpy.random.Generator
        Source of the sites and random numbers.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change; built for n_sites sites.

    Returns
    -------
    new_energy : float
        Energy after the sweep, meV, total over all sites.
    n_accepted : int
        Accepted moves; swaps of two sites of the same species are not counted.

    Raises
    ------
    ValueError
        If `model` was built for a different number of sites than `species` has.
    """
    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )

    n = species.shape[0]
    sites = rng.integers(0, n, size=n)
    u = rng.random(n)
    log_u = -rng.standard_exponential(n)  # ln u for uniform u, drawn directly
    delta_total, n_accepted = metropolis_kernel(model)(
        species, model.neighbours, model.shell_of_column, model.V, beta, sites, u, log_u,
        model.move_neighbours, model.n_species
    )
    return energy + delta_total, n_accepted


# The kernels are built once per (move, delta_fn, is_flip) with those fixed at compile
# time, rather than taking them as arguments: numba then inlines them, and a call costs
# about 0.5 us instead of 5 us, which dominates small systems. Kernels built in a function
# can't use numba's disk cache, so each process compiles them once.

def metropolis_kernel(model):
    """Return the Metropolis kernel for the model's proposal and energy change.

    Parameters
    ----------
    model : pybrawl.model.Model
        Supplies the proposal `move`, the energy change `delta_fn` and `is_flip`.

    Returns
    -------
    callable
        Numba kernel, compiled once per (move, delta_fn, is_flip) and cached.
    """
    return _metropolis_kernel(model.move, model.delta_fn, model.is_flip)


@functools.cache
def _metropolis_kernel(move, delta_fn, is_flip):
    @njit
    def kernel(species, neighbours, shell_of_column, V, beta, sites, u, log_u,
               move_neighbours, n_species):
        """Propose and test one move per entry of `sites`; return (total dE, n_accepted)."""
        delta_total = 0.0
        n_accepted = 0
        for k in range(sites.shape[0]):
            i, x = move(species, move_neighbours, sites[k], u[k], n_species)
            dE = delta_fn(species, neighbours, shell_of_column, V, i, x)
            if log_u[k] < -beta * dE:
                if is_flip:
                    species[i] = x
                    n_accepted += 1
                else:
                    tmp = species[i]
                    species[i] = species[x]
                    species[x] = tmp
                    if species[i] != species[x]:
                        n_accepted += 1
                delta_total += dE
        return delta_total, n_accepted

    return kernel


def flat_histogram(species, energy, rng, model, ln_g, hist, log_f, e_min, bin_width,
                   n_sweeps=1):
    """Run `wang_landau` sweeps without the counts of proposed moves.

    The flat-histogram sampler runs it with `ln_g` fixed and `log_f` = 0. `species`, `ln_g`
    and `hist` are changed in place as in `wang_landau`.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index on each site; changed in place.
    energy : float
        Energy of `species`, meV, total over all sites; must lie in the bins.
    rng : numpy.random.Generator
        Source of the sites and random numbers.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change; built for n_sites sites.
    ln_g : (n_bins,) ndarray
        ln g per bin, dimensionless; -inf marks a bin never visited, +inf a bin never entered.
    hist : (n_bins,) ndarray of int64
        Visit histogram, raised by 1 for the current bin after every move.
    log_f : float
        ln f added to ln g of the current bin after every move, dimensionless.
    e_min, bin_width : float
        Centre of bin 0 and bin width, meV; bin b is centred on e_min + b * bin_width.
    n_sweeps : int, default 1
        Number of sweeps to run.

    Returns
    -------
    new_energy : float
        Energy after the sweeps, meV, total over all sites.
    n_accepted : int
        Accepted moves; swaps of two sites of the same species are not counted.

    Raises
    ------
    ValueError
        If `model` does not fit `species`, `ln_g` and `hist` differ in length, `bin_width`
        is not positive, `energy` is outside the bins, or `n_sweeps` < 1.
    """
    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )
    if len(ln_g) != len(hist):
        raise ValueError(f"ln_g has {len(ln_g)} bins but hist has {len(hist)}")
    if bin_width <= 0:
        raise ValueError(f"bin_width must be positive, got {bin_width}")
    b = int(np.floor((energy - e_min) / bin_width + 0.5))
    if not 0 <= b < len(ln_g):
        raise ValueError(f"energy {energy} is outside the {len(ln_g)} bins from e_min {e_min}")

    if n_sweeps < 1:
        raise ValueError(f"n_sweeps must be at least 1, got {n_sweeps}")

    n = species.shape[0]
    kernel = flat_histogram_kernel(model)
    n_accepted = 0
    remaining = n_sweeps * n
    while remaining > 0:
        k = min(remaining, MOVES_PER_CALL)
        sites = rng.integers(0, n, size=k)
        u = rng.random(k)
        log_u = -rng.standard_exponential(k)  # ln u for uniform u, drawn directly
        energy, accepted = kernel(
            species, model.neighbours, model.shell_of_column, model.V, energy, ln_g, hist,
            log_f, e_min, bin_width, sites, u, log_u, model.move_neighbours, model.n_species
        )
        n_accepted += accepted
        remaining -= k
    return energy, n_accepted


def flat_histogram_kernel(model):
    """Return the flat-histogram kernel for the model's proposal and energy change.

    Parameters
    ----------
    model : pybrawl.model.Model
        Supplies the proposal `move`, the energy change `delta_fn` and `is_flip`.

    Returns
    -------
    callable
        Numba kernel (nogil), compiled once per (move, delta_fn, is_flip) and cached.
    """
    return _flat_histogram_kernel(model.move, model.delta_fn, model.is_flip)


@functools.cache
def _flat_histogram_kernel(move, delta_fn, is_flip):
    # nogil lets walkers in separate threads run the kernel at the same time.
    @njit(nogil=True)
    def kernel(species, neighbours, shell_of_column, V, energy, ln_g, hist, log_f, e_min,
               bin_width, sites, u, log_u, move_neighbours, n_species):
        """Propose and test one move per entry of `sites`; return (energy, n_accepted)."""
        n_bins = ln_g.shape[0]
        b = int(np.floor((energy - e_min) / bin_width + 0.5))
        n_accepted = 0
        for k in range(sites.shape[0]):
            b_from = b
            i, x = move(species, move_neighbours, sites[k], u[k], n_species)
            dE = delta_fn(species, neighbours, shell_of_column, V, i, x)
            b_new = int(np.floor((energy + dE - e_min) / bin_width + 0.5))
            if 0 <= b_new < n_bins and log_u[k] < ln_g[b] - ln_g[b_new]:
                if is_flip:
                    species[i] = x
                    n_accepted += 1
                else:
                    tmp = species[i]
                    species[i] = species[x]
                    species[x] = tmp
                    if species[i] != species[x]:
                        n_accepted += 1
                energy += dE
                b = b_new
            # Update the bin the walker is in now, whether the move was accepted or not.
            if ln_g[b] == -np.inf:
                ln_g[b] = ln_g[b_from] if b != b_from else 0.0
            ln_g[b] += log_f
            hist[b] += 1
        return energy, n_accepted

    return kernel


def wang_landau(species, energy, rng, model, ln_g, counts, hist, log_f, e_min, bin_width,
                n_sweeps=1):
    """Run `n_sweeps` Wang-Landau sweeps on `species` in place.

    A move from energy E to E' is accepted with probability min(1, g(E) / g(E')), and
    rejected if E' falls outside the bins. After every move, accepted or not, the bin of
    the current energy has `ln_g` raised by `log_f` and `hist` raised by 1, and
    `counts[b, b']` is raised by 1 for the bins b of the energy before the move and b' of
    the proposed one (a move outside the bins counts as b' = b); all three are changed in
    place.

    ln_g = -inf marks a bin never visited. A move into one is always accepted, and the bin
    then starts from the ln_g of the bin the walker came from (0 for the walker's first
    bin), so the walker is not held there while ln_g catches up.

    Parameters
    ----------
    species : (n_sites,) ndarray of int8
        Species index on each site; changed in place.
    energy : float
        Energy of `species`, meV, total over all sites; must lie in the bins.
    rng : numpy.random.Generator
        Source of the sites and random numbers.
    model : pybrawl.model.Model
        Geometry, interactions, proposal and energy change; built for n_sites sites.
    ln_g : (n_bins,) ndarray
        ln g per bin, dimensionless; -inf marks a bin never visited.
    counts : (n_bins, n_bins) ndarray of int64
        Counts of moves proposed from bin b to bin b'.
    hist : (n_bins,) ndarray of int64
        Visit histogram, raised by 1 for the current bin after every move.
    log_f : float
        ln f added to ln g of the current bin after every move, dimensionless.
    e_min, bin_width : float
        Centre of bin 0 and bin width, meV; bin b is centred on e_min + b * bin_width.
    n_sweeps : int, default 1
        Number of sweeps to run.

    Returns
    -------
    new_energy : float
        Energy after the sweeps, meV, total over all sites.
    n_accepted : int
        Accepted moves; swaps of two sites of the same species are not counted.

    Raises
    ------
    ValueError
        If `model` does not fit `species`, `ln_g` and `hist` differ in length, `bin_width`
        is not positive, `energy` is outside the bins, `counts` is not
        (n_bins, n_bins), or `n_sweeps` < 1.

    Notes
    -----
    Several sweeps in one call skip the per-sweep checks and random-number calls, which
    matters for small systems. The moves go to the kernel in blocks of at most
    `MOVES_PER_CALL`, to bound the memory of the random numbers.

    References
    ----------
    .. [1] Wang and Landau, Phys. Rev. Lett. 86, 2050 (2001).
    """
    if model.n_sites != species.shape[0]:
        raise ValueError(
            f"model was built for {model.n_sites} sites but species has {species.shape[0]}"
        )
    if len(ln_g) != len(hist):
        raise ValueError(f"ln_g has {len(ln_g)} bins but hist has {len(hist)}")
    if bin_width <= 0:
        raise ValueError(f"bin_width must be positive, got {bin_width}")
    b = int(np.floor((energy - e_min) / bin_width + 0.5))
    if not 0 <= b < len(ln_g):
        raise ValueError(f"energy {energy} is outside the {len(ln_g)} bins from e_min {e_min}")
    if not (counts.shape[0] == counts.shape[1] and len(counts) == len(ln_g)):
        raise ValueError(
            f"counts has shape {counts.shape}, but should be ({len(ln_g)}, {len(ln_g)})"
        )

    if n_sweeps < 1:
        raise ValueError(f"n_sweeps must be at least 1, got {n_sweeps}")

    n = species.shape[0]
    kernel = wang_landau_kernel(model)
    n_accepted = 0
    remaining = n_sweeps * n
    while remaining > 0:
        k = min(remaining, MOVES_PER_CALL)
        sites = rng.integers(0, n, size=k)
        u = rng.random(k)
        log_u = -rng.standard_exponential(k)  # ln u for uniform u, drawn directly
        energy, accepted = kernel(
            species, model.neighbours, model.shell_of_column, model.V, energy, ln_g, counts, hist,
            log_f, e_min, bin_width, sites, u, log_u, model.move_neighbours, model.n_species
        )
        n_accepted += accepted
        remaining -= k
    return energy, n_accepted


def wang_landau_kernel(model):
    """Return the Wang-Landau kernel for the model's proposal and energy change.

    Parameters
    ----------
    model : pybrawl.model.Model
        Supplies the proposal `move`, the energy change `delta_fn` and `is_flip`.

    Returns
    -------
    callable
        Numba kernel (nogil), compiled once per (move, delta_fn, is_flip) and cached.
    """
    return _wang_landau_kernel(model.move, model.delta_fn, model.is_flip)


@functools.cache
def _wang_landau_kernel(move, delta_fn, is_flip):
    # nogil lets walkers in separate threads run the kernel at the same time.
    @njit(nogil=True)
    def kernel(species, neighbours, shell_of_column, V, energy, ln_g, counts, hist, log_f, e_min,
               bin_width, sites, u, log_u, move_neighbours, n_species):
        """Propose and test one move per entry of `sites`; return (energy, n_accepted)."""
        n_bins = ln_g.shape[0]
        b = int(np.floor((energy - e_min) / bin_width + 0.5))
        n_accepted = 0
        for k in range(sites.shape[0]):
            b_from = b
            i, x = move(species, move_neighbours, sites[k], u[k], n_species)
            dE = delta_fn(species, neighbours, shell_of_column, V, i, x)
            b_new = int(np.floor((energy + dE - e_min) / bin_width + 0.5))
            if 0 <= b_new < n_bins:
                counts[b_from, b_new] += 1
            else:
                counts[b_from, b_from] += 1
            if 0 <= b_new < n_bins and log_u[k] < ln_g[b] - ln_g[b_new]:
                if is_flip:
                    species[i] = x
                    n_accepted += 1
                else:
                    tmp = species[i]
                    species[i] = species[x]
                    species[x] = tmp
                    if species[i] != species[x]:
                        n_accepted += 1
                energy += dE
                b = b_new
            # Update the bin the walker is in now, whether the move was accepted or not.
            if ln_g[b] == -np.inf:
                ln_g[b] = ln_g[b_from] if b != b_from else 0.0
            ln_g[b] += log_f
            hist[b] += 1
        return energy, n_accepted

    return kernel
