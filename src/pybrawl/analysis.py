"""Post-processing of Monte Carlo time series, one measurement per sweep, and choosing
configurations from a run."""


import numpy as np


def autocorrelation(x):
    """Return the autocorrelation function of a time series, normalised so acf[0] = 1."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, n=2*n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= np.arange(n, 0, -1)
    acf /= acf[0]
    return acf


def integrated_autocorrelation_time(acf, c=5):
    """Return tau_int from `autocorrelation` output, summing up to the first w >= c * tau."""
    tau = 0.5
    for w in range(1, len(acf)):
        tau += acf[w]
        if w >= c * tau:
            break
    return tau


def spread_over_energy(energy, n):
    """Return the flat indices of n entries of `energy` (any shape; NaN for none) spread
    evenly over its range, sorted by energy: for each of n evenly spaced target energies
    from the lowest to the highest, the nearest entry not yet taken. With n at least the
    number of entries, all are returned.

    For the output of `callers.wang_landau_sampler`, the chosen configurations are
    configs.reshape(-1, n_sites)[idx].
    """
    energy = np.asarray(energy, dtype=float).ravel()
    valid = np.nonzero(~np.isnan(energy))[0]
    if n >= len(valid):
        return valid[np.argsort(energy[valid], kind="stable")]
    candidate = energy[valid]
    order = np.argsort(candidate, kind="stable")
    candidate, valid = candidate[order], valid[order]
    taken = np.zeros(len(valid), dtype=bool)
    chosen = []
    for target in np.linspace(candidate[0], candidate[-1], n):
        distance = np.where(taken, np.inf, np.abs(candidate - target))
        k = int(np.argmin(distance))
        taken[k] = True
        chosen.append(valid[k])
    chosen = np.array(chosen)
    return chosen[np.argsort(energy[chosen], kind="stable")]
