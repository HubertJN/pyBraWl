"""Post-processing of Monte Carlo time series, one measurement per sweep, Boltzmann
reweighting of flat-histogram samples, choosing configurations from a run, and the
temperature at which an energy is most likely."""


import numpy as np

from pybrawl import units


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


def _boltzmann_weights(energy, ln_g, T):
    """Return the normalised weights exp(-beta E + ln g) of the samples at T in kelvin."""
    log_w = -units.beta_from_kelvin(T) * energy + ln_g
    w = np.exp(log_w - log_w.max())   # shifted so the largest weight is 1: no overflow
    return w / w.sum()


def reweighted_mean(energy, ln_g, T, values):
    """Return the Boltzmann average of `values` (one row per sample) at each temperature in
    T (kelvin), from flat-histogram samples with energies `energy` and ln g at them `ln_g`.

    The result has shape (len(T),) + values.shape[1:].
    """
    energy, ln_g, values = np.asarray(energy), np.asarray(ln_g), np.asarray(values)
    return np.array([
        np.tensordot(_boltzmann_weights(energy, ln_g, t), values, axes=1) for t in T
    ])


def reweighted_specific_heat(energy, ln_g, T, n_sites):
    """Return the specific heat per atom, C_V in k_B, at each temperature in T (kelvin),
    from flat-histogram samples: beta^2 var(E) / N."""
    energy, ln_g = np.asarray(energy), np.asarray(ln_g)
    c = []
    for t in T:
        w = _boltzmann_weights(energy, ln_g, t)
        mean = w @ energy
        c.append(units.beta_from_kelvin(t) ** 2 * (w @ (energy - mean) ** 2) / n_sites)
    return np.array(c)


def most_likely_temperature(energy, sample_energy, sample_ln_g, T):
    """Return, for each of `energy`, the temperature in T (kelvin, ascending) at which that
    energy is most likely, from flat-histogram samples; NaN outside the range T covers."""
    # P(E | T) = g(E) exp(-beta E) / Z peaks over beta where d ln P / d beta = -E + <E> = 0,
    # a maximum since the second derivative is -var(E): T* solves <E>(T*) = E. <E> rises
    # with T; the running maximum only guards np.interp against noise in the last digits.
    T = np.asarray(T, dtype=float)
    mean = reweighted_mean(energy=sample_energy, ln_g=sample_ln_g, T=T, values=sample_energy)
    mean = np.maximum.accumulate(mean)
    return np.interp(energy, mean, T, left=np.nan, right=np.nan)
