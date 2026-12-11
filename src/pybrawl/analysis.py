"""Post-processing of Monte Carlo time series, one measurement per sweep, Boltzmann
reweighting of flat-histogram samples, choosing configurations from a run, and the
temperature at which an energy is most likely."""


import numpy as np

from pybrawl import units


def autocorrelation(x):
    """Return the autocorrelation function of a time series, normalised so acf[0] = 1.

    Parameters
    ----------
    x : (n,) ndarray
        Time series, one measurement per sweep.

    Returns
    -------
    acf : (n,) ndarray
        Autocorrelation at lags 0 to n - 1, each lag averaged over its n - lag pairs.
    """
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, n=2*n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= np.arange(n, 0, -1)
    acf /= acf[0]
    return acf


def integrated_autocorrelation_time(acf, c=5):
    """Return tau_int from `autocorrelation` output, summing up to the first w >= c * tau.

    Parameters
    ----------
    acf : (n,) ndarray
        Autocorrelation function from `autocorrelation`.
    c : float, default 5
        Window factor: the sum stops at the first lag w with w >= c * tau.

    Returns
    -------
    float
        Integrated autocorrelation time 1/2 + sum of acf[1:w + 1], in sweeps (sample
        spacings).
    """
    tau = 0.5
    for w in range(1, len(acf)):
        tau += acf[w]
        if w >= c * tau:
            break
    return tau


def spread_over_energy(energy, n):
    """Return the flat indices of `n` entries of `energy` spread evenly over its range.

    For each of `n` evenly spaced target energies from the lowest to the highest, the
    nearest entry not yet taken is chosen. NaN entries (empty slots) are never chosen; with
    `n` at least the number of other entries, all of them are returned. For the output of
    `callers.wang_landau_sampler`, the chosen configurations are
    configs.reshape(-1, n_sites)[idx].

    Parameters
    ----------
    energy : array_like
        Energies of any shape, meV, total over all sites; NaN for none.
    n : int
        Number of entries to choose.

    Returns
    -------
    idx : ndarray of int
        Indices into the flattened `energy`, sorted by energy; min(n, number of non-NaN
        entries) of them.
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
    """Return the Boltzmann average of `values` at each temperature, from flat-histogram samples.

    Parameters
    ----------
    energy : (n_samples,) array_like
        Sample energies, meV, total over all sites.
    ln_g : (n_samples,) array_like
        ln g at each sample's energy bin.
    T : (n_T,) array_like
        Temperatures, K.
    values : (n_samples, ...) array_like
        The observable, one row per sample.

    Returns
    -------
    (n_T, ...) ndarray
        The average at each temperature, shape (n_T,) + values.shape[1:].
    """
    energy, ln_g, values = np.asarray(energy), np.asarray(ln_g), np.asarray(values)
    return np.array([
        np.tensordot(_boltzmann_weights(energy, ln_g, t), values, axes=1) for t in T
    ])


def reweighted_specific_heat(energy, ln_g, T, n_sites):
    """Return the specific heat per atom at each temperature, from flat-histogram samples.

    Parameters
    ----------
    energy : (n_samples,) array_like
        Sample energies, meV, total over all sites.
    ln_g : (n_samples,) array_like
        ln g at each sample's energy bin.
    T : (n_T,) array_like
        Temperatures, K.
    n_sites : int
        Number of lattice sites.

    Returns
    -------
    (n_T,) ndarray
        C_V / N in k_B per atom: beta^2 var(E) / N.
    """
    energy, ln_g = np.asarray(energy), np.asarray(ln_g)
    c = []
    for t in T:
        w = _boltzmann_weights(energy, ln_g, t)
        mean = w @ energy
        c.append(units.beta_from_kelvin(t) ** 2 * (w @ (energy - mean) ** 2) / n_sites)
    return np.array(c)


def most_likely_temperature(energy, sample_energy, sample_ln_g, T):
    """Return, for each of `energy`, the temperature in `T` at which that energy is most likely.

    Energies outside the range of the reweighted mean energy over `T` give NaN.

    Parameters
    ----------
    energy : array_like
        Energies to place, meV, total over all sites.
    sample_energy : (n_samples,) array_like
        Flat-histogram sample energies, meV, total over all sites.
    sample_ln_g : (n_samples,) array_like
        ln g at each sample's energy bin.
    T : (n_T,) array_like
        Temperatures, K, ascending.

    Returns
    -------
    ndarray
        Most likely temperature, K, with the shape of `energy`; NaN outside the range.

    Notes
    -----
    T* is where the reweighted mean energy equals E, i.e. the T maximising
    P(E | T) = g(E) exp(-E / k_B T) / Z(T); it is interpolated linearly on the grid `T`.
    """
    # P(E | T) = g(E) exp(-beta E) / Z peaks over beta where d ln P / d beta = -E + <E> = 0,
    # a maximum since the second derivative is -var(E): T* solves <E>(T*) = E. <E> rises
    # with T; the running maximum only guards np.interp against noise in the last digits.
    T = np.asarray(T, dtype=float)
    mean = reweighted_mean(energy=sample_energy, ln_g=sample_ln_g, T=T, values=sample_energy)
    mean = np.maximum.accumulate(mean)
    return np.interp(energy, mean, T, left=np.nan, right=np.nan)
