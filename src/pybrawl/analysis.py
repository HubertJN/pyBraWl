"""Post-processing of Monte Carlo time series, one measurement per sweep."""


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
