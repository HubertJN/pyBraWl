"""Physical units: energies in meV (V per bond), temperatures in kelvin."""

# CODATA: k_B = 8.617333262e-5 eV/K.
K_B = 8.617333262e-2
"""Boltzmann constant in meV/K."""


def beta_from_kelvin(T_kelvin):
    """Return beta = 1 / (k_B T) in 1/meV for a positive temperature in kelvin.

    Parameters
    ----------
    T_kelvin : float
        Temperature, K.

    Returns
    -------
    float
        beta, 1/meV.

    Raises
    ------
    ValueError
        If `T_kelvin` <= 0.
    """
    if T_kelvin <= 0:
        raise ValueError(f"Temperature must be positive, got {T_kelvin} K")

    return 1.0 / (K_B * T_kelvin)
