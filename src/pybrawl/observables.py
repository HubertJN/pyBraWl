"""Per-site observables measured during a run."""

import numpy as np


def energy_per_site(energy, n_sites):
    """Return the energy per site."""
    return energy / n_sites


def magnetisation(species, n_species):
    """Return the Potts magnetisation m = (n f_max - 1) / (n - 1), with f_max the largest
    species fraction and n = n_species >= 2. 0 for an even mix, 1 for a single species."""
    if n_species < 2:
        raise ValueError(f"n_species must be at least 2, got {n_species}")

    f_max = np.bincount(species, minlength=n_species).max() / species.shape[0]

    return (n_species * f_max - 1) / (n_species - 1)
