"""pybrawl: Wang-Landau sampling of lattice alloys with a Bragg-Williams Hamiltonian.

Modules
-------
lattice      geometry: site indexing, site positions and neighbour tables
alloy        alloy definitions loaded from TOML files or their text
hamiltonian  pair-interaction energy and swap energy changes
model        geometry, pair energies and swap or flip dynamics, with checks they fit
sweeps       sweep algorithms over a Model: Metropolis and Wang-Landau
callers      run loops over the sweeps: Metropolis and annealing trajectories, Wang-Landau
             density of states with transition-matrix feedback, and flat-histogram
             trajectories that can keep configurations per energy bin
observables  per-site energy, magnetisation and Warren-Cowley short-range order
analysis     autocorrelation, integrated autocorrelation time, Boltzmann reweighting of
             flat-histogram samples, and picking configurations spread evenly over energy
database     one HDF5 file per Wang-Landau run: save, load and describe
plotting     specific heat and short-range order figures (needs matplotlib)
units        unit conversions (temperature in kelvin to beta)
"""

__version__ = "0.1.0"
