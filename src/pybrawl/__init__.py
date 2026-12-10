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
             flat-histogram samples, picking configurations spread evenly over energy, and
             the temperature at which an energy is most likely
database     one HDF5 file per Wang-Landau run: save, load and describe
plotting     specific heat and short-range order figures
units        unit conversions (temperature in kelvin to beta)
export       configurations written as extended XYZ
cli          command-line programs, one module each: cli.run (pybrawl-run), cli.plot
             (pybrawl-plot) and cli.configs (pybrawl-configs), with their stages as
             functions
"""

__version__ = "0.1.0"
