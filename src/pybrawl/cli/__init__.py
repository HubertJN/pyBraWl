"""Command-line programs, one module each, with their stages as plain functions.

run     pybrawl-run: anneal, Wang-Landau, flat-histogram sampling, saved to one HDF5 file
plot    pybrawl-plot: specific heat and short-range order figures from that file
configs pybrawl-configs: configurations from that file as extended XYZ, with a CSV of
        their energies and most likely temperatures
header  the banner and stage titles the commands print
"""
