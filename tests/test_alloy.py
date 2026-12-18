"""Checks on reading alloy definitions."""

from pathlib import Path

import numpy as np
import pytest

from pybrawl import alloy

ALLOY_FILE = Path(__file__).parent.parent / "tutorial" / "alloys" / "example_alticrmo.toml"
HCP_FILE = Path(__file__).parent.parent / "tutorial" / "alloys" / "example_hcp_b19.toml"


def test_alloy_from_text_matches_file():
    """alloy_from_text gives the same alloy as load_alloy, with `source` as its path."""
    text = ALLOY_FILE.read_text()
    from_file = alloy.load_alloy(path=ALLOY_FILE)
    from_text = alloy.alloy_from_text(text=text, source="stored")

    assert from_text.elements == from_file.elements
    assert np.array_equal(from_text.composition, from_file.composition)
    assert from_text.lattice == from_file.lattice
    assert np.array_equal(from_text.pair_matrices(), from_file.pair_matrices())
    assert from_text.path == "stored"


def test_alloy_from_text_names_source_in_errors():
    """Text without an [alloy] table raises ValueError naming the source."""
    text = ALLOY_FILE.read_text().replace("[alloy]", "[not_alloy]")
    with pytest.raises(ValueError, match="stored: missing the \\[alloy\\] table"):
        alloy.alloy_from_text(text=text, source="stored")


def with_lattice_lines(lines):
    """Return the text of the hcp tutorial alloy with its lattice line replaced by `lines`."""
    text = HCP_FILE.read_text()
    lattice_line = 'lattice     = "hcp"'
    assert text.count(lattice_line) == 1

    return text.replace(lattice_line, lines)


def test_c_over_a_read():
    """c_over_a is None when the alloy file leaves it out and the number given otherwise."""
    omitted = alloy.alloy_from_text(text=HCP_FILE.read_text(), source="stored")
    given = alloy.alloy_from_text(
        text=with_lattice_lines(lines='lattice = "hcp"\nc_over_a = 1.58'), source="stored")

    assert omitted.c_over_a is None
    assert given.c_over_a == 1.58


@pytest.mark.parametrize(("lines", "message"), [
    ('lattice = "fcc"\nc_over_a = 1.58', "only meaningful for the hcp lattice"),
    ('lattice = "hcp"\nc_over_a = -1.58', "must be a positive number"),
    ('lattice = "hcp"\nc_over_a = "ideal"', "must be a positive number"),
])
def test_c_over_a_rejected(lines, message):
    """c_over_a on a lattice other than hcp, negative, or not a number raises ValueError."""
    with pytest.raises(ValueError, match=message):
        alloy.alloy_from_text(text=with_lattice_lines(lines=lines), source="stored")
