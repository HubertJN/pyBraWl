"""Checks on reading alloy definitions."""

from pathlib import Path

import numpy as np
import pytest

from pybrawl import alloy

ALLOY_FILE = Path(__file__).parent.parent / "tutorial" / "alloys" / "example_alticrmo.toml"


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
