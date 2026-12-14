"""The `value` data format: one JSON scalar per slide, for EMPAIA primitives."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from components import Items, Placement
from components.value_types import value
from components.value_types.declaration import UnsupportedFormat


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("scalar", [True, 3, 0.25, "benign"])
def test_a_scalar_reads_back_as_written(tmp_path: Path, scalar: object) -> None:
    path = tmp_path / "score.json"

    value.write(path, scalar)  # type: ignore[arg-type]

    assert value.read(path) == scalar


def test_a_file_that_holds_no_scalar_is_refused(tmp_path: Path) -> None:
    listed = tmp_path / "listed.json"
    listed.write_text('{"value": [1, 2]}')

    with pytest.raises(ValueError):
        value.read(listed)


def test_an_unknown_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "score.json"
    value.write(path, 1)

    with pytest.raises(UnsupportedFormat):
        value.read(path, "application/vnd.rationai.value+json; version=2")


# ---- writing an item as `stitch` or `stack` leaves it ----

LEVEL_1 = Placement(1, 0, 0, 300, 200, 2.0, (300, 200), (0.52, 0.51))


def test_a_value_is_written_in_its_format(tmp_path: Path) -> None:
    place = replace(LEVEL_1, width=10, height=10)

    value.write_item(tmp_path / "v.json", Items.one(np.float64(0.25), place))

    assert value.read(tmp_path / "v.json") == 0.25
