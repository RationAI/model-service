"""Every catalog pipeline writes the outputs recorded for it.

Each case runs a pipeline of the repo's catalog on a fake pyramidal slide with
fake models (see `tests/support/golden.py`) and compares each output file's
content with the fixture in `tests/fixtures/golden`, exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from tests.support import golden
from tests.support.paths import CATALOG


if TYPE_CHECKING:
    from pathlib import Path


def test_every_pipeline_has_a_case() -> None:
    pipelines = {path.stem for path in (CATALOG / "pipelines").glob("*.yaml")}

    assert {case.pipeline for case in golden.CASES} == pipelines


@pytest.mark.parametrize("case", golden.CASES, ids=lambda case: case.name)
def test_a_pipeline_writes_the_recorded_outputs(
    case: golden.Case, tmp_path: Path
) -> None:
    expected = golden.load(case)

    written = golden.run_case(case, tmp_path)

    assert written.keys() == expected.keys()
    for output, arrays in expected.items():
        assert written[output].keys() == arrays.keys(), output
        for name, array in arrays.items():
            np.testing.assert_array_equal(
                written[output][name], array, err_msg=f"{output}.{name}"
            )
            assert written[output][name].dtype == array.dtype, f"{output}.{name}"
