"""A model file's contract: what it takes and gives, and how models chain."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from model_service.catalog import CatalogInvalid
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from pathlib import Path

ENCODER = model_file(output="type: embedding, summaries: [a, b], shape: [2, 4]")
GRADER = model_file(input="type: embedding, shape: [2, 4]")
CASCADE = """
    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: first}, {model: second}, {use: stitch}]
    output: heatmap
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "catalog"


def errors(root: Path) -> list[str]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return [str(error) for error in raised.value.errors]


@pytest.mark.parametrize("names", [("a-grader", "encoder"), ("encoder", "z-grader")])
def test_a_model_on_embeddings_loads_on_its_own_in_any_file_order(
    root: Path, names: tuple[str, str]
) -> None:
    first, second = names
    write(root, f"models/{first}.yaml", GRADER if "grader" in first else ENCODER)
    write(root, f"models/{second}.yaml", GRADER if "grader" in second else ENCODER)

    models = load_catalog(root, registry=REGISTRY).models

    assert set(models) == set(names)
    (grader,) = (m for i, m in models.items() if "grader" in i)
    assert grader.takes.type == "embedding"


def test_a_model_on_embeddings_loads_even_when_the_model_it_reads_is_broken(
    root: Path,
) -> None:
    write(root, "models/grader.yaml", GRADER)
    write(root, "models/encoder.yaml", ENCODER.replace("loader:", "loaders:"))

    found = errors(root)

    assert found and all("encoder.yaml" in e for e in found)


def test_a_cascade_mismatch_names_both_ends_and_where_sizes_came_from(
    root: Path,
) -> None:
    write(root, "models/first.yaml", ENCODER)
    write(
        root, "models/second.yaml", model_file(input="type: embedding, shape: [2, 8]")
    )
    write(root, "pipelines/a1.yaml", CASCADE)

    assert errors(root) == [
        "catalog/pipelines/a1.yaml:steps[2]: model `second` takes embedding "
        "float32[2,8] (model second), but model `first` at steps[1] gives "
        "embedding float32[2,4] (model first). A value embedding "
        "float32[2,8]. Hint: pick a component that takes embedding float32[2,4], "
        "or put something before it that gives embedding float32[2,8]"
    ]


def test_a_models_output_resolution_follows_its_input_resolution(root: Path) -> None:
    # 64 px at 0.5 mpp, scored on a 4 x 4 map: each cell covers 8 mpp.
    write(
        root, "models/first.yaml", model_file(output="type: scores, shape: [1, 4, 4]")
    )
    write(
        root,
        "models/second.yaml",
        model_file(input="type: scores, shape: [1, 4, 4], mpp: 4"),
    )
    write(root, "pipelines/a1.yaml", CASCADE)

    (error,) = errors(root)
    assert "gives scores float32[1,4,4] at 8 mpp (model first)" in error


def test_a_model_takes_one_fixed_shape(root: Path) -> None:
    write(root, "models/m1.yaml", model_file(input="type: embedding, shape: [null, 8]"))

    (error,) = errors(root)

    assert error.startswith("catalog/models/m1.yaml:input.shape[0]:")
