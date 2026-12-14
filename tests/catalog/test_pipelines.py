"""Pipeline files: what they resolve to and every load-time check."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from components import Value
from model_service import catalog
from model_service.catalog import CatalogInvalid
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from model_service.catalog import CatalogError
    from model_service.catalog.pipelines import Pipeline


TILES = "{use: tiles, tile_size: 64, mpp: 0.5}"
HEATMAP = f"""
    steps: [{TILES}, {{model: m1}}, {{use: stitch}}]
    output: heatmap
"""
PATH = "catalog/pipelines/a1.yaml"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    write(catalog, "models/m1.yaml", model_file())
    return catalog


def pipeline(root: Path, pipeline_id: str = "a1") -> Pipeline:
    return load_catalog(root, registry=REGISTRY).pipelines[pipeline_id]


def errors(root: Path) -> list[CatalogError]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return raised.value.errors


def test_a_providers_key_no_section_owns_is_an_error(root: Path) -> None:
    """The catalog knows a provider's key only from the section it is given."""
    write(root, "pipelines/a1.yaml", HEATMAP + "    providers: {empaia: {}}\n")

    with pytest.raises(CatalogInvalid) as raised:
        catalog.load_catalog(root, registry=REGISTRY)

    (error,) = raised.value.errors
    assert (error.file, error.path) == (PATH, "providers.empaia")


@pytest.mark.parametrize(
    ("steps", "inputs"),
    [
        ("{use: roi, required: true}, ", {"slide": True, "region_of_interest": True}),
        ("{use: roi}, ", {"slide": True, "region_of_interest": False}),
        ("{use: mask_input}, ", {"slide": True, "tissue_mask": True}),
        ("", {"slide": True}),
    ],
    ids=["a required roi", "an optional roi", "a mask input", "no narrowing step"],
)
def test_inputs_follow_from_the_components(
    root: Path, steps: str, inputs: dict[str, bool]
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace(TILES, f"{steps}{TILES}"),
    )

    assert pipeline(root).inputs == inputs


def test_a_component_that_requires_an_input_wins_over_one_that_reads_it(
    root: Path,
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: roi}
              - {use: roi, required: true}
              - {use: tiles, tile_size: 64, mpp: 0.5}
              - {model: m1}
              - {use: stitch}
            output: heatmap
        """,
    )

    assert pipeline(root).inputs == {"slide": True, "region_of_interest": True}

    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: roi, required: true}
              - {use: roi}
              - {use: tiles, tile_size: 64, mpp: 0.5}
              - {model: m1}
              - {use: stitch}
            output: heatmap
        """,
    )

    assert pipeline(root).inputs == {"slide": True, "region_of_interest": True}


@pytest.mark.parametrize(
    ("files", "paths", "named"),
    [
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("model: m1", "model: m2")},
            ["steps[1].model"],
            "m2",
            id="unknown model",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [{foo: 1}]\noutput: heatmap"},
            ["steps[0]"],
            "foo",
            id="a malformed step names both forms",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [tiles]\noutput: heatmap"},
            ["steps[0]"],
            "tiles",
            id="a step that is no mapping",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [{use: tiles, model: m1}]\noutput: heatmap"},
            ["steps[0]"],
            "`model:`",
            id="a step of both forms",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": "steps: [{model: m1, tile_size: 3}]\n"
                "output: heatmap"
            },
            ["steps[0].tile_size"],
            "tile_size",
            id="a model step with an option",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}, {model: m1}, {use: stitch}]
                    output: heatmap
                """
            },
            ["steps[0].tile_size", "steps[0].mpp"],
            "",
            id="tiles without its geometry",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{model: m1}, {use: stitch}]
                    output: heatmap
                """
            },
            ["steps[0]"],
            "m1",
            id="a model straight after the slide",
        ),
        pytest.param(
            {
                "models/m2.yaml": model_file(mpp=1.0),
                "pipelines/a1.yaml": HEATMAP.replace(
                    "{model: m1}",
                    "{model: m1}, {model: m2}",
                ),
            },
            ["steps[2]"],
            "steps[1]",
            id="a model after a model takes what it gives",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}, {use: stitch}, {use: stitch}]
                    output: heatmap
                """
            },
            ["steps[3]"],
            "steps[2]",
            id="a gather after a gather",
        ),
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("{use: stitch}", "{use: stack}")},
            ["steps[2]"],
            "stack",
            id="a gather takes another value type",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}]
                    output: heatmap
                """
            },
            ["output"],
            "many items",
            id="an output of many items",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: []
                    output: heatmap
                """
            },
            ["output"],
            "slide",
            id="an output of a type with no format",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}, {use: stitch}]
                    output: {parameter: x}
                """
            },
            ["output"],
            "parameter",
            id="binding the output refused",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": "steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}, {use: stitch}]"
            },
            ["output"],
            "output",
            id="no output",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": HEATMAP.replace(
                    "output: heatmap", "output: Heat-Map"
                )
            },
            ["output"],
            "Heat-Map",
            id="an output name that is no file name",
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, files: dict[str, str], paths: list[str], named: str
) -> None:
    for name, text in files.items():
        write(root, name, text)

    found = errors(root)

    assert [(e.file, e.path) for e in found] == [(PATH, path) for path in paths]
    assert all(named in e.what for e in found)


def test_a_score_threshold_refuses_scores_that_are_not_one_stitched_map(
    root: Path,
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            steps:
              - {use: tiles, tile_size: 64, mpp: 0.5}
              - {model: m1}
              - {use: score_threshold}
              - {use: tiles, tile_size: 64, mpp: 0.5}
              - {model: m1}
              - {use: stitch}
            output: heatmap
        """,
    )

    (error,) = errors(root)
    assert (error.file, error.path) == (PATH, "steps[2]")
    assert "score_threshold" in error.what and "steps[1]" in error.what


def test_a_score_pyramid_refuses_a_map_of_more_than_one_channel(root: Path) -> None:
    write(root, "models/m2.yaml", model_file(output="type: scores, shape: [2, 1, 1]"))
    write(
        root,
        "pipelines/a1.yaml",
        f"""
            steps: [{TILES}, {{model: m2}}, {{use: stitch}}, {{use: score_pyramid}}]
            output: heatmap
        """,
    )

    (error,) = errors(root)
    assert (error.file, error.path) == (PATH, "steps[3]")
    assert "score_pyramid" in error.what and "steps[2]" in error.what


def test_steps_that_are_no_list_are_refused(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        "steps: {use: tiles}\noutput: heatmap",
    )

    assert [(e.file, e.path) for e in errors(root)] == [(PATH, "steps")]


def test_the_resolved_output_is_the_final_value_in_its_format(root: Path) -> None:
    write(root, "pipelines/a1.yaml", HEATMAP)

    output = pipeline(root).output

    assert output.name == "heatmap"
    assert output.value == Value(
        type="scores",
        dtype="float32",
        shape=(1, None, None),
        count="one",
        resolution=32.0,
    )
    assert output.format.name == "score_grid"


def test_stitch_refuses_scores_of_unknown_size(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        f"""
        steps: [{TILES}, {{use: ragged_scores}}, {{use: stitch}}]
        output: heatmap
        """,
    )

    (error,) = errors(root)
    assert (error.file, error.path) == (PATH, "steps[2]")
    assert "stitch" in error.what and "steps[1]" in error.what
