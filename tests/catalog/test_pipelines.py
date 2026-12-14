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


def errors(root: Path) -> list[str]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return [str(error) for error in raised.value.errors]


def test_a_providers_key_no_section_owns_is_an_error(root: Path) -> None:
    """The catalog knows a provider's key only from the section it is given."""
    write(root, "pipelines/a1.yaml", HEATMAP + "    providers: {empaia: {}}\n")

    with pytest.raises(CatalogInvalid) as raised:
        catalog.load_catalog(root, registry=REGISTRY)

    assert [str(error) for error in raised.value.errors] == [
        f"{PATH}:providers.empaia: unknown key `empaia`. Keys of this file: none. "
        "Hint: remove it"
    ]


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
    ("files", "expected"),
    [
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("model: m1", "model: m2")},
            [
                f"{PATH}:steps[1].model: no model `m2`. Models: m1. Hint: add "
                "catalog/models/m2.yaml or fix the name"
            ],
            id="unknown model",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [{foo: 1}]\noutput: heatmap"},
            [
                f"{PATH}:steps[0]: the step is neither a component nor a model "
                "step: ['foo']. A component `{use: <name>, <option>: <value>, …}` "
                "or a model `{model: <model id>}`. Hint: start the entry with "
                "`use: <component>` or with `model: <model id>`"
            ],
            id="a malformed step names both forms",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [tiles]\noutput: heatmap"},
            [
                f"{PATH}:steps[0]: the step is neither a component nor a model "
                "step: tiles."
            ],
            id="a step that is no mapping",
        ),
        pytest.param(
            {"pipelines/a1.yaml": "steps: [{use: tiles, model: m1}]\noutput: heatmap"},
            [f"{PATH}:steps[0]: the step has both `use:` and `model:`."],
            id="a step of both forms",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": "steps: [{model: m1, tile_size: 3}]\n"
                "output: heatmap"
            },
            [
                f"{PATH}:steps[0].tile_size: unknown key `tile_size`. Keys of a "
                "model step: model. Hint: remove it"
            ],
            id="a model step with an option",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles}, {model: m1}, {use: stitch}]
                    output: heatmap
                """
            },
            [
                f"{PATH}:steps[0].tile_size: missing option `tile_size`.",
                f"{PATH}:steps[0].mpp: missing option `mpp`.",
            ],
            id="tiles without its geometry",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{model: m1}, {use: stitch}]
                    output: heatmap
                """
            },
            [
                f"{PATH}:steps[0]: model `m1` takes image uint8[3,64,64] (one "
                "item) at 0.5 mpp (model m1), but the run's slide gives slide "
                "object (one item)."
            ],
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
            [
                f"{PATH}:steps[2]: model `m2` takes image uint8[3,64,64] at 1 mpp "
                "(model m2), but model `m1` at steps[1] gives scores "
                "float32[1,1,1] at 32 mpp (model m1). A value image "
                "uint8[3,64,64] at 1 mpp. Hint: pick a component that takes "
                "scores float32[1,1,1] at 32 mpp, or put something before it that "
                "gives image uint8[3,64,64] at 1 mpp"
            ],
            id="a model after a model takes what it gives",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}, {use: stitch}, {use: stitch}]
                    output: heatmap
                """
            },
            [
                f"{PATH}:steps[3]: `stitch` takes scores float32[c,?,?], but "
                "`stitch` at steps[2] gives scores float32[1,?,?] (one item)"
            ],
            id="a gather after a gather",
        ),
        pytest.param(
            {"pipelines/a1.yaml": HEATMAP.replace("{use: stitch}", "{use: stack}")},
            [
                f"{PATH}:steps[2]: `stack` takes embedding float32[?,?], "
                "but model `m1` at steps[1] gives scores"
            ],
            id="a gather takes another value type",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}]
                    output: heatmap
                """
            },
            [
                f"{PATH}:output: `output: heatmap` cannot be written: model `m1` "
                "at steps[1] gives scores float32[1,1,1] at 32 mpp, "
                "many items, and a file holds one. The last step gives one item "
                "whose value type has a data format, e.g. the map of a `stitch` "
                "or the table of a `stack`. Hint: end the steps with a gather "
                "such as `stitch` or `stack`"
            ],
            id="an output of many items",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: []
                    output: heatmap
                """
            },
            [
                f"{PATH}:output: `output: heatmap` cannot be written: the run's "
                "slide gives slide object (one item), and the value type "
                "`slide` has no data format."
            ],
            id="an output of a type with no format",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": """
                    steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}, {use: stitch}]
                    output: {parameter: x}
                """
            },
            [
                f"{PATH}:output: `{{'parameter': 'x'}}` is invalid: input should "
                "be a valid string."
            ],
            id="binding the output refused",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": "steps: [{use: tiles, tile_size: 64, mpp: 0.5}, {model: m1}, {use: stitch}]"
            },
            [f"{PATH}:output: missing key `output`."],
            id="no output",
        ),
        pytest.param(
            {
                "pipelines/a1.yaml": HEATMAP.replace(
                    "output: heatmap", "output: Heat-Map"
                )
            },
            [
                f"{PATH}:output: `Heat-Map` is invalid: string should match "
                "pattern '^[a-z][a-z0-9]*(_[a-z0-9]+)*$'."
            ],
            id="an output name that is no file name",
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, files: dict[str, str], expected: list[str]
) -> None:
    for name, text in files.items():
        write(root, name, text)

    found = errors(root)

    assert [e[: len(x)] for e, x in zip(found, expected, strict=True)] == expected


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
    assert error.startswith(
        f"{PATH}:steps[2]: `score_threshold` takes scores float32[1,?,?] (one item), "
        "but model `m1` at steps[1] gives"
    )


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
    assert error.startswith(
        f"{PATH}:steps[3]: `score_pyramid` takes scores float32[1,?,?] (one item), "
        "but `stitch` at steps[2] gives"
    )


def test_steps_that_are_no_list_are_refused(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        "steps: {use: tiles}\noutput: heatmap",
    )

    assert errors(root) == [
        f"{PATH}:steps: not a list. `steps: [{{use: <name>, …}}, …]`. Hint: write "
        "`steps:` as a list"
    ]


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
    assert error.startswith(
        f"{PATH}:steps[2]: `stitch` cannot take what `ragged_scores` at steps[1] "
        "gives: stitch sizes its map"
    )
