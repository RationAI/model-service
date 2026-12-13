"""`providers.empaia`: a pipeline becomes one EMPAIA app, checked when it loads."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_service.catalog import CatalogInvalid
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


APP = """
    parameters:
      stride_fraction: {default: 0.5}
    steps:
      - {use: roi}
      - {use: tiles, tile_size: 64, mpp: 0.5, stride_fraction: {parameter: stride_fraction}}
      - {model: m1}
      - {use: stitch}
    output: heatmap
    providers:
      empaia:
        name: Test heatmap
        name_short: TestHM
        description: Finds things.
        modes:
          standalone:
          preprocessing:
            triggers: [{tissue: PROSTATE, stain: H_AND_E}]
        outputs:
          heatmap: {type: continuous_pixelmap}
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    write(catalog, "models/m1.yaml", model_file())
    return catalog


def errors(root: Path) -> list[str]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return [str(error) for error in raised.value.errors]


PREFIX = "catalog/pipelines/a1.yaml:providers.empaia"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param(
            (
                "{use: roi}",
                "{use: roi, required: true}",
            ),
            [
                f"{PREFIX}.modes.preprocessing: preprocessing starts a job with "
                "the slide alone, but a1 requires region_of_interest. Standalone "
                "mode only, or an optional input. Hint: drop `preprocessing:` or "
                "make the input optional in its component"
            ],
            id="preprocessing with a required region of interest",
        ),
        pytest.param(
            ("Test heatmap", "A name far longer than EMPAIA takes"),
            [
                f"{PREFIX}.name: `A name far longer than EMPAIA takes` is "
                "invalid: string should have at most 30 characters. name: The "
                "app's name in EMPAIA (3 to 30 letters, digits, spaces, `-`, "
                "`_`). Hint: change `name`"
            ],
            id="name over EMPAIA's limit",
        ),
        pytest.param(
            ("{type: continuous_pixelmap}", "{type: nominal_pixelmap}"),
            [
                f"{PREFIX}.outputs.heatmap.type: no publisher takes `scores` "
                "as EMPAIA type `nominal_pixelmap`. Types for `scores`: "
                "continuous_pixelmap. Hint: pick one of them, or leave the output "
                "out of EMPAIA"
            ],
            id="an output type nothing publishes",
        ),
        pytest.param(
            ("heatmap: {type:", "scores: {type:"),
            [
                f"{PREFIX}.outputs.scores: a1 has no output `scores`. Its output: "
                "`heatmap`. Hint: name the pipeline's `output:`"
            ],
            id="an output the pipeline does not have",
        ),
        pytest.param(
            ("standalone:", "standalone: {parameters: [tile_size]}"),
            [
                f"{PREFIX}.modes.standalone.parameters[0]: `tile_size` is not a "
                "parameter of a1. Parameters: stride_fraction. Hint: list "
                "parameters declared under `parameters:` only"
            ],
            id="a parameter the pipeline does not declare",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        inputs:\n          slide: {type: rectangle}\n        outputs:\n",
            ),
            [
                f"{PREFIX}.inputs: an EMPAIA app needs exactly one `wsi` input, "
                "found 0. One input of type `wsi`, the slide. Hint: declare the "
                "slide input as `{type: wsi}` and no other"
            ],
            id="no slide",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        viewer: {outputs: {heatmp: {render: shader}}}\n        outputs:\n",
            ),
            [
                f"{PREFIX}.viewer.outputs.heatmp: the viewer names output "
                "`heatmp`, which the app does not publish. Published outputs: "
                "heatmap. Hint: use the output listed under `outputs:`"
            ],
            id="a viewer entry for no output",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        viewer: {inputs: {slid: {render: none}}}\n        outputs:\n",
            ),
            [
                f"{PREFIX}.viewer.inputs.slid: the viewer names input `slid`, "
                "which the app does not take. App inputs: region_of_interest, "
                "slide. Hint: use an input or a standalone parameter"
            ],
            id="a viewer entry for no input",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        viewer: {outputs: {heatmap: {shader: {type: heatmap, params: "
                "{color: {r: 1}}}}}}\n        outputs:\n",
            ),
            [f"{PREFIX}.viewer.outputs.heatmap.shader.params: "],
            id="a nested shader parameter",
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, change: tuple[str, str], expected: list[str]
) -> None:
    write(root, "pipelines/a1.yaml", APP.replace(*change))

    found = errors(root)

    assert [e[: len(x)] for e, x in zip(found, expected, strict=True)] == expected


def test_a_multi_channel_grid_is_no_continuous_pixelmap(root: Path) -> None:
    write(root, "models/m1.yaml", model_file(output="type: scores, shape: [2, 1, 1]"))
    write(root, "pipelines/a1.yaml", APP)

    assert errors(root) == [
        f"{PREFIX}.outputs.heatmap.type: a continuous pixelmap carries one "
        "channel; the scores have 2. A model step whose scores have one channel. "
        "Hint: change the model or the output's type"
    ]
