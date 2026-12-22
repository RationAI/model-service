"""`providers.empaia`: a pipeline becomes one EMPAIA app, checked when it loads."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_service.catalog import CatalogError, CatalogInvalid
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


def errors(root: Path) -> list[CatalogError]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return raised.value.errors


FILE = "catalog/pipelines/a1.yaml"


@pytest.mark.parametrize(
    ("change", "path", "named"),
    [
        pytest.param(
            (
                "{use: roi}",
                "{use: roi, required: true}",
            ),
            "modes.preprocessing",
            "region_of_interest",
            id="preprocessing with a required region of interest",
        ),
        pytest.param(
            ("Test heatmap", "A name far longer than EMPAIA takes"),
            "name",
            "",
            id="name over EMPAIA's limit",
        ),
        pytest.param(
            ("{type: continuous_pixelmap}", "{type: nominal_pixelmap}"),
            "outputs.heatmap.type",
            "continuous_pixelmap",
            id="an output type nothing publishes",
        ),
        pytest.param(
            ("heatmap: {type:", "scores: {type:"),
            "outputs.scores",
            "heatmap",
            id="an output the pipeline does not have",
        ),
        pytest.param(
            ("standalone:", "standalone: {parameters: [tile_size]}"),
            "modes.standalone.parameters[0]",
            "stride_fraction",
            id="a parameter the pipeline does not declare",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        inputs:\n          slide: {type: rectangle}\n        outputs:\n",
            ),
            "inputs",
            "wsi",
            id="no slide",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        viewer: {outputs: {heatmp: {render: shader}}}\n        outputs:\n",
            ),
            "viewer.outputs.heatmp",
            "heatmap",
            id="a viewer entry for no output",
        ),
        pytest.param(
            (
                "        outputs:\n",
                "        viewer: {inputs: {slid: {render: none}}}\n        outputs:\n",
            ),
            "viewer.inputs.slid",
            "slide",
            id="a viewer entry for no input",
        ),
        pytest.param(
            (
                "        outputs:\n",
                (
                    "        viewer: {outputs: {heatmap: {shader: {type: heatmap, params: "
                    "{color: {r: 1}}}}}}\n        outputs:\n"
                ),
            ),
            "viewer.outputs.heatmap.shader.params",
            "",
            id="a nested shader parameter",
        ),
        *(
            pytest.param(
                (
                    "        outputs:\n",
                    (
                        f"        viewer: {{outputs: {{heatmap: {{shader: {shader}}}}}}}\n"
                        "        outputs:\n"
                    ),
                ),
                "viewer.outputs.heatmap.shader",
                named,
                id=mistake,
            )
            for mistake, shader, named in [
                ("a group without layers", "{type: group}", "shaders"),
                (
                    "layers of a shader that is no group",
                    "{type: heatmap, shaders: {low: {type: heatmap}}}",
                    "group",
                ),
                (
                    "an order naming no layer",
                    "{type: group, order: [high], shaders: {low: {type: heatmap}}}",
                    "high",
                ),
            ]
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, change: tuple[str, str], path: str, named: str
) -> None:
    write(root, "pipelines/a1.yaml", APP.replace(*change))

    (error,) = errors(root)

    assert (error.file, error.path) == (FILE, f"providers.empaia.{path}")
    assert named in f"{error.what} {error.fits}"
    assert error.hint


@pytest.mark.parametrize(
    "channels",
    [
        pytest.param("", id="unnamed"),
        pytest.param(", channels: [Tumor, Stroma, Other]", id="named three"),
    ],
)
def test_channels_the_pixelmap_does_not_name_one_for_one_are_refused(
    root: Path, channels: str
) -> None:
    write(root, "models/m1.yaml", model_file(output="type: scores, shape: [2, 1, 1]"))
    write(
        root,
        "pipelines/a1.yaml",
        APP.replace(
            "{type: continuous_pixelmap}", f"{{type: continuous_pixelmap{channels}}}"
        ),
    )

    (error,) = errors(root)
    assert (error.file, error.path) == (FILE, "providers.empaia.outputs.heatmap.type")
    assert "2" in error.what


def test_a_multi_channel_grid_with_its_channels_named_loads(root: Path) -> None:
    write(root, "models/m1.yaml", model_file(output="type: scores, shape: [2, 1, 1]"))
    write(
        root,
        "pipelines/a1.yaml",
        APP.replace(
            "{type: continuous_pixelmap}",
            "{type: continuous_pixelmap, channels: [Tumor, Stroma]}",
        ),
    )

    load_catalog(root, registry=REGISTRY)
