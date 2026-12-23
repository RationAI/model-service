"""The generated JSON Schemas accept the repo's catalog files and catch typos.

Editors read these schemas, so a valid file must show no error and a
misspelt option must show one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator

from model_service.registry import default_registry
from tools.generate.schemas import schema_files


CATALOG = Path(__file__).resolve().parents[2] / "catalog"
SCHEMAS = {
    path.name: Draft202012Validator(json.loads(text))
    for path, text in schema_files(default_registry(), Path()).items()
}


def schema_of(path: Path) -> str:
    """The schema a catalog file names on its first line."""
    lines = path.read_text().splitlines()
    name = lines[0].rsplit("/", 1)[-1] if lines else ""
    if name not in SCHEMAS:
        pytest.fail(
            f"{path.relative_to(CATALOG)} names no schema on its first line. "
            "Hint: run `uv run -m tools.generate`, which writes it"
        )
    return name


@pytest.mark.parametrize(
    "path",
    sorted(p for p in CATALOG.rglob("*.yaml") if ".schemas" not in p.parts),
    ids=lambda p: str(p.relative_to(CATALOG)),
)
def test_every_catalog_file_fits_the_schema_it_names(path: Path) -> None:
    validator = SCHEMAS[schema_of(path)]

    errors = [
        e.message for e in validator.iter_errors(yaml.safe_load(path.read_text()))
    ]

    assert errors == []


def pipeline_document(**source: Any) -> dict[str, Any]:
    return {
        "inputs": {"slide": {"type": "slide"}},
        "parameters": {"stride": {"default": 0.5}},
        "steps": [
            {
                "foreach": {
                    "step": "tiles",
                    "from": {"slide": "slide"},
                    "tile_size": 64,
                    "mpp": 0.5,
                    **source,
                },
                "do": [{"model": "m1"}],
                "combine": {"step": "stitch"},
                "publish": "heatmap",
            }
        ],
    }


@pytest.mark.parametrize(
    ("schema", "document"),
    [
        (
            "models.schema.json",
            {
                "loader": {"use": "mlflow", "uri": "mlflow-artifacts:/1/a/model.onnx"},
                "runtime": {"use": "onnx", "thread": 4},
                "input": {"type": "image", "shape": [3, 512, 512], "mpp": 0.5},
                "output": {"type": "scores", "shape": [1, 1, 1]},
                "batching": {"max_size": 8, "wait_s": 0.1},
                "resources": {"memory_gib": 4},
            },
        ),
        ("models.patch.schema.json", {"runtime": {"thread": 4}}),
        (
            "pipelines.schema.json",
            pipeline_document(stride=0.5),
        ),
    ],
    ids=["model", "patch", "pipeline"],
)
def test_a_misspelt_option_is_flagged(schema: str, document: dict[str, Any]) -> None:
    assert list(SCHEMAS[schema].iter_errors(document)) != []


@pytest.mark.parametrize(
    "schema", ["pipelines.schema.json", "pipelines.patch.schema.json"]
)
def test_a_scalar_option_may_bind_a_parameter(schema: str) -> None:
    document = pipeline_document(stride_fraction={"parameter": "stride"})

    assert list(SCHEMAS[schema].iter_errors(document)) == []


def test_a_pipeline_without_steps_is_flagged_but_a_patch_may_omit_them() -> None:
    document = {"inputs": {"slide": {"type": "slide"}}}

    assert list(SCHEMAS["pipelines.schema.json"].iter_errors(document)) != []
    assert list(SCHEMAS["pipelines.patch.schema.json"].iter_errors(document)) == []


@pytest.mark.parametrize(
    "change",
    [
        {"steps": pipeline_document(stride_fraction={"parameter": 1})["steps"]},
        {"steps": pipeline_document(stride_fraction={"name": "stride"})["steps"]},
        {"steps": [{"foo": "bar"}]},
        {"steps": [{"step": "tissue_otsu", "keep_as": "Bad-Name"}]},
        {"steps": [{"step": "tissue_otsu", "from": {"slide": 3}}]},
        {
            "steps": [
                {"foreach": {"step": "tiles"}, "do": [{"model": "m1", "from": {}}]}
            ]
        },
        {"inputs": {"slide": {}}},
        {"parameters": {"stride": {}}},
        {"parameters": {"stride": {"default": 0.5, "min": 0}}},
    ],
    ids=[
        "number",
        "wrong key",
        "step of neither form",
        "bad kept name",
        "a binding that is no name",
        "a binding inside a loop",
        "an input without a type",
        "no default",
        "extra key",
    ],
)
def test_a_malformed_parameter_or_binding_is_flagged(change: dict[str, Any]) -> None:
    document = pipeline_document() | change

    assert list(SCHEMAS["pipelines.schema.json"].iter_errors(document)) != []
