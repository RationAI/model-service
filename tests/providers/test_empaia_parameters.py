"""Standalone parameters: declared in the EAD as primitives, read when a job is admitted."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from components import EmpaiaGatewayError
from model_service.catalog import CatalogInvalid
from model_service.providers.empaia.parameters import (
    parameter_fragment,
    read_parameter,
)
from tests.support.catalogs import load_catalog
from tests.support.empaia_fixtures import StrictGateway
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from pathlib import Path

    from model_service.contracts.json_values import JsonValue


class InputGateway(StrictGateway):
    """A job whose inputs answer with fixed data."""

    def __init__(self, inputs: dict[str, JsonValue]) -> None:
        self.inputs = inputs

    async def get_input_data(self, name: str) -> JsonValue:
        return self.inputs[name]


@pytest.mark.parametrize(
    ("json_type", "primitive"),
    [
        ("boolean", "bool"),
        ("integer", "integer"),
        ("number", "float"),
        ("string", "string"),
    ],
)
def test_a_scalar_parameter_is_declared_as_its_primitive(
    json_type: str, primitive: str
) -> None:
    schema = {"type": json_type, "description": "How far tiles overlap."}

    fragment = parameter_fragment("stride", schema)

    assert fragment == {"type": primitive, "description": "How far tiles overlap."}


def test_a_parameter_that_is_no_scalar_has_no_ead_entry() -> None:
    with pytest.raises(ValueError, match="'levels' is not a bool, number or string"):
        parameter_fragment("levels", {"type": "array", "description": "Levels."})


@pytest.mark.parametrize(
    "data",
    [{"type": "rectangle", "value": 1}, "0.25", {"value": 0.25}],
)
def test_a_job_input_that_is_no_primitive_refuses_the_job(data: JsonValue) -> None:
    gateway = InputGateway({"stride": data})

    with pytest.raises(
        EmpaiaGatewayError, match="'stride' is not a primitive"
    ) as raised:
        asyncio.run(read_parameter(gateway, "stride"))

    assert not raised.value.retryable


def test_primitive_is_no_input_type(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    write(root, "models/m1.yaml", model_file())
    write(
        root,
        "pipelines/a1.yaml",
        """
        parameters:
          stride_fraction: {default: 0.5}
        steps:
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
            inputs:
              slide: {type: primitive}
            outputs:
              heatmap: {type: continuous_pixelmap}
        """,
    )

    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)

    (error,) = raised.value.errors
    assert error.path == "providers.empaia.inputs.slide.type"
    assert error.what == "0 converters take EMPAIA type `primitive`"
