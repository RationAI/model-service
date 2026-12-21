"""Pipeline parameters: declared with a default, bound to options and checked."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from components import InvalidInvocation
from model_service.catalog import CatalogInvalid
from model_service.catalog.pipelines import InvalidParameters, resolve_run
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, step_option, write


if TYPE_CHECKING:
    from model_service.catalog import CatalogError
    from model_service.catalog.pipelines import Pipeline
    from model_service.contracts.json_values import JsonValue


FILE = "catalog/pipelines/a1.yaml"

STRIDE = """
    inputs: {slide: {type: slide}}
    parameters:
      stride: {default: 0.5}
    steps:
      - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5, stride_fraction: {parameter: stride}}
        do: [{model: m1}]
        combine: {step: stitch}
        publish: heatmap
"""

MEAN = """
    inputs: {slide: {type: slide}}
    parameters:
      p: {default: 1}
    steps:
      - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5}
        do: [{step: mean_intensity, channels: {parameter: p}, scale: {parameter: p}}]
        combine: {step: stitch}
        publish: t
"""

TWO_TILINGS = """
    inputs: {slide: {type: slide}}
    parameters:
      first: {default: 0.5}
      second: {default: 1.0}
    steps:
      - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5, stride_fraction: {parameter: first}}
        do: [{model: m1}]
        combine: {step: stitch}
        keep_as: scores
      - {step: threshold, from: {scores: scores}, keep_as: found}
      - foreach: {step: tiles, from: {slide: slide, masks: [found]}, tile_size: 8, mpp: 32, stride_fraction: {parameter: second}}
        do: [{model: scores-model}]
        combine: {step: stitch}
        publish: heatmap
"""
SHARED = TWO_TILINGS.replace("{parameter: second}", "{parameter: first}").replace(
    "      second: {default: 1.0}\n", ""
)


def option(resolved: Pipeline, step: int, name: str) -> Any:
    steps: list[JsonValue] = [bound.entry.spelled_out() for bound in resolved.steps]
    return step_option({"steps": steps}, step, name)


def stride(resolved: Pipeline, step: int) -> Any:
    return option(resolved, step, "stride_fraction")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    write(catalog, "models/m1.yaml", model_file())
    return catalog


def pipeline(root: Path, text: str) -> Pipeline:
    write(root, "pipelines/a1.yaml", text)
    return load_catalog(root, registry=REGISTRY).pipelines["a1"]


def errors(root: Path, text: str) -> list[CatalogError]:
    write(root, "pipelines/a1.yaml", text)
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return raised.value.errors


def test_a_bound_option_takes_its_parameters_default(root: Path) -> None:
    resolved = pipeline(root, STRIDE.replace("0.5}", "0.25}"))

    assert stride(resolved, 0) == 0.25
    assert resolved.parameter_values() == {"stride": 0.25}


def test_a_parameter_takes_its_schema_from_the_option_it_is_bound_to(
    root: Path,
) -> None:
    (stride,) = pipeline(root, STRIDE).parameters.values()

    assert stride.default == 0.5
    assert stride.schema["type"] == "number"
    assert (stride.schema["minimum"], stride.schema["maximum"]) == (0.0625, 1)
    assert stride.schema["description"].startswith("How far apart tiles are")


def test_a_caller_sets_parameters_by_name_and_nothing_else(root: Path) -> None:
    original = pipeline(root, STRIDE)

    tuned = original.with_parameters({"stride": 1.0})

    assert stride(tuned, 0) == 1.0
    assert tuned.parameter_values() == {"stride": 1.0}
    assert stride(original, 0) == 0.5
    with pytest.raises(InvalidParameters) as raised:
        original.with_parameters({"tile_size": 128})
    assert "tile_size" in str(raised.value) and "stride" in str(raised.value)


def test_a_value_the_options_cross_field_check_refuses_names_the_parameter(
    root: Path,
) -> None:
    write(
        root,
        "models/m1.yaml",
        model_file(input="type: image, dtype: float32, shape: [3, 64, 64], mpp: 0.5"),
    )
    resolved = pipeline(root, SOURCE_OF_NORMALISATION)

    with pytest.raises(InvalidParameters, match=r"source; .*steps\[0\]\.do\[0\]"):
        resolved.with_parameters({"source": None})


def test_a_run_never_records_a_value_that_did_not_run(root: Path) -> None:
    write(
        root,
        "models/m1.yaml",
        model_file(input="type: image, dtype: float32, shape: [3, 64, 64], mpp: 0.5"),
    )
    write(root, "pipelines/a1.yaml", SOURCE_OF_NORMALISATION)
    catalog = load_catalog(root, registry=REGISTRY)

    with pytest.raises(InvalidInvocation, match="source"):
        resolve_run(catalog, "a1", {"source": None})
    assert resolve_run(catalog, "a1").document["parameters"] == {"source": "imagenet"}


def test_a_value_that_fails_a_bound_option_names_the_parameter(root: Path) -> None:
    with pytest.raises(InvalidParameters, match="stride"):
        pipeline(root, STRIDE).with_parameters({"stride": 2})


@pytest.mark.parametrize("value", ["0.5", True], ids=["string", "bool"])
def test_a_value_is_taken_as_sent_without_conversion(root: Path, value: object) -> None:
    with pytest.raises(InvalidParameters, match="stride"):
        pipeline(root, STRIDE).with_parameters({"stride": value})


SOURCE_OF_NORMALISATION = """
    inputs: {slide: {type: slide}}
    parameters:
      source: {default: imagenet}
    steps:
      - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5}
        do: [{step: normalize, preset: {parameter: source}}, {model: m1}]
        combine: {step: stitch}
        publish: heatmap
"""

TILE_SIZE = """
    inputs: {slide: {type: slide}}
    parameters:
      tile: {default: 64}
    steps:
      - foreach: {step: tiles, from: {slide: slide}, tile_size: {parameter: tile}, mpp: 0.5}
        do: [{model: m1}]
        combine: {step: stitch}
        publish: heatmap
"""

MODE = """
    inputs: {slide: {type: slide}}
    parameters:
      choice: {default: a}
    steps:
      - {step: pass_slide, from: {value: slide}, mode: {parameter: choice}, keep_as: passed}
      - foreach: {step: tiles, from: {slide: passed}, tile_size: 64, mpp: 0.5}
        do: [{model: m1}]
        combine: {step: stitch}
        publish: heatmap
"""


def test_a_value_the_model_does_not_take_is_refused_by_the_load_checks(
    root: Path,
) -> None:
    with pytest.raises(InvalidParameters, match=r"tile; .*steps\[0\]\.do\[0\]: .*m1"):
        pipeline(root, TILE_SIZE).with_parameters({"tile": 128})


def test_an_odd_tile_size_with_the_default_stride_is_refused_at_load(
    root: Path,
) -> None:
    (error,) = errors(
        root,
        """
    inputs: {slide: {type: slide}}
    steps:
      - foreach: {step: tiles, from: {slide: slide}, tile_size: 101, mpp: 0.5}
        do: [{model: m1}]
        combine: {step: stitch}
        publish: heatmap
""",
    )

    assert (error.file, error.path) == (FILE, "steps[0].foreach.stride_fraction")
    assert error.hint


def test_an_enumeration_option_binds_and_its_default_is_checked(root: Path) -> None:
    loaded = pipeline(root, MODE)
    assert option(loaded, 0, "mode") == "a"
    assert str(
        errors(root, MODE.replace("{default: a}", "{default: maybe}"))[0]
    ).startswith(f"{FILE}:parameters.choice.default: `maybe` is invalid")


def test_a_default_an_environment_patch_sets_is_reported_in_the_patch(
    root: Path,
) -> None:
    write(root, "pipelines/a1.yaml", STRIDE)
    write(
        root.parent,
        "environments/test-env/pipelines/a1.yaml",
        "parameters: {stride: {default: 2}}\n",
    )

    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, root.parent / "environments" / "test-env", registry=REGISTRY)

    (error,) = [str(e) for e in raised.value.errors]
    assert error.startswith(
        "environments/test-env/pipelines/a1.yaml:parameters.stride.default: "
        "`2` is invalid"
    )
    assert error.endswith("Hint: change the default")


def test_the_default_is_kept_beside_the_effective_value(root: Path) -> None:
    tuned = pipeline(root, STRIDE).with_parameters({"stride": 1.0})

    assert tuned.parameters["stride"].default == 0.5
    assert tuned.parameters["stride"].value == 1.0


def test_the_parameters_schema_describes_the_parameters_a_run_may_send(
    root: Path,
) -> None:
    schema = pipeline(root, STRIDE).parameters_schema()

    assert schema["additionalProperties"] is False
    assert schema["properties"]["stride"]["default"] == 0.5
    assert schema["properties"]["stride"]["maximum"] == 1


@pytest.mark.parametrize(
    ("text", "paths", "named"),
    [
        pytest.param(
            STRIDE.replace("{parameter: stride}", "0.5"),
            ["parameters.stride"],
            ["stride"],
            id="a parameter bound nowhere",
        ),
        pytest.param(
            STRIDE.replace("{parameter: stride}", "{parameter: strid}"),
            ["steps[0].foreach.stride_fraction.parameter"],
            ["strid", "stride"],
            id="a binding to an undeclared parameter",
        ),
        pytest.param(
            STRIDE.replace("step: tiles", "step: tilez"),
            ["steps[0].foreach.step"],
            ["tilez"],
            id="a misspelt component whose options bind",
        ),
        pytest.param(
            STRIDE.replace("{default: 0.5}", "{default: 2}"),
            ["parameters.stride.default"],
            ["2"],
            id="a default that fails the bound option",
        ),
        pytest.param(
            STRIDE.replace("{default: 0.5}", "{}"),
            ["parameters.stride.default"],
            [],
            id="a parameter without a default",
        ),
        pytest.param(
            MEAN,
            ["steps[0].do[0].scale"],
            ["channels", "scale"],
            id="bound options with different schemas",
        ),
        pytest.param(
            STRIDE.replace("{parameter: stride}", "{parameter: stride, default: 1}"),
            ["steps[0].foreach.stride_fraction.default"],
            ["default"],
            id="a binding with more than a parameter name",
        ),
    ],
)
def test_a_parameter_mistake_is_reported_where_it_is(
    root: Path, text: str, paths: list[str], named: list[str]
) -> None:
    found = errors(root, text)

    assert [(e.file, e.path) for e in found] == [(FILE, path) for path in paths]
    assert all(n in f"{e.what} {e.hint}" for e in found for n in named)


def test_an_option_the_component_does_not_have_cannot_be_bound(root: Path) -> None:
    found = errors(root, STRIDE.replace("stride_fraction", "stride_frac"))

    assert str(found[0]).startswith(
        f"{FILE}:steps[0].foreach.stride_frac: unknown option"
    )


@pytest.fixture
def two_tilings_root(root: Path) -> Path:
    write(
        root,
        "models/scores-model.yaml",
        model_file(8, 32),
    )
    return root


def test_two_tiling_steps_bound_to_separate_parameters_are_set_separately(
    two_tilings_root: Path,
) -> None:
    resolved = pipeline(two_tilings_root, TWO_TILINGS)

    tuned = resolved.with_parameters({"second": 0.25})

    assert (stride(tuned, 0), stride(tuned, 2)) == (0.5, 0.25)
    assert tuned.parameter_values() == {"first": 0.5, "second": 0.25}


def test_two_tiling_steps_bound_to_one_parameter_are_set_together(
    two_tilings_root: Path,
) -> None:
    resolved = pipeline(two_tilings_root, SHARED)

    tuned = resolved.with_parameters({"first": 0.25})

    assert (stride(tuned, 0), stride(tuned, 2)) == (0.25, 0.25)
