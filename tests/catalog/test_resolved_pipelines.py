"""Resolving a pipeline for one run, and reading that document back on the runner."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from model_service.catalog.pipelines import (
    load_resolved,
    resolve_run,
)
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from model_service.catalog import Catalog


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    root = tmp_path / "catalog"
    write(root, "models/m1.yaml", model_file())
    write(
        root,
        "pipelines/a1.yaml",
        """
        summary: Scores tiles.
        inputs:
          slide: {type: slide, description: The slide.}
        parameters:
          stride_fraction: {default: 0.5}
          min_valid_fraction: {default: 0.0}
        steps:
          - foreach:
              step: tiles
              from: {slide: slide}
              tile_size: 64
              mpp: 0.5
              stride_fraction: {parameter: stride_fraction}
              min_valid_fraction: {parameter: min_valid_fraction}
            do: [{model: m1}]
            combine: {step: stitch}
            publish: heatmap
        """,
    )
    return load_catalog(root, registry=REGISTRY)


def test_a_run_resolves_every_option_and_names_its_models(
    catalog: Catalog,
) -> None:
    resolved = resolve_run(catalog, "a1", {"stride_fraction": 0.25})
    m1 = catalog.models["m1"]

    assert resolved.document["parameters"] == {
        "stride_fraction": 0.25,
        "min_valid_fraction": 0.0,
    }
    assert resolved.document["inputs"] == {
        "slide": {"type": "slide", "required": True, "description": "The slide."}
    }
    assert resolved.document["steps"] == [
        {
            "foreach": {
                "step": "tiles",
                "from": {"slide": "slide"},
                "tile_size": 64,
                "mpp": 0.5,
                "stride_fraction": 0.25,
                "min_valid_fraction": 0.0,
                "edge_tiles": "keep",
            },
            "do": [{"model": "m1"}],
            "combine": {"step": "stitch"},
            "publish": "heatmap",
        }
    ]
    assert set(resolved.document) == {
        "id",
        "summary",
        "parameters",
        "inputs",
        "steps",
        "published",
        "models",
        "digest",
    }
    assert resolved.document["models"] == {
        "m1": {"digest": m1.digest, "declaration": m1.declaration}
    }
    assert resolved.pipeline.parameter_values()["stride_fraction"] == 0.25


def test_the_runner_reads_back_exactly_what_was_resolved(catalog: Catalog) -> None:
    resolved = resolve_run(catalog, "a1", {"min_valid_fraction": 0.5})

    loaded = load_resolved(copy.deepcopy(resolved.document), registry=REGISTRY)

    assert loaded.document == resolved.document
    assert loaded.digest == resolved.digest
    assert loaded.document["parameters"] == {
        "stride_fraction": 0.5,
        "min_valid_fraction": 0.5,
    }
    assert loaded.model_digests == {"m1": catalog.models["m1"].digest}


def test_the_digest_follows_parameters_and_models(
    catalog: Catalog, tmp_path: Path
) -> None:
    default = resolve_run(catalog, "a1")
    tuned = resolve_run(catalog, "a1", {"stride_fraction": 0.25})
    write(
        tmp_path / "catalog",
        "models/m1.yaml",
        model_file().replace("max_size: 8", "max_size: 4"),
    )
    other_model = resolve_run(
        load_catalog(tmp_path / "catalog", registry=REGISTRY), "a1"
    )

    assert len({default.digest, tuned.digest, other_model.digest}) == 3
    assert resolve_run(catalog, "a1").digest == default.digest


def test_the_runner_reads_back_a_model_that_takes_another_models_output(
    tmp_path: Path,
) -> None:
    root = tmp_path / "catalog"
    write(
        root,
        "models/encoder.yaml",
        model_file(output="type: embedding, summaries: [a], shape: [1, 4]"),
    )
    write(
        root,
        "models/classifier.yaml",
        model_file(input="type: embedding, shape: [1, 4]"),
    )
    write(
        root,
        "pipelines/a1.yaml",
        """
        inputs: {slide: {type: slide}}
        steps:
          - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5}
            do: [{model: encoder}, {model: classifier}]
            combine: {step: stitch}
            publish: heatmap
        """,
    )
    resolved = resolve_run(load_catalog(root, registry=REGISTRY), "a1")

    loaded = load_resolved(copy.deepcopy(resolved.document), registry=REGISTRY)

    assert (
        loaded.pipeline.models["classifier"].takes
        == resolved.pipeline.models["classifier"].takes
    )
