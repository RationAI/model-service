"""The catalog loader: a resolved catalog or every error in the standard format.

Test-only components stand in for the real ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from model_service.catalog import (
    Catalog,
    CatalogInvalid,
    environments,
)
from model_service.registry import Registry
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import write


if TYPE_CHECKING:
    from pathlib import Path

    from model_service.catalog import CatalogError
    from model_service.catalog.models import Model


REGISTRY = Registry.scan("tests.support.components")

MODEL = """
    loader: {use: local_file, path: w.onnx}
    runtime: {use: constant, value: 0.5, threads: 4}
    post: [{use: mean_intensity, channels: 2}]
    input: {type: image, shape: [3, 8, 8], mpp: 0.5}
    output: {type: scores, shape: [2, 1, 1]}
    batching: {max_size: 8, wait_s: 0}
    resources: {memory_gib: 1}
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    (catalog / "models").mkdir(parents=True)
    (catalog / "pipelines").mkdir()
    (tmp_path / "environments" / "test-env").mkdir(parents=True)
    return catalog


def load(root: Path, environment: str | None = None) -> Catalog:
    folder = root.parent / "environments" / environment if environment else None
    return load_catalog(root, folder, registry=REGISTRY)


def errors(root: Path, environment: str | None = None) -> list[CatalogError]:
    with pytest.raises(CatalogInvalid) as raised:
        load(root, environment)
    return raised.value.errors


def where(found: list[CatalogError]) -> list[tuple[str, str]]:
    return [(error.file, error.path) for error in found]


def model(catalog: Catalog, model_id: str = "m1") -> Model:
    return catalog.models[model_id]


def test_an_empty_catalog_loads_for_the_base_and_every_environment(
    root: Path,
) -> None:
    assert [p.name for p in environments(root.parent / "environments")] == ["test-env"]
    for environment in [None, "test-env"]:
        catalog = load(root, environment)
        assert (catalog.models, catalog.pipelines) == ({}, {})


def test_a_document_resolves_its_components_with_their_options(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)

    resolved = model(load(root))

    assert resolved.input.shape == (3, 8, 8)
    assert resolved.runtime.name == "constant"
    assert resolved.runtime.options.value == 0.5  # type: ignore[attr-defined]
    assert resolved.post[0].options.channels == 2  # type: ignore[attr-defined]


def test_every_mistake_in_every_file_is_reported_in_one_load(root: Path) -> None:
    write(
        root,
        "models/a.yaml",
        MODEL.replace("path: w.onnx", "").replace("value: 0.5", "valu: 0.5"),
    )
    write(
        root,
        "models/b.yaml",
        MODEL.replace("mpp: 0.5", "mpp: -1")
        .replace("value: 0.5", "value: 1.5")
        .replace("channels: 2", "channels: 5"),
    )

    found = errors(root)

    assert where(found) == [
        ("catalog/models/a.yaml", "loader.path"),
        ("catalog/models/a.yaml", "runtime.valu"),
        ("catalog/models/b.yaml", "input.mpp"),
        ("catalog/models/b.yaml", "runtime.value"),
        ("catalog/models/b.yaml", "post[0].channels"),
    ]
    assert all(error.hint for error in found)


def test_an_unknown_component_lists_what_fits_the_slot(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL.replace("use: constant", "use: konstant"))

    (error,) = errors(root)
    assert (error.file, error.path) == ("catalog/models/m1.yaml", "runtime.use")
    assert "konstant" in error.what and "`constant`" in error.hint


def test_a_component_in_the_wrong_slot_is_refused_with_a_hint(root: Path) -> None:
    write(
        root,
        "models/m1.yaml",
        MODEL.replace(
            "{use: constant, value: 0.5, threads: 4}", "{use: mean_intensity}"
        ),
    )

    (error,) = errors(root)
    assert (error.file, error.path) == ("catalog/models/m1.yaml", "runtime.use")
    assert "mean_intensity" in error.what and "pre:" in error.hint


def test_an_item_transform_in_a_model_says_where_it_belongs(root: Path) -> None:
    write(
        root,
        "models/m1.yaml",
        MODEL.replace("{use: mean_intensity, channels: 2}", "{use: pass_slide}"),
    )

    (error,) = errors(root)
    assert (error.file, error.path) == ("catalog/models/m1.yaml", "post[0].use")
    assert "pass_slide" in error.what and "steps:" in error.hint


def test_a_loader_in_a_pipeline_says_where_it_belongs(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)
    write(
        root,
        "pipelines/p1.yaml",
        "inputs: {slide: {type: slide}}\n"
        "steps: [{step: slow_tiles, from: {slide: slide}}, {step: local_file}]\n",
    )

    error = next(e for e in errors(root) if e.file == "catalog/pipelines/p1.yaml")
    assert error.path == "steps[1].step"
    assert "local_file" in error.what and "loader:" in str(error)


def test_a_missing_component_and_a_bare_name_are_errors(root: Path) -> None:
    write(
        root,
        "models/m1.yaml",
        MODEL.replace("loader: {use: local_file, path: w.onnx}", "").replace(
            "{use: constant, value: 0.5, threads: 4}", "constant"
        ),
    )

    _, missing, bare = errors(root)
    assert where([missing, bare]) == [
        ("catalog/models/m1.yaml", "loader"),
        ("catalog/models/m1.yaml", "runtime"),
    ]
    assert "{use: constant}" in bare.hint


def test_a_bare_name_as_a_list_entry_is_not_pointed_at_a_mapping(root: Path) -> None:
    write(
        root,
        "models/m1.yaml",
        MODEL.replace("[{use: mean_intensity, channels: 2}]", "[mean_intensity]"),
    )

    error = errors(root)[0]
    assert (error.file, error.path) == ("catalog/models/m1.yaml", "post[0]")
    assert "{use: mean_intensity}" in error.hint


def test_an_environment_patch_overrides_only_what_it_names(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)
    write(
        root.parent,
        "environments/test-env/models/m1.yaml",
        "runtime: {value: 0.9}\n",
    )

    options = model(load(root, "test-env")).runtime.options

    assert (options.value, options.threads) == (0.9, 4)  # type: ignore[attr-defined]
    assert model(load(root)).runtime.options.value == 0.5  # type: ignore[attr-defined]


def test_a_null_in_a_patch_removes_the_key(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)
    write(root.parent, "environments/test-env/models/m1.yaml", "post: null\n")

    assert model(load(root, "test-env")).post == ()


def test_a_mistake_in_a_patched_value_names_the_patch_file(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)
    write(
        root.parent,
        "environments/test-env/models/m1.yaml",
        "runtime: {value: 7}\n",
    )

    assert where(errors(root, "test-env")) == [
        ("environments/test-env/models/m1.yaml", "runtime.value")
    ]


def test_a_patch_without_a_base_file_is_an_error(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)
    write(
        root.parent,
        "environments/test-env/models/m2.yaml",
        "runtime: {value: 0.9}\n",
    )

    (error,) = errors(root, "test-env")
    assert (error.file, error.path) == ("environments/test-env/models/m2.yaml", "")
    assert "m1.yaml" in error.fits


def test_a_patch_outside_the_patch_folders_is_an_error(root: Path) -> None:
    write(root.parent, "environments/test-env/model/m1.yaml", "post: null\n")
    write(root.parent, "environments/test-env/values.yaml", "workers: []\n")
    write(root.parent, "environments/test-env/workers/cpu.yaml", "groupName: cpu\n")

    assert where(errors(root, "test-env")) == [
        ("environments/test-env/model/m1.yaml", "")
    ]


def test_an_unknown_environment_is_an_error(root: Path) -> None:
    assert where(errors(root, "prod")) == [("environments/prod", "")]


@pytest.mark.parametrize(
    ("name", "text", "named"),
    [
        (
            "models/m1.yaml",
            "input: {type: image, shape: [3, 8, 8]}\nruntime: use: constant\n",
            "line 2",
        ),
        ("models/m1.yaml", "- 8\n", ""),
        ("models/My Model.yaml", MODEL, "My Model"),
        ("modelz/m1.yaml", MODEL, ""),
        ("models/m1.yml", MODEL, ""),
    ],
)
def test_files_that_cannot_be_read_as_documents_are_errors(
    root: Path, name: str, text: str, named: str
) -> None:
    write(root, name, text)

    (error,) = errors(root)
    assert (error.file, error.path) == (f"catalog/{name}", "")
    assert named in error.what


def test_a_pipeline_calling_a_broken_model_gets_no_second_error(root: Path) -> None:
    write(root, "models/m1.yaml", MODEL)
    write(root, "models/broken.yaml", "input: {type: image, shape: [3, 8, 8]}\n")
    pipeline = """
        inputs: {{slide: {{type: slide}}}}
        steps:
          - foreach: {{step: slow_tiles, from: {{slide: slide}}}}
            do: [{{model: {model}}}]
            combine: {{step: logged_stitch}}
            publish: scores
    """
    write(root, "pipelines/on-broken.yaml", pipeline.format(model="broken"))
    write(root, "pipelines/unknown.yaml", pipeline.format(model="m9"))

    (error,) = [e for e in errors(root) if e.file.startswith("catalog/pipelines/")]
    assert (error.file, error.path) == (
        "catalog/pipelines/unknown.yaml",
        "steps[0].do[0].model",
    )
    assert "m9" in error.what


def test_a_file_that_is_not_utf8_is_an_error(root: Path) -> None:
    (root / "models" / "m1.yaml").write_bytes(b"input: 8\nname: caf\xe9\n")

    (error,) = errors(root)
    assert (error.file, error.path) == ("catalog/models/m1.yaml", "")
    assert "line 2" in error.what


def test_a_folder_named_like_a_document_is_an_error(root: Path) -> None:
    (root / "models" / "m1.yaml").mkdir()

    assert where(errors(root)) == [("catalog/models/m1.yaml", "")]
