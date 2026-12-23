"""The control plane's catalog, read from the directory the chart's ConfigMap mounts."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from model_service.composition.catalog import SECTIONS
from model_service.control_plane.catalog_files import CatalogError, read_catalog
from model_service.control_plane.catalog_mount import MountedCatalog
from tests.support.model_documents import model_document


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from model_service.catalog import Catalog
    from model_service.catalog.pipelines.section import PipelineSection


SMALL = model_document()
SCORES = {**SMALL, "output": {"type": "scores", "shape": [1, 1, 1]}}
HEATMAP: dict[str, Any] = {
    "inputs": {"slide": {"type": "slide"}},
    "steps": [
        {
            "foreach": {
                "step": "tiles",
                "from": {"slide": "slide"},
                "tile_size": 64,
                "mpp": 0.5,
            },
            "do": [{"model": "scores"}],
            "combine": {"step": "stitch"},
            "publish": "heatmap",
        }
    ],
    "providers": {
        "empaia": {
            "name": "Heatmap",
            "name_short": "Heatmap",
            "description": "Scores each tile into a heatmap.",
            "modes": {"standalone": None},
            "outputs": {"heatmap": {"type": "continuous_pixelmap"}},
        }
    },
}


def mount(
    directory: Path,
    served: dict[str, Any],
    pipelines: dict[str, Any] | None = None,
) -> Path:
    """Write the file the chart's catalog ConfigMap holds."""
    directory.mkdir(exist_ok=True)
    content = {"models": served, "pipelines": pipelines or {}}
    (directory / "catalog.json").write_text(json.dumps(content), encoding="utf-8")
    return directory


def model_ids(catalog: MountedCatalog) -> list[str]:
    return list(catalog.resolved.models)


def test_a_changed_catalog_is_picked_up_in_place(tmp_path: Path) -> None:
    directory = mount(tmp_path / "mount", {"small": SMALL})
    catalog = MountedCatalog(directory)

    unchanged = catalog.refresh()
    mount(directory, {"small": SMALL, "scores": SCORES})
    changed = catalog.refresh()

    assert (unchanged, changed) == (False, True)
    assert model_ids(catalog) == ["scores", "small"]
    assert catalog.status().status == "loaded"


def test_an_invalid_catalog_keeps_the_old_one_and_reports_why(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    directory = mount(tmp_path / "mount", {"small": SMALL})
    catalog = MountedCatalog(directory)

    mount(directory, {"small": model_document(tile_size=0)})
    with caplog.at_level(logging.ERROR):
        catalog.refresh()
    failed = catalog.status()
    mount(directory, {"other": SMALL})
    catalog.refresh()

    assert failed.status == "reload_failed"
    assert failed.error is not None
    assert "catalog/models/small.yaml:input" in failed.error
    assert "catalog/models/small.yaml:input" in caplog.text
    assert model_ids(catalog) == ["other"]
    assert catalog.status().status == "loaded"


def test_pipelines_load_beside_the_models_they_call(tmp_path: Path) -> None:
    directory = mount(
        tmp_path / "mount",
        {"scores": SCORES},
        pipelines={"heatmap": HEATMAP},
    )

    catalog = MountedCatalog(directory, SECTIONS)

    (pipeline,) = catalog.resolved.pipelines.values()
    assert pipeline.id == "heatmap"
    assert list(pipeline.models) == ["scores"]


def test_a_pipeline_naming_an_undeployed_model_names_it(
    tmp_path: Path,
) -> None:
    directory = mount(
        tmp_path / "mount", {"small": SMALL}, pipelines={"heatmap": HEATMAP}
    )

    with pytest.raises(CatalogError, match="no model `scores`"):
        MountedCatalog(directory)


async def until(condition: Callable[[], bool]) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition never held")


@pytest.mark.anyio
async def test_the_watcher_survives_a_failing_reload_and_reports_it(
    tmp_path: Path,
) -> None:
    broken = True

    def read(directory: Path, sections: Sequence[PipelineSection[Any]]) -> Catalog:
        # Say the temporary catalog can't be written: an OSError, not an invalid catalog.
        if broken and "other" in (directory / "catalog.json").read_text():
            raise OSError("no space left for the temporary catalog")
        return read_catalog(directory, sections)

    directory = mount(tmp_path / "mount", {"small": SMALL})
    catalog = MountedCatalog(directory, read=read)
    watcher = asyncio.create_task(catalog.watch(0.01))
    try:
        mount(directory, {"other": SMALL})
        await until(lambda: catalog.status().status == "reload_failed")
        failed = catalog.status()
        kept = model_ids(catalog)
        broken = False
        await until(lambda: catalog.status().status == "loaded")
    finally:
        watcher.cancel()

    assert failed.error
    assert kept == ["small"]
    assert model_ids(catalog) == ["other"]


@pytest.mark.anyio
async def test_a_stopped_watcher_is_reported(tmp_path: Path) -> None:
    catalog = MountedCatalog(mount(tmp_path / "mount", {"small": SMALL}))
    watcher = asyncio.create_task(catalog.watch(0.01))
    await asyncio.sleep(0.03)
    running = catalog.watcher_stopped

    watcher.cancel()
    await asyncio.gather(watcher, return_exceptions=True)

    assert (running, catalog.watcher_stopped) == (False, True)
