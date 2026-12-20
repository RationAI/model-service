"""`stack`: an embedding table built from a split's grid and the producing model.

Random features are stacked over cuts of a slide and the file is read back
through the `embedding_table` reader; the exact tables of the catalog's
pipelines are pinned by the golden outputs.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from components import Items, Placement, Producer, Value
from components.gathers.stack import Stack
from components.splits.tiles import Tiles
from components.value_types import table as embedding_table
from tests.components.helpers.splitting import run_split


if TYPE_CHECKING:
    from collections.abc import Sequence

    from components import Grid, Key


def features_for(count: int, row: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((count, *row)).astype(np.float32)


def a_stack() -> Stack:
    built = Stack.from_options({})
    assert isinstance(built, Stack)
    return built


def stacked(
    tmp_path: Path,
    grid: Grid,
    keys: Sequence[Key],
    placements: Sequence[Placement],
    features: np.ndarray,
    summaries: tuple[str, ...],
    chunk: int = 5,
) -> embedding_table.EmbeddingTable:
    """Run `stack` over the features in chunks and read back what it writes."""
    stack = a_stack()
    producer = Producer("fake-model", summaries)
    path = tmp_path / "embeddings.h5"
    stack.open(
        grid,
        Value(type="embedding", dtype="float32", shape=features.shape[1:]),
        producer,
    )
    for i in range(0, len(features), chunk):
        stack.add(
            Items(
                tuple(keys[i : i + chunk]),
                features[i : i + chunk],
                tuple(placements[i : i + chunk]),
            )
        )
    result = stack.close()
    try:
        embedding_table.write_item(path, result)
    finally:
        stack.release()
    return embedding_table.read(path)


def cut_and_stack(
    tmp_path: Path,
    slide: Path,
    tile_options: dict[str, Any],
    summaries: tuple[str, ...],
    chunk: int = 5,
) -> embedding_table.EmbeddingTable:
    """Cut a slide with `tiles`, stack random features over the cut, read the file back."""
    cut = run_split(Tiles.from_options(tile_options), {"slide": slide})
    row = (len(summaries), 5)
    return stacked(
        tmp_path,
        cut.grid,
        cut.items.keys,
        cut.items.placements,
        features_for(len(cut.items), row),
        summaries,
        chunk,
    )


def assert_same_table(
    a: embedding_table.EmbeddingTable, b: embedding_table.EmbeddingTable
) -> None:
    assert a.header == b.header
    np.testing.assert_array_equal(a.coordinates, b.coordinates)
    np.testing.assert_array_equal(a.features, b.features)
    assert a.features.dtype == b.features.dtype


@pytest.mark.parametrize("summaries", [("tile",), ("global", "local_mean")])
@pytest.mark.parametrize(
    "tile_options",
    [
        {"tile_size": 64, "mpp": 0.5},
        {"tile_size": 32, "mpp": 0.5, "stride_fraction": 0.3125},
        {"tile_size": 300, "mpp": 0.5},
    ],
    ids=str,
)
def test_stack_writes_a_row_per_tile_with_the_grids_header_on_a_slide(
    tmp_path: Path,
    tissue_slide: Path,
    tile_options: dict[str, Any],
    summaries: tuple[str, ...],
) -> None:
    table = cut_and_stack(tmp_path, tissue_slide, tile_options, summaries)

    assert len(table.coordinates) > 0
    assert len(table.features) == len(table.coordinates)
    assert table.header.summary_names == summaries
    assert table.header.model_id == "fake-model"
    assert table.header.tile_size == tile_options["tile_size"]


@pytest.mark.parametrize(
    "tile_options",
    [
        {"tile_size": 256, "mpp": 0.25, "stride_fraction": 0.5},
        {"tile_size": 128, "mpp": 0.475, "stride_fraction": 0.375},
        {"tile_size": 64, "mpp": 4.0, "stride_fraction": 0.6875},
    ],
    ids=str,
)
def test_stack_writes_rows_in_grid_order_on_a_pyramid_with_glass(
    tmp_path: Path, pyramid: Path, tile_options: dict[str, Any]
) -> None:
    table = cut_and_stack(tmp_path, pyramid, tile_options, ("global", "local_mean"))

    # Grid order is row by row: y, then x.
    rows = [tuple(c[::-1]) for c in table.coordinates.tolist()]
    assert rows == sorted(rows)
    assert len(rows) > 0


def test_the_batch_size_does_not_change_the_table(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5}
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()

    by_one = cut_and_stack(tmp_path / "a", tissue_slide, options, ("t",), chunk=1)
    by_many = cut_and_stack(tmp_path / "b", tissue_slide, options, ("t",), chunk=100)

    assert_same_table(by_one, by_many)


def test_a_slide_of_glass_gives_an_empty_table_with_its_header(
    tmp_path: Path, tissue_slide: Path
) -> None:
    options = {"tile_size": 64, "mpp": 0.5}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})
    table = stacked(
        tmp_path, cut.grid, [], [], np.zeros((0, 2, 5), np.float32), ("a", "b")
    )

    assert len(table.coordinates) == 0
    assert table.features.shape == (0, 2, 0)
    assert table.header.model_id == "fake-model"
    assert table.header.summary_names == ("a", "b")
    assert table.header.tile_size == 64


def test_the_result_is_one_table_file_placed_over_the_level_holding_its_rows(
    tmp_path: Path, pyramid: Path
) -> None:
    options = {"tile_size": 256, "mpp": 0.475, "stride_fraction": 0.5}
    cut = run_split(Tiles.from_options(options), {"slide": pyramid})
    stack = a_stack()
    features = features_for(len(cut.items), (1, 4))

    stack.open(
        cut.grid,
        Value(type="embedding", dtype="float32", shape=(1, 4)),
        Producer("m", ("s",)),
    )
    stack.add(
        Items(
            cut.items.keys,
            features,
            cut.items.placements,
        )
    )
    result = stack.close()
    try:
        assert len(result) == 1
        assert result.keys == ((),)
        assert result.placements[0] == cut.grid.source
        assert (cut.grid.source.width, cut.grid.source.height) == (1600, 1200)
        table = embedding_table.read(result.values[0].path)
        np.testing.assert_array_equal(table.features, features)
        assert table.coordinates.tolist() == [[k[-1], k[-2]] for k in cut.items.keys]
    finally:
        stack.release()


def test_release_removes_the_table_file(tissue_slide: Path) -> None:
    options = {"tile_size": 64, "mpp": 0.5}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})
    stack = a_stack()

    stack.open(
        cut.grid,
        Value(type="embedding", dtype="float32", shape=(1, 4)),
        Producer("m", ("s",)),
    )
    stack.add(
        Items(
            cut.items.keys,
            features_for(len(cut.items), (1, 4)),
            cut.items.placements,
        )
    )
    table = stack.close().values[0].path
    assert table.exists()
    stack.release()

    assert not table.exists()


def tables_in_the_temp_folder() -> set[Path]:
    return set(Path(tempfile.gettempdir()).glob("*.h5"))


def test_a_header_the_file_cannot_hold_leaves_no_file(tissue_slide: Path) -> None:
    options = {"tile_size": 64, "mpp": 0.5}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})
    unstorable = Producer("m", ("a\x00b",))
    before = tables_in_the_temp_folder()

    with pytest.raises(ValueError, match="NULL"):
        a_stack().open(
            cut.grid, Value(type="embedding", dtype="float32", shape=(1, 4)), unstorable
        )

    assert tables_in_the_temp_folder() <= before


def an_open_stack(
    tissue_slide: Path, summaries: tuple[str, ...] = ("s",)
) -> tuple[Stack, Items]:
    options = {"tile_size": 64, "mpp": 0.5}
    cut = run_split(Tiles.from_options(options), {"slide": tissue_slide})
    stack = a_stack()
    stack.open(
        cut.grid,
        Value(type="embedding", dtype="float32", shape=(1, 4)),
        Producer("m", summaries),
    )
    return stack, cut.items


def test_tiles_must_arrive_in_key_order(tissue_slide: Path) -> None:
    stack, items = an_open_stack(tissue_slide)
    stack.add(Items(items.keys[3:6], features_for(3, (1, 4)), items.placements[3:6]))

    with pytest.raises(ValueError, match="key order"):
        stack.add(
            Items(items.keys[0:3], features_for(3, (1, 4)), items.placements[0:3])
        )
    stack.release()


def test_features_that_change_shape_between_tiles_are_refused(
    tissue_slide: Path,
) -> None:
    stack, items = an_open_stack(tissue_slide)
    stack.add(Items(items.keys[:2], features_for(2, (1, 4)), items.placements[:2]))

    with pytest.raises(embedding_table.RowShapeError):
        stack.add(
            Items(items.keys[2:4], features_for(2, (1, 6)), items.placements[2:4])
        )
    stack.release()


def test_features_that_are_not_one_vector_per_summary_are_refused(
    tissue_slide: Path,
) -> None:
    stack, items = an_open_stack(tissue_slide, ("a", "b"))

    with pytest.raises(embedding_table.RowShapeError):
        stack.add(Items(items.keys[:2], features_for(2, (1, 4)), items.placements[:2]))
    stack.release()


def test_stack_refuses_embeddings_no_model_made() -> None:
    embeddings = Value(type="embedding", dtype="float32", shape=(1, 4))

    assert a_stack().check(embeddings, None) is not None
    assert a_stack().check(embeddings, Producer("m", ("s",))) is None
