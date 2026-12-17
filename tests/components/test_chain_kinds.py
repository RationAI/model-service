"""What the kinds in a pipeline's chain declare: item counts, links, items and the run's artifacts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pytest

from components import (
    Gather,
    Grid,
    InvalidInvocation,
    Items,
    ItemTransform,
    Placement,
    RunContext,
    Split,
    Transform,
    Value,
)
from components.transforms.sigmoid import Sigmoid
from tests.components.helpers import fake_slide


if TYPE_CHECKING:
    from pathlib import Path

    from components import Cut, Producer


# Level 0 of a 256 x 256 slide at 0.5 µm/px.
LEVEL = Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5))


def test_a_transform_takes_whatever_count_it_follows_and_gives_it_back() -> None:
    sigmoid = Sigmoid.from_options({})
    assert isinstance(sigmoid, Sigmoid)
    for count in ("one", "many"):
        incoming = Value(type="scores", dtype="float32", shape=(1, 4, 4), count=count)

        contract = sigmoid.link(incoming)

        assert contract.takes.fits(incoming)
        assert contract.gives.count == count


def test_a_transform_maps_items_keeping_their_keys_and_placements(
    tmp_path: Path,
) -> None:
    sigmoid = Sigmoid.from_options({})
    assert isinstance(sigmoid, Sigmoid)
    placements = tuple(replace(LEVEL, x=i, width=4, height=4) for i in range(3))
    items = Items(
        ((0, 0), (0, 4), (0, 8)),
        np.zeros((3, 1, 4, 4), np.float32),
        placements,
    )
    with RunContext({}) as run:
        mapped = sigmoid.transform(items, run)

    assert mapped.keys == items.keys
    assert mapped.placements == placements
    np.testing.assert_allclose(mapped.values, 0.5)


def test_items_need_one_key_and_placement_per_value() -> None:
    placement = replace(LEVEL, width=4, height=4)

    with pytest.raises(ValueError, match="one each per item"):
        Items(((0,),), np.zeros((2, 4)), (placement, placement))
    items = Items.one(np.zeros((1, 4)), placement)
    with pytest.raises(ValueError, match="one each per item"):
        items.with_values(np.zeros((2, 1, 4)))


def test_one_item_made_of_a_memory_map_stays_that_memory_map(tmp_path: Path) -> None:
    mapped = np.lib.format.open_memmap(
        tmp_path / "map.npy", mode="w+", dtype=np.float32, shape=(1, 8, 8)
    )

    items = Items.one(mapped, replace(LEVEL, width=8, height=8), key=(3,))

    assert items.keys == ((3,),)
    assert items.values.shape == (1, 1, 8, 8)
    assert isinstance(items.values, np.memmap)
    assert items.values.base is not None
    mapped[0, 0, 0] = 7
    assert items.values[0, 0, 0, 0] == 7


def test_a_split_must_take_one_item_and_give_many() -> None:
    with pytest.raises(TypeError, match="is a split"):

        class Backwards(Split):
            name = "backwards"
            takes: ClassVar[Value] = Value(type="slide", dtype="object", count="many")
            gives: ClassVar[Value] = Value(
                type="image", dtype="uint8", shape=(3, 1, 1), count="one"
            )

            def cut(self, item: Items, run: RunContext) -> Cut:  # type: ignore[override]
                raise NotImplementedError


def test_a_gather_must_take_many_items_and_give_one() -> None:
    with pytest.raises(TypeError, match="is a gather"):

        class Backwards(Gather):
            name = "backwards"
            takes: ClassVar[Value] = Value(
                type="scores", dtype="float32", shape=(1, 1, 1), count="one"
            )
            gives: ClassVar[Value] = Value(
                type="scores", dtype="float32", shape=(1, 1, 1), count="many"
            )

            def open(self, grid: Grid, value: Value, producer: Producer | None) -> None:
                raise NotImplementedError

            def add(self, items: Items) -> None:
                raise NotImplementedError

            def close(self) -> Items:
                raise NotImplementedError


def test_a_transform_on_arrays_must_define_call() -> None:
    with pytest.raises(
        TypeError, match=r"define `__call__\(values\)`.*`ItemTransform`"
    ):

        class NoCall(Transform):
            name = "no_call"
            takes: ClassVar[Value] = Value(
                type="scores", dtype="float32", shape=(1, 1, 1)
            )
            gives: ClassVar[Value] = Value(
                type="scores", dtype="float32", shape=(1, 1, 1)
            )


def test_an_item_transform_must_define_transform() -> None:
    with pytest.raises(TypeError, match=r"NoTransform must define `transform`"):

        class NoTransform(ItemTransform):
            name = "no_transform"
            takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
            gives: ClassVar[Value] = Value(type="slide", dtype="object", count="one")


def test_an_item_transform_keeps_the_count() -> None:
    with pytest.raises(TypeError, match=r"must declare the same count"):

        class OneToMany(ItemTransform):
            name = "one_to_many"
            takes: ClassVar[Value] = Value(type="slide", dtype="object", count="one")
            gives: ClassVar[Value] = Value(type="slide", dtype="object", count="many")

            def transform(self, items: Items, run: RunContext) -> Items:
                return items


def test_a_transform_must_declare_what_it_takes_and_gives() -> None:
    with pytest.raises(TypeError, match=r"Silent.gives must be a Value"):

        class Silent(Transform):
            """Broken transform: declares what it takes but not what it gives."""

            name = "silent"
            takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=None)

            def __call__(self, values: np.ndarray) -> np.ndarray:
                return values


def test_the_run_opens_its_slide_only_when_asked(tmp_path: Path) -> None:
    with (
        RunContext({"slide": tmp_path / "missing.tiff"}) as run,
        pytest.raises(InvalidInvocation, match="not a readable slide"),
    ):
        run.slide()


@pytest.mark.parametrize("mpp", [None, "0", "-0.5", "inf"])
def test_a_slide_without_a_usable_mpp_is_refused(
    tmp_path: Path, mpp: str | None
) -> None:
    import pyvips

    image = pyvips.Image.new_from_array(np.full((256, 256, 3), 200, np.uint8))
    description = "Aperio Image Library v12.0.0\n256x256 |AppMag = 20"
    if mpp is not None:
        description += f"|MPP = {mpp}"
    image.set_type(pyvips.GValue.gstr_type, "image-description", description)
    image.tiffsave(str(tmp_path / "s.tiff"), tile=True, tile_width=128)
    with (
        RunContext({"slide": tmp_path / "s.tiff"}) as run,
        pytest.raises(InvalidInvocation, match=r"'slide' \(s\.tiff\).*mpp-x"),
    ):
        run.slide()


def test_the_run_hands_out_one_slide(tmp_path: Path) -> None:
    with RunContext({"slide": fake_slide(tmp_path / "s.tiff")}) as run:
        assert run.slide() is run.slide()
        item = run.slide_item()
        assert item.keys == ((),)
        assert item.values[0] is run.slide()
        assert item.placements == (
            Placement(0, 0, 0, 256, 256, 1.0, (256, 256), (0.5, 0.5)),
        )
