"""`Value`: which declarations satisfy which, and what a step gives."""

from __future__ import annotations

import pytest

from components import Value


IMAGE = Value(type="image", dtype="uint8", shape=(3, 8, 8))


@pytest.mark.parametrize(
    ("takes", "offered", "fits"),
    [
        (IMAGE, IMAGE, True),
        (IMAGE, Value(type="image", dtype="uint8", shape=(3, None, 8)), True),
        (IMAGE, Value(type="image", dtype="float32", shape=(3, 8, 8)), False),
        (IMAGE, Value(type="scores", dtype="uint8", shape=(3, 8, 8)), False),
        (IMAGE, Value(type=None, dtype="uint8", shape=(3, 8, 8)), True),
        (Value(type=None, dtype="uint8", shape=(3, 8, 8)), IMAGE, True),
        (IMAGE, Value(type="image", dtype="uint8", shape=(3, 8, 9)), False),
        (IMAGE, Value(type="image", dtype="uint8", shape=(3, 8)), False),
        (IMAGE, Value(type="image", dtype="uint8", shape=None), True),
        (
            IMAGE,
            Value(type="image", dtype="uint8", shape=(3, 8, 8), count="one"),
            False,
        ),
        (
            Value(type="image", dtype="uint8", shape=(3, 8, 8), resolution=0.5),
            Value(type="image", dtype="uint8", shape=(3, 8, 8), resolution=0.5),
            True,
        ),
        (
            Value(type="image", dtype="uint8", shape=(3, 8, 8), resolution=0.5),
            Value(type="image", dtype="uint8", shape=(3, 8, 8), resolution=1.0),
            False,
        ),
        (
            Value(type="image", dtype="uint8", shape=(3, 8, 8), resolution=0.5),
            IMAGE,
            True,
        ),
        (
            IMAGE,
            Value(type="image", dtype="uint8", shape=(3, 8, 8), resolution=0.5),
            True,
        ),
    ],
)
def test_a_value_fits_when_type_dtype_count_shape_and_known_resolution_agree(
    takes: Value, offered: Value, fits: bool
) -> None:
    assert takes.fits(offered) is fits


def test_a_value_renders_what_a_mismatch_message_needs() -> None:
    assert (
        str(Value(type="scores", dtype="float32", shape=(1, None, 4)))
        == "scores float32[1,?,4]"
    )
    assert str(Value(type=None, dtype="float32", shape=None)) == "float32[...]"
    assert (
        str(
            Value(
                type="scores", dtype="float32", shape=(2,), count="one", resolution=0.5
            )
        )
        == "scores float32[2] (one item) at 0.5 mpp"
    )


def test_a_component_that_names_nothing_keeps_the_type_and_resolution_it_took() -> None:
    taken = Value(
        type="scores",
        dtype="float32",
        shape=(1, 4, 4),
        resolution=2.0,
        origin="model m",
    )
    step_takes = Value(type=None, dtype="float32", shape=None)

    given = Value(type=None, dtype="float32", shape=None).given(step_takes, taken)

    assert given == taken
    assert given.origin == "model m"


def test_a_component_that_names_a_type_or_resolution_overrides_what_it_took() -> None:
    taken = Value(type="scores", dtype="float32", shape=(1, 4, 4), resolution=2.0)

    given = Value(type="embedding", dtype="float32", shape=(8,), resolution=1.0).given(
        taken, taken
    )

    assert given == Value(type="embedding", dtype="float32", shape=(8,), resolution=1.0)


def test_named_sizes_are_bound_from_the_value_taken_and_the_rest_carries_over() -> None:
    takes = Value(type="image", dtype="uint8", shape=(3, "h", "w"))
    taken = Value(
        type="image", dtype="uint8", shape=(3, 5, 6), resolution=0.5, origin="tiles"
    )

    given = Value(type="image", dtype="float32", shape=(3, "h", "w")).given(
        takes, taken
    )

    assert given == Value(
        type="image", dtype="float32", shape=(3, 5, 6), resolution=0.5
    )
    assert given.origin == "tiles"


def test_a_component_gives_the_count_it_declares() -> None:
    taken = Value(type="scores", dtype="float32", shape=(1, 1, 1))

    given = Value(type="scores", dtype="float32", shape=(1, 1, 1), count="one").given(
        taken, taken
    )

    assert given.count == "one"
