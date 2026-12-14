"""Looking up a value type by name and by stored media type."""

from __future__ import annotations

import pytest

from components.value_types import (
    ValueTypeError,
    get,
    of_media_type,
)


def test_an_unknown_name_is_refused_with_the_known_ones() -> None:
    with pytest.raises(ValueTypeError) as raised:
        get("nothing")
    assert "nothing" in str(raised.value) and "embedding" in str(raised.value)


def test_a_stored_media_type_names_its_value_type() -> None:
    assert of_media_type("application/vnd.rationai.value+json;version=1") is get(
        "value"
    )
    assert of_media_type("application/vnd.rationai.score-grid+npz; version=1") is get(
        "scores"
    )
    assert of_media_type("application/vnd.rationai.score-grid+npz; version=2") is None
    assert of_media_type("image/tiff") is None
