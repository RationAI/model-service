"""The folder scan finds components by slot and name and refuses ambiguity."""

from __future__ import annotations

import numpy as np
import pytest

from components import Transform, slots
from model_service.registry import Registry, RegistryError
from tests.support.components.providers.empaia.converters.text import Text as TextIn
from tests.support.components.providers.empaia.publishers.text import Text as TextOut
from tests.support.components.transforms.mean_intensity import MeanIntensity


TEST_COMPONENTS = "tests.support.components"


def test_a_scanned_component_is_found_in_every_slot_its_kind_allows() -> None:
    registry = Registry.scan(TEST_COMPONENTS)

    assert registry.lookup(slots.STEPS, "mean_intensity") is MeanIntensity
    assert registry.lookup(slots.POST, "mean_intensity") is MeanIntensity
    assert registry.lookup(slots.RUNTIME, "mean_intensity") is None


def test_names_are_unique_per_kind_not_across_kinds() -> None:
    registry = Registry.scan(TEST_COMPONENTS)

    assert registry.lookup(slots.EMPAIA_INPUTS, "text") is TextIn
    assert registry.lookup(slots.EMPAIA_OUTPUTS, "text") is TextOut


def test_two_components_of_one_kind_with_one_name_fail_the_scan() -> None:
    with pytest.raises(RegistryError, match=r"transform 'twin'.*first.*second"):
        Registry.scan("tests.support.broken_components.duplicate")


def test_two_components_of_one_slot_with_one_name_fail_the_scan() -> None:
    with pytest.raises(
        RegistryError,
        match=r"transform .*transforms\.twin and gather .*gathers\.twin share the name 'twin' and both fit `steps:`",
    ):
        Registry.scan("tests.support.broken_components.shared_slot")


def test_a_component_in_another_kinds_folder_fails_the_scan() -> None:
    with pytest.raises(
        RegistryError,
        match=r"stray_gather is a gather.*misplaced/transforms/.*misplaced/gathers/",
    ):
        Registry.scan("tests.support.broken_components.misplaced")


def test_a_component_beside_the_kind_folders_fails_the_scan() -> None:
    with pytest.raises(
        RegistryError,
        match=r"loose_transform is a transform in .*unfiled\.loose_transform.*unfiled/transforms/",
    ):
        Registry.scan("tests.support.broken_components.unfiled")


def test_a_template_copied_without_a_name_of_its_own_fails_the_scan() -> None:
    with pytest.raises(
        RegistryError,
        match=r"unnamed\.transforms\.select_class still has .*'my_component'",
    ):
        Registry.scan("tests.support.broken_components.unnamed")


def test_a_name_that_is_not_snake_case_fails_when_the_class_is_created() -> None:
    with pytest.raises(TypeError, match="snake_case"):

        class _Bad(Transform):
            name = "Mean-Pool"

            def __call__(self, values: np.ndarray) -> np.ndarray:
                return values
