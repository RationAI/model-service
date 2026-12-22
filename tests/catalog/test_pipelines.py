"""Pipeline files: what they resolve to and every load-time check."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest

from components import MASK, Argument, ItemTransform, Value
from model_service import catalog
from model_service.catalog import CatalogInvalid
from model_service.catalog.pipelines.steps import stage_key
from model_service.registry import Registry
from tests.support.catalogs import load_catalog
from tests.support.pipeline_catalog import REGISTRY, model_file, write


if TYPE_CHECKING:
    from collections.abc import Mapping

    from components import Items, Others
    from model_service.catalog import CatalogError
    from model_service.catalog.pipelines import Pipeline


INPUTS = "inputs: {slide: {type: slide}}"
LOOP = """
  - foreach: {step: tiles, from: {slide: slide}, tile_size: 64, mpp: 0.5}
    do: [{model: m1}]
    combine: {step: stitch}
    publish: heatmap
"""
PROBES = """inputs:
  slide: {type: slide}
  region_of_interest: {type: regions, required: false}
  tissue_mask: {type: image_file}
steps:
"""
HEATMAP = f"{INPUTS}\nsteps:{LOOP}"
KEPT = "keep_as: heatmap\n    publish: heatmap"
PATH = "catalog/pipelines/a1.yaml"


class NeedsMask(ItemTransform):
    """Test transform with an argument besides its main one, which a loop cannot bind."""

    name = "needs_mask"
    takes: ClassVar[Value] = Value(
        type="scores", dtype="float32", shape=(1, None, None)
    )
    gives: ClassVar[Value] = Value(type="scores", dtype="float32", shape=(1, 1, 1))
    others: ClassVar[Mapping[str, Argument]] = {"mask": Argument(MASK)}

    def transform(self, items: Items, others: Others) -> Items:
        return items


@pytest.fixture
def root(tmp_path: Path) -> Path:
    catalog = tmp_path / "catalog"
    write(catalog, "models/m1.yaml", model_file())
    return catalog


def pipeline(root: Path, pipeline_id: str = "a1") -> Pipeline:
    return load_catalog(root, registry=REGISTRY).pipelines[pipeline_id]


def errors(root: Path) -> list[CatalogError]:
    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=REGISTRY)
    return raised.value.errors


def test_a_providers_key_no_section_owns_is_an_error(root: Path) -> None:
    """The catalog knows a provider's key only from the section it is given."""
    write(root, "pipelines/a1.yaml", HEATMAP + "providers: {empaia: {}}\n")

    with pytest.raises(CatalogInvalid) as raised:
        catalog.load_catalog(root, registry=REGISTRY)

    (error,) = raised.value.errors
    assert (error.file, error.path) == (PATH, "providers.empaia")


def test_the_inputs_are_what_the_file_declares(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        """
            inputs:
              slide: {type: slide}
              region_of_interest: {type: regions, required: false, description: Where.}
              tissue_mask: {type: image_file}
            steps:
              - {step: mask_image, from: {slide: slide, image: tissue_mask}, keep_as: tissue}
              - foreach: {step: tiles, from: {slide: slide, masks: [tissue], regions: region_of_interest}, tile_size: 64, mpp: 0.5}
                do: [{model: m1}]
                combine: {step: stitch}
                publish: heatmap
        """,
    )

    inputs = pipeline(root).inputs

    assert {name: (i.type, i.required) for name, i in inputs.items()} == {
        "slide": ("slide", True),
        "region_of_interest": ("regions", False),
        "tissue_mask": ("image_file", True),
    }
    assert inputs["region_of_interest"].declared.description == "Where."


def test_an_optional_input_fits_only_an_argument_that_takes_none(root: Path) -> None:
    """`X` fits `X?`; `X?` fits only `X?`."""
    optional = HEATMAP.replace(
        "slide: {type: slide}", "slide: {type: slide, required: false}"
    )

    write(root, "pipelines/a1.yaml", optional)
    (error,) = errors(root)

    assert (error.file, error.path) == (PATH, "steps[0].foreach")
    assert "slide?" in error.what and "tiles" in error.what


@pytest.mark.parametrize(
    ("body", "paths", "named"),
    [
        pytest.param(
            HEATMAP.replace("model: m1", "model: m2"),
            ["steps[0].do[0].model"],
            "m2",
            id="unknown model",
        ),
        pytest.param(
            f"{INPUTS}\nsteps: [{{foo: 1}}]",
            ["steps[0]"],
            "foo",
            id="an entry that is no step",
        ),
        pytest.param(
            f"{INPUTS}\nsteps: [tiles]",
            ["steps[0]"],
            "tiles",
            id="a step that is no mapping",
        ),
        pytest.param(
            f"{INPUTS}\nsteps: [{{step: tiles, model: m1}}]",
            ["steps[0]"],
            "more than one",
            id="a step of both forms",
        ),
        pytest.param(
            f"{INPUTS}\nsteps: [{{model: m1, tile_size: 3, from: {{value: slide}}}}]",
            ["steps[0].tile_size"],
            "tile_size",
            id="a model step with an option",
        ),
        pytest.param(
            HEATMAP.replace("tile_size: 64, mpp: 0.5", ""),
            ["steps[0].foreach.tile_size", "steps[0].foreach.mpp"],
            "",
            id="tiles without its geometry",
        ),
        pytest.param(
            f"{INPUTS}\nsteps:\n  - {{model: m1, from: {{value: slide}}, publish: heatmap}}",
            ["steps[0]"],
            "m1",
            id="a model that takes tiles, bound to the slide",
        ),
        pytest.param(
            f"{INPUTS}\nsteps:\n  - {{step: tiles, from: {{slide: slide}}, tile_size: 64, mpp: 0.5}}",
            ["steps[0]"],
            "top level",
            id="a split at the top level",
        ),
        pytest.param(
            HEATMAP.replace(
                "foreach: {step: tiles", "foreach: {step: pass_slide"
            ).replace(
                "from: {slide: slide}, tile_size: 64, mpp: 0.5", "from: {value: slide}"
            ),
            ["steps[0].foreach"],
            "split",
            id="foreach names no split",
        ),
        pytest.param(
            HEATMAP.replace(
                "combine: {step: stitch}", "combine: {step: mean_intensity}"
            ),
            ["steps[0].combine"],
            "mean_intensity",
            id="combine names no gather",
        ),
        pytest.param(
            HEATMAP.replace("do: [{model: m1}]", "do: [{model: m1, publish: x}]"),
            ["steps[0].do[0].publish"],
            "inside a loop",
            id="publish inside a loop",
        ),
        pytest.param(
            HEATMAP.replace(
                "combine: {step: stitch}", "combine: {step: stitch, from: {scores: x}}"
            ),
            ["steps[0].combine.from"],
            "inside a loop",
            id="from on a combine",
        ),
        pytest.param(
            HEATMAP.replace("do: [{model: m1}]", "do: [{foreach: {step: tiles}}]"),
            ["steps[0].do[0]"],
            "loops don't nest",
            id="a loop inside a loop",
        ),
        pytest.param(
            "inputs: {slide: {type: slide}}\nsteps: []\n",
            ["steps"],
            "not a list of steps",
            id="no steps",
        ),
        pytest.param(
            HEATMAP.replace("tile_size: 64", "tile_size: 32"),
            ["steps[0].do[0]"],
            "tile_size: 32",
            id="tiles of another size than the model takes",
        ),
        pytest.param(
            HEATMAP.replace("mpp: 0.5", "mpp: 1.0"),
            ["steps[0].do[0]"],
            "1 mpp",
            id="tiles at another resolution than the model takes",
        ),
        pytest.param(
            HEATMAP.replace("{slide: slide}", "{slide: sl1de}"),
            ["steps[0].foreach.from.slide"],
            "sl1de",
            id="a name nothing gives",
        ),
        pytest.param(
            HEATMAP.replace("{slide: slide}", "{slide: slide, mask: slide}"),
            ["steps[0].foreach.from.mask"],
            "no argument",
            id="an argument the component does not have",
        ),
        pytest.param(
            HEATMAP.replace("{slide: slide}", "{masks: []}"),
            ["steps[0].foreach.from"],
            "main argument",
            id="from without the main argument",
        ),
        pytest.param(
            HEATMAP.replace("{slide: slide}", "{slide: [slide]}"),
            ["steps[0].foreach.from.slide"],
            "one name",
            id="a list for an argument that takes one",
        ),
        pytest.param(
            f"""{INPUTS}
steps:
  - {{step: mask_image, from: {{slide: slide}}, keep_as: tissue}}
""",
            ["steps[0].from"],
            "image",
            id="an argument left unbound",
        ),
        pytest.param(
            PROBES + "  - {model: m1, from: {value: tissue_mask}}\n",
            ["steps[0]"],
            "image_file",
            id="an image file bound to a model",
        ),
        pytest.param(
            PROBES + "  - {step: fraction, from: {mask: region_of_interest}}\n",
            ["steps[0]"],
            "regions",
            id="the share of drawn regions",
        ),
        pytest.param(
            HEATMAP.replace("publish: heatmap", "keep_as: slide\n    publish: heatmap"),
            ["steps[0].keep_as"],
            "slide",
            id="a kept name that is an input",
        ),
        pytest.param(
            HEATMAP.replace("publish: heatmap", "publish: slide"),
            ["steps[0].publish"],
            "slide",
            id="a published name that is an input",
        ),
        pytest.param(
            HEATMAP.replace("publish: heatmap", "publish: Heat-Map"),
            ["steps[0].publish"],
            "Heat-Map",
            id="a name that is no file name",
        ),
        pytest.param(
            f"""{INPUTS}
steps:
  - {{step: tissue_otsu, from: {{slide: slide}}, keep_as: tissue}}
  - {{step: tissue_otsu, from: {{slide: slide}}, keep_as: tissue}}
""",
            ["steps[1].keep_as"],
            "tissue",
            id="a kept name used twice",
        ),
        pytest.param(
            f"{INPUTS}\nsteps: [{{step: tissue_otsu, publish: x}}]",
            ["steps[0]"],
            "`from:`",
            id="the first step without from",
        ),
        pytest.param(
            f"{INPUTS}\nsteps: [{{step: tissue_otsu, from: {{slide: []}}}}]",
            ["steps[0].from.slide"],
            "one name",
            id="a list for the main argument",
        ),
        pytest.param(
            HEATMAP.replace("tile_size: 64", "tile_size: {parameter: slide}").replace(
                "steps:", "parameters: {slide: {default: 64}}\nsteps:"
            ),
            ["parameters.slide"],
            "input",
            id="a parameter named like an input",
        ),
        pytest.param(
            HEATMAP.replace("tile_size: 64", "tile_size: {parameter: heatmap}").replace(
                "steps:", "parameters: {heatmap: {default: 64}}\nsteps:"
            ),
            ["steps[0].publish"],
            "parameter",
            id="a published name that is a parameter",
        ),
        pytest.param(
            HEATMAP.replace("publish: heatmap", KEPT)
            + "  - {step: score_pyramid, from: {scores: heatmap}, publish: heatmap}\n",
            ["steps[1].publish"],
            "published",
            id="a name published twice",
        ),
        pytest.param(
            HEATMAP.replace("combine: {step: stitch}", "combine: {step: stack}"),
            ["steps[0].combine"],
            "stack",
            id="a gather takes another value type",
        ),
        pytest.param(
            HEATMAP.replace("do: [{model: m1}]", "do: [{model: m1}, {model: m1}]"),
            ["steps[0].do[1]"],
            "steps[0].do[0]",
            id="a model after a model takes what it gives",
        ),
        pytest.param(
            HEATMAP.replace("{type: slide}", "{type: banana}"),
            ["inputs.slide.type"],
            "banana",
            id="an input of no type",
        ),
    ],
)
def test_a_mistake_is_reported_where_it_is(
    root: Path, body: str, paths: list[str], named: str
) -> None:
    write(root, "pipelines/a1.yaml", body)

    found = errors(root)

    assert [(e.file, e.path) for e in found] == [(PATH, path) for path in paths]
    assert all(named in e.what for e in found)


def test_a_step_without_from_reads_the_value_above_it(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        f"{INPUTS}\nsteps:\n"
        "  - {step: tissue_otsu, from: {slide: slide}}\n"
        "  - {step: mask_scores, publish: tissue_mask}\n",
    )

    assert pipeline(root).steps[1].main == stage_key(0)


def test_a_step_after_a_loop_reads_the_combined_value(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("    publish: heatmap\n", "")
        + "  - {step: score_pyramid, publish: pyramid}\n",
    )

    assert pipeline(root).steps[1].main == stage_key(0)


def test_a_pipeline_may_publish_several_values_or_none(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("publish: heatmap", KEPT)
        + "  - {step: score_pyramid, from: {scores: heatmap}, publish: pyramid}\n",
    )
    write(root, "pipelines/a2.yaml", HEATMAP.replace("publish: heatmap", "keep_as: m"))

    loaded = load_catalog(root, registry=REGISTRY).pipelines

    assert [o.file_name for o in loaded["a1"].outputs.values()] == [
        "heatmap.npz",
        "pyramid.tif",
    ]
    assert loaded["a2"].outputs == {}


def test_a_published_value_must_be_one_item_with_a_data_format(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        f"{INPUTS}\nsteps:\n  - {{step: read_level, from: {{slide: slide}}, mpp: 8, publish: picture}}\n",
    )

    (error,) = errors(root)

    assert (error.file, error.path) == (PATH, "steps[0].publish")
    assert "image" in error.what


def test_a_threshold_refuses_scores_that_are_not_one_stitched_map(
    root: Path,
) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        f"""
            {INPUTS}
            steps:
              - foreach: {{step: tiles, from: {{slide: slide}}, tile_size: 64, mpp: 0.5}}
                do: [{{model: m1}}]
                combine: {{step: stitch}}
                keep_as: heatmap
              - {{step: threshold, from: {{scores: heatmap}}, keep_as: found}}
              - foreach: {{step: tiles, from: {{slide: slide, masks: [found]}}, tile_size: 64, mpp: 0.5}}
                do: [{{model: m1}}]
                combine: {{step: stitch}}
                publish: second
        """,
    )
    write(root, "models/m1.yaml", model_file(output="type: scores, shape: [2, 1, 1]"))

    (error,) = errors(root)

    assert (error.file, error.path) == (PATH, "steps[1]")
    assert "threshold" in error.what and "[2,?,?]" in error.what


def test_a_score_pyramid_refuses_a_map_of_more_than_one_channel(root: Path) -> None:
    write(root, "models/m2.yaml", model_file(output="type: scores, shape: [2, 1, 1]"))
    write(
        root,
        "pipelines/a1.yaml",
        f"""
            {INPUTS}
            steps:
              - foreach: {{step: tiles, from: {{slide: slide}}, tile_size: 64, mpp: 0.5}}
                do: [{{model: m2}}]
                combine: {{step: stitch}}
                keep_as: map
              - {{step: score_pyramid, from: {{scores: map}}, publish: heatmap}}
        """,
    )

    (error,) = errors(root)
    assert (error.file, error.path) == (PATH, "steps[1]")
    assert "score_pyramid" in error.what and "the loop at" in error.what


def test_steps_that_are_no_list_are_refused(root: Path) -> None:
    write(root, "pipelines/a1.yaml", f"{INPUTS}\nsteps: {{step: tiles}}")

    assert [(e.file, e.path) for e in errors(root)] == [(PATH, "steps")]


def test_the_published_value_is_the_final_value_in_its_format(root: Path) -> None:
    write(root, "pipelines/a1.yaml", HEATMAP)

    (output,) = pipeline(root).outputs.values()

    assert output.name == "heatmap"
    assert output.value == Value(
        type="scores",
        dtype="float32",
        shape=(1, None, None),
        count="one",
        resolution=32.0,
    )
    assert output.format.name == "score_grid"


def test_stitch_refuses_scores_of_unknown_size(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("{model: m1}", "{step: ragged_scores}"),
    )

    (error,) = errors(root)
    assert (error.file, error.path) == (PATH, "steps[0].combine")
    assert "stitch" in error.what


def test_a_loop_step_refuses_an_argument_a_loop_cannot_bind(root: Path) -> None:
    write(
        root,
        "pipelines/a1.yaml",
        HEATMAP.replace("do: [{model: m1}]", "do: [{model: m1}, {step: needs_mask}]"),
    )
    registry = Registry({(c.kind, c.name): c for c in [*REGISTRY, NeedsMask]})

    with pytest.raises(CatalogInvalid) as raised:
        load_catalog(root, registry=registry)

    (error,) = raised.value.errors
    assert (error.file, error.path) == (PATH, "steps[0].do[1]")
    assert "`mask`" in error.what
