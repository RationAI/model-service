"""EMPAIA vocabulary a pipeline's `providers.empaia` uses: modes, triggers, viewer settings.

Light on purpose: the EMPAIA section (section/) validates `providers.empaia` with these
models, and the EMPAIA provider builds EADs from them.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from model_service.providers.empaia.tags import STAINS, TISSUES


class AppMode(StrEnum):
    """The EMPAIA job mode an app supports."""

    STANDALONE = "standalone"
    PREPROCESSING = "preprocessing"


# The app's global configuration key the AigoPath case browser reads its
# display settings from: a JSON string shaped as `ViewerConfig`.
VIEWER_CONFIG_KEY = "aigopath_viewer"


class _ViewerEntry(BaseModel):
    """Base of the case browser's settings for one io key; unknown fields are refused."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str | None = Field(
        None, min_length=1, description="Name shown instead of the io key."
    )
    description: str | None = Field(None, description="Help text; replaces the EAD's.")


def _plain(value: JsonValue) -> bool:
    """Whether a JSON value is a finite number, a string or a boolean.

    Args:
        value: The value.

    Returns:
        True for a plain scalar.
    """
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, (bool, int, str))


class ViewerShader(BaseModel):
    """An xOpat shader for an output.

    Attributes:
        type: The shader, e.g. `heatmap`, or `group` for several layers.
        params: The shader's parameters.
        shaders: Groups: the layers, by a name of the author's choice.
        order: Groups: the layers drawn, in drawing order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str = Field(
        min_length=1,
        description=(
            "The shader, e.g. `heatmap`, or `group` to draw the output as several layers."
        ),
    )
    params: dict[str, JsonValue] | None = Field(
        None,
        description=(
            'The shader\'s parameters, e.g. `{threshold: 65, color: "#ffff00"}`: '
            "numbers, strings, booleans or lists of them."
        ),
    )
    shaders: dict[str, ViewerLayer] | None = Field(
        None,
        min_length=1,
        description="Groups: the layers, by a name of your choice; all draw this output.",
    )
    order: list[str] | None = Field(
        None,
        description=(
            "Groups: keys of `shaders` in drawing order; a layer left out is not "
            "drawn. Defaults to the order they are written in."
        ),
    )

    @field_validator("params")
    @classmethod
    def _flat(cls, params: dict[str, JsonValue] | None) -> dict[str, JsonValue] | None:
        """Refuse nested or non-finite shader parameters.

        xOpat shader parameters are a number, a colour string, a flag, or a
        list of those.

        Args:
            params: The parameters as written.

        Returns:
            The parameters.

        Raises:
            ValueError: If a value is a mapping, a nested list, null, NaN or
                infinity.
        """
        for name, value in (params or {}).items():
            items = value if isinstance(value, list) else [value]
            if not all(_plain(item) for item in items):
                raise ValueError(
                    f"shader parameter `{name}` must be a number, string, "
                    "boolean or a list of them"
                )
        return params

    @model_validator(mode="after")
    def _layers(self) -> Self:
        """Refuse layers xOpat would leave out without an error.

        Returns:
            The shader.

        Raises:
            ValueError: If a group has no layers, another shader has some, or
                `order` names a layer that is not there.
        """
        if (self.type == "group") != (self.shaders is not None):
            raise ValueError("a `group` shader, and no other, needs `shaders`")
        unknown = sorted(set(self.order or ()) - set(self.shaders or ()))
        if unknown:
            raise ValueError(f"`order` names no layer of `shaders`: {unknown}")
        return self


class ViewerLayer(ViewerShader):
    """One layer of a `group` shader; the case browser connects it to the output's data.

    Attributes:
        name: The layer's name shown to the user.
        visible: Whether the layer is on when the overlay is first shown.
    """

    name: str | None = Field(
        None, min_length=1, description="The layer's name shown to the user."
    )
    visible: bool | None = Field(
        None, description="Whether the layer is on when the overlay is first shown."
    )


# `shaders` names a class defined after ViewerShader.
ViewerShader.model_rebuild()


class ViewerInput(_ViewerEntry):
    """How the case browser shows an app input; each setting fits some input types only.

    A parameter's default and bounds come from its setting, so they are not
    written here. Which settings an input type takes is the case browser's
    schema (`aigopath-viewer.schema.json`), checked when the app is built.

    Attributes:
        prompt: Parameters: show the field (true) or send the default unseen.
        step: Numbers: the stepper's increment.
        unit: Numbers: the unit shown beside the field.
        multiline: Strings: a text area instead of one line.
        max_length: Strings: the longest accepted text.
        keep_visible: Drawn shapes: keep them on the slide after submitting.
        render: Slides: `background` or `none`.
    """

    prompt: bool | None = Field(
        None,
        description="Parameters: show the field (true) or send the default unseen.",
    )
    step: float | None = Field(
        None, gt=0, description="Numbers: the stepper's increment."
    )
    unit: str | None = Field(
        None, min_length=1, description="Numbers: the unit shown beside the field."
    )
    multiline: bool | None = Field(
        None, description="Strings: a text area instead of one line."
    )
    max_length: int | None = Field(
        None, ge=1, le=200, description="Strings: the longest accepted text."
    )
    keep_visible: bool | None = Field(
        None, description="Drawn shapes: keep them on the slide after submitting."
    )
    render: Literal["background", "none"] | None = Field(
        None, description="Slides: `background` or `none`."
    )


class ViewerOutput(_ViewerEntry):
    """How the case browser shows an app output.

    Attributes:
        render: How the output is drawn: `shader`, `background`, `metric` or
            `none`, as its type allows.
        visible: Whether an overlay is on when first shown.
        shader: The overlay's xOpat shader.
    """

    render: Literal["shader", "background", "metric", "none"] | None = Field(
        None,
        description="How the output is drawn: `shader`, `background`, `metric` or `none`, as its type allows.",
    )
    visible: bool | None = Field(
        None, description="Whether an overlay is on when first shown."
    )
    shader: ViewerShader | None = Field(None, description="The overlay's xOpat shader.")


class ViewerConfig(BaseModel):
    """How the AigoPath case browser shows an app's inputs and outputs, by io key.

    Attributes:
        inputs: The settings of each input.
        outputs: The settings of each output.
        order: Outputs in layer order, the bottom layer first. A list, because
            the chart sorts the keys of `outputs` when it renders the catalog.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    inputs: dict[str, ViewerInput] = Field(
        default_factory=dict,
        description="How each app input is shown, by EAD input key.",
    )
    outputs: dict[str, ViewerOutput] = Field(
        default_factory=dict,
        description="How each app output is shown, by EAD output key.",
    )
    order: list[str] | None = Field(
        None,
        description=(
            "Keys of `outputs` in layer order, the bottom layer first; those left "
            "out come after. Without it a deployed app's layers are in key order."
        ),
    )

    @model_validator(mode="after")
    def _known_outputs(self) -> Self:
        """Refuse an order of outputs that have no settings here.

        Returns:
            The settings.

        Raises:
            ValueError: If `order` names an output `outputs` lacks.
        """
        unknown = sorted(set(self.order or ()) - set(self.outputs))
        if unknown:
            raise ValueError(f"`order` names no output of `outputs`: {unknown}")
        return self

    def layers(self) -> dict[str, ViewerOutput]:
        """Give the outputs' settings in layer order.

        Returns:
            `outputs`, those `order` names first.
        """
        ordered = {key: self.outputs[key] for key in self.order or ()}
        return {**ordered, **self.outputs}


class Trigger(BaseModel):
    """Slides whose preprocessing runs the model's apps: one tissue and stain pair.

    Attributes:
        tissue: An EMPAIA tissue tag, e.g. `PROSTATE`, or `ANY`.
        stain: An EMPAIA stain tag, e.g. `H_AND_E`, or `ANY`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tissue: str = Field(
        description="An EMPAIA tissue tag from `tags.csv`, e.g. `PROSTATE`, or `ANY`."
    )
    stain: str = Field(
        description="An EMPAIA stain tag from `tags.csv`, e.g. `H_AND_E`, or `ANY`."
    )

    @field_validator("tissue")
    @classmethod
    def _known_tissue(cls, tissue: str) -> str:
        """Reject a tissue EMPAIA has no tag for; a slide never carries it.

        Args:
            tissue: The tissue tag.

        Returns:
            The tag, unchanged.

        Raises:
            ValueError: If it is not an EMPAIA tissue tag.
        """
        if tissue not in TISSUES:
            raise ValueError(f"{tissue!r} is not an EMPAIA tissue tag")
        return tissue

    @field_validator("stain")
    @classmethod
    def _known_stain(cls, stain: str) -> str:
        """Reject a stain EMPAIA has no tag for; a slide never carries it.

        Args:
            stain: The stain tag.

        Returns:
            The tag, unchanged.

        Raises:
            ValueError: If it is not an EMPAIA stain tag.
        """
        if stain not in STAINS:
            raise ValueError(f"{stain!r} is not an EMPAIA stain tag")
        return stain
