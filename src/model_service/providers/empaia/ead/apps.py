"""The EMPAIA app of each pipeline with `providers.empaia`, and its EAD.

The EAD merges what each input's converter and each output's publisher
contribute (their `io` entries) with the namespace, which comes from the
pipeline ID, the modes, the permissions and the viewer configuration key.
Standalone mode takes every input and the parameters; preprocessing only
the required inputs, because EMPAIA starts it with a slide alone. The app's
image is `http::<target>/pipelines/<id>`, which JES hands to model-service.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, UUID, uuid5

from jsonschema import Draft7Validator, ValidationError

from components import EmpaiaInput, EmpaiaOutput
from model_service.providers.empaia.ead.viewer import VIEWER_SCHEMA, viewer_config
from model_service.providers.empaia.ead.vocabulary import (
    VIEWER_CONFIG_KEY,
    AppMode,
    Trigger,
)
from model_service.providers.empaia.parameters import parameter_fragment
from model_service.providers.empaia.section import EMPAIA
from model_service.providers.empaia.tags import ANY, STAINS, TISSUES


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from components import Publisher
    from model_service.catalog import Catalog
    from model_service.catalog.pipelines import Pipeline


EAD_SCHEMA_URL = "https://gitlab.com/empaia/integration/definitions/-/raw/main/ead/ead-schema.v3.json"
_EAD_SCHEMA = Draft7Validator(
    json.loads(Path(__file__).with_name("ead-v3.schema.json").read_text())
)
EAD_VERSION = "v3.0"

NAMESPACE_PREFIX = "org.empaia.rationai."

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineApp:
    """The EMPAIA app of one pipeline.

    Attributes:
        pipeline_id: The pipeline it runs.
        modes: The job modes it supports.
        ead: Its EAD.
        global_configuration: Values for the EAD's `configuration.global`,
            set when the app is registered.
        triggers: The slides EMPAIA preprocesses with it.
    """

    pipeline_id: str
    modes: tuple[AppMode, ...]
    ead: dict[str, Any]
    global_configuration: dict[str, str] = field(default_factory=dict)
    triggers: tuple[Trigger, ...] = ()

    def image(self, target: str) -> str:
        """Build the app's image reference, which JES hands to model-service.

        Args:
            target: model-service's name in JES's HTTP targets.

        Returns:
            `http::<target>/pipelines/<pipeline id>`.
        """
        return f"http::{target}/pipelines/{self.pipeline_id}"

    @property
    def app_id(self) -> str:
        """The ID EMPAIA jobs name the app by, one per EAD.

        EMPAIA treats an app ID as one fixed EAD: a workbench scope keeps the
        EAD it was opened with. A changed EAD therefore gets a new ID, so new
        examinations see it.
        """
        digest = hashlib.sha256(
            json.dumps(self.ead, sort_keys=True).encode()
        ).hexdigest()
        return stable_id("empaia-app", f"{self.ead['namespace']}@{digest}")

    @property
    def portal_app_id(self) -> str:
        """The ID the marketplace lists the app by, and triggers name it by."""
        return stable_id("empaia-portal-app", self.ead["namespace"])

    def portal_app(self, target: str, organization_id: str) -> dict[str, Any]:
        """Build the marketplace mock's portal app.

        The portal app's ID derives from the namespace, so registering it
        again replaces it; its app's ID also from the EAD.

        Args:
            target: model-service's name in JES's HTTP targets, part of the image.
            organization_id: The organization that creates, owns and reviews the app.

        Returns:
            The portal app body: listed, approved, with the EAD and image.
        """
        namespace = self.ead["namespace"]
        now = int(time.time())
        common = {
            "portal_app_id": self.portal_app_id,
            "creator_id": organization_id,
            "created_at": now,
        }
        return {
            "id": common["portal_app_id"],
            "organization_id": organization_id,
            "status": "LISTED",
            "creator_id": organization_id,
            "created_at": now,
            "updated_at": now,
            "active_app_views": {
                "v3": {
                    **common,
                    "organization_id": organization_id,
                    "id": stable_id("empaia-app-view", namespace),
                    "version": EAD_VERSION,
                    "api_version": "v3",
                    "status": "APPROVED",
                    "non_functional": False,
                    "research_only": True,
                    "details": {
                        "name": self.ead["name"],
                        "marketplace_url": "http://url.to/store",
                        "description": [
                            {"lang": "EN", "text": self.ead["description"]}
                        ],
                    },
                    "media": {"peek": [], "banner": [], "workflow": [], "manual": []},
                    "tags": {
                        "tissues": _tags(TISSUES, (t.tissue for t in self.triggers)),
                        "stains": _tags(STAINS, (t.stain for t in self.triggers)),
                        "indications": [],
                        "analysis": [],
                        "clearances": [],
                    },
                    "review_comment": "registered by model-service",
                    "reviewer_id": organization_id,
                    "reviewed_at": now,
                    "app": {
                        **common,
                        "id": self.app_id,
                        "ead": self.ead,
                        "registry_image_url": self.image(target),
                        "app_ui_url": None,
                        "version": EAD_VERSION,
                        "status": "APPROVED",
                        "has_frontend": False,
                        "updated_at": now,
                    },
                }
            },
        }


def pipeline_apps(catalog: Catalog) -> tuple[PipelineApp, ...]:
    """The app of every deployed pipeline with `providers.empaia`.

    Args:
        catalog: The deployed catalog.

    Returns:
        One app per exposed pipeline, by pipeline ID.

    Raises:
        jsonschema.ValidationError: If a generated EAD fails the EAD v3 schema
            or names a class value over EMPAIA's limit, or a viewer
            configuration fails the case browser's schema.
    """
    return tuple(
        pipeline_app(pipeline)
        for _, pipeline in sorted(catalog.pipelines.items())
        if pipeline.offer(EMPAIA) is not None
    )


class CatalogApps:
    """The apps of the catalog in use, built again when a reload replaces it."""

    def __init__(self, catalog: Callable[[], Catalog]) -> None:
        """Build the apps of the catalog in use now.

        Args:
            catalog: Gives the catalog in use; a reload gives a new one.

        Raises:
            jsonschema.ValidationError: If a generated EAD fails the EAD v3
                schema or names a class value over EMPAIA's limit, or a viewer
                configuration fails the case browser's schema.
        """
        self._catalog = catalog
        self._seen = catalog()
        self._apps = pipeline_apps(self._seen)

    def current(self) -> tuple[PipelineApp, ...]:
        """The apps of the catalog in use.

        A reloaded catalog whose apps don't validate keeps the previous apps,
        and the error is logged once.

        Returns:
            One app per pipeline with `providers.empaia`, by pipeline ID.
        """
        catalog = self._catalog()
        if catalog is not self._seen:
            self._seen = catalog
            try:
                self._apps = pipeline_apps(catalog)
            except ValidationError as error:
                logger.error(
                    "EMPAIA apps of the reloaded catalog are invalid, the previous ones stay: %s",
                    error.message,
                )
        return self._apps


def pipeline_app(pipeline: Pipeline) -> PipelineApp:
    """Build the app of one pipeline with `providers.empaia`.

    Args:
        pipeline: The pipeline.

    Returns:
        The app, its EAD schema-validated.

    Raises:
        ValueError: If the pipeline has no `providers.empaia`.
        jsonschema.ValidationError: If the EAD fails the EAD v3 schema or
            names a class value over EMPAIA's limit, or the viewer
            configuration fails the case browser's schema.
    """
    empaia = pipeline.offer(EMPAIA)
    if empaia is None:
        raise ValueError(f"{pipeline.id} is not offered in EMPAIA")
    ead = generate_ead(pipeline)
    configuration = {}
    if VIEWER_CONFIG_KEY in ead.get("configuration", {}).get("global", {}):
        parameters = pipeline.parameters
        viewer = viewer_config(
            empaia.viewer,
            ead["io"],
            {
                name: (parameters[name].schema, parameters[name].default)
                for name in empaia.parameters
            },
        )
        VIEWER_SCHEMA.validate(viewer)
        configuration[VIEWER_CONFIG_KEY] = json.dumps(viewer)
    return PipelineApp(pipeline.id, empaia.modes, ead, configuration, empaia.triggers)


def _extent(mode_inputs: Mapping[AppMode, list[str]], slide: str) -> str:
    """Say which part of the slide an app runs on, for its description.

    Args:
        mode_inputs: The inputs each of the app's modes takes.
        slide: The input that is the slide.

    Returns:
        One or two sentences.
    """
    # Preprocessing takes the slide alone, so only a standalone job has a region.
    if not any(name != slide for names in mode_inputs.values() for name in names):
        return "Runs on the whole slide."
    region = "Runs on the region of interest you draw."
    if AppMode.PREPROCESSING in mode_inputs:
        return f"{region} Runs on the whole slide when the slide is preprocessed."
    return region


def generate_ead(pipeline: Pipeline) -> dict[str, Any]:
    """Merge the converters' and publishers' fragments into the pipeline's EAD.

    Args:
        pipeline: A pipeline with `providers.empaia`.

    Returns:
        The schema-validated EAD.

    Raises:
        ValueError: If the pipeline has no `providers.empaia`.
        jsonschema.ValidationError: If the EAD fails the EAD v3 schema or
            names a class value over EMPAIA's limit.
    """
    empaia = pipeline.offer(EMPAIA)
    if empaia is None:
        raise ValueError(f"{pipeline.id} is not offered in EMPAIA")
    mode_inputs = {
        mode: empaia.mode_inputs(mode, pipeline.inputs) for mode in empaia.modes
    }
    used = {name for names in mode_inputs.values() for name in names}
    namespace = ead_namespace(pipeline.id)
    io: dict[str, Any] = {
        name: converter.io_fragment(EmpaiaInput(name, empaia.slide))
        for name, converter in empaia.inputs.items()
        if name in used
    }
    io |= {
        name: publisher.io_fragment(EmpaiaOutput(name, empaia.slide, namespace))
        for name, publisher in empaia.outputs.items()
    }
    classes = _classes(empaia.outputs.values(), namespace)
    parameters = empaia.parameters
    if parameters:
        schema = pipeline.parameters_schema()["properties"]
        io |= {name: parameter_fragment(name, schema[name]) for name in parameters}
    ead: dict[str, Any] = {
        "$schema": EAD_SCHEMA_URL,
        "name": empaia.name,
        "name_short": empaia.name_short,
        "namespace": namespace,
        "description": f"{empaia.description} {_extent(mode_inputs, empaia.slide)}",
        # The RationAI direct-access route serves apps allowed raw slide access.
        "permissions": {
            "data_transmission_to_external_service_provider": True,
            "wsi_raw_file_access": True,
        },
        **({"classes": classes} if classes else {}),
        "io": io,
        "modes": {
            mode.value: {
                "inputs": [
                    *names,
                    *(parameters if mode is AppMode.STANDALONE else ()),
                ],
                "outputs": list(empaia.outputs),
            }
            for mode, names in mode_inputs.items()
        },
    }
    # The viewer's configuration also carries the parameters' defaults.
    if empaia.viewer.inputs or empaia.viewer.outputs or parameters:
        ead["configuration"] = {
            "global": {
                VIEWER_CONFIG_KEY: {
                    "type": "string",
                    "description": "Configuration for the viewer",
                }
            }
        }
    _EAD_SCHEMA.validate(ead)
    return ead


# EMPAIA's longest class value.
MAX_CLASS_VALUE = 100


def _classes(publishers: Iterable[Publisher], namespace: str) -> dict[str, Any]:
    """Merge the EAD classes the outputs name.

    Args:
        publishers: The outputs' publishers.
        namespace: The app's EAD namespace.

    Returns:
        Each class's EAD entry, by key.

    Raises:
        jsonschema.ValidationError: If a class value is longer than EMPAIA takes.
    """
    classes: dict[str, Any] = {}
    for publisher in publishers:
        classes |= publisher.classes()
    for key in classes:
        value = f"{namespace}.classes.{key}"
        if len(value) > MAX_CLASS_VALUE:
            raise ValidationError(
                f"class value {value!r} is over EMPAIA's {MAX_CLASS_VALUE} "
                "characters; shorten the class or the pipeline ID"
            )
    return classes


def ead_namespace(pipeline_id: str) -> str:
    """The EAD namespace of a pipeline's app.

    Args:
        pipeline_id: The pipeline's ID.

    Returns:
        The namespace, e.g. `org.empaia.rationai.prostate_cancer.v3.0`.
    """
    return f"{NAMESPACE_PREFIX}{_identifier(pipeline_id)}.{EAD_VERSION}"


def stable_id(kind: str, namespace: str) -> str:
    """Derive a UUID from the namespace, shaped as version 4 as the marketplace requires.

    Args:
        kind: What the ID names, e.g. `empaia-app`; keeps one namespace's IDs apart.
        namespace: The EAD namespace.

    Returns:
        The UUID as a string.
    """
    return str(UUID(bytes=uuid5(NAMESPACE_URL, f"{kind}:{namespace}").bytes, version=4))


def _tags(names: Mapping[str, dict[str, str]], ids: Iterable[str]) -> list[Any]:
    """Build a portal app's tag list, without `ANY`, which says nothing there.

    Args:
        names: The tag group's names per language, by tag ID.
        ids: The tag IDs, repeats allowed.

    Returns:
        One marketplace tag per distinct ID, in first-seen order.
    """
    return [
        {
            "name": tag,
            "tag_translations": [
                {"lang": lang, "text": text} for lang, text in names[tag].items()
            ],
        }
        for tag in dict.fromkeys(ids)
        if tag != ANY
    ]


def _identifier(value: str) -> str:
    """Replace each non-alphanumeric character with `_` for use in a namespace.

    Args:
        value: A pipeline ID.

    Returns:
        The identifier.
    """
    return "".join(c if c.isalnum() else "_" for c in value)
