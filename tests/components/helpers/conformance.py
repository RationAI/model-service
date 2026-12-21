"""Conformance suites: what every component of a kind must do.

`check(component, work_dir)` runs the suite of the component's kind and
returns what failed, so a test asserts it is empty. The repo's tests run it
for every registered component; a newcomer's component is covered as soon as
it is in its folder.

Every kind: a docstring, a description on every option, valid
`example_options`, named sizes in what it gives that name an option or a
size it takes, and a `hint()` that answers.
Transforms: keep every item, give the declared value and pass on the band they
were given unless they give the slide.
Splits: cut an item into ordered, distinct keys under its key, and load items
that fit what they give.
Gathers: collect an empty batch and some batches into one item that fits what
they give, and release cleanly.
Loaders: name a revision, fetch a local weights file through their entry in
`offline.LOADERS` to a path that exists, and report the revision they promise.
Runtimes: load the tiny weights of their entry in `offline.RUNTIMES` into a
function that keeps the batch length, and report providers as strings.
A loader or runtime with no entry gets only its declaration checked;
`declaration_only` tells a test so it can say which.
Converters: give an EAD entry with a `type`, and materialise a fake job's
input as a file in their directory or as a JSON value, writing nothing.
Publishers: give an EAD entry of a type they emit; `prepare` on a sample file
writes nothing to the fake job, and its commit writes.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import ValidationError
from shapely import box

from components import (
    Chained,
    EmpaiaInput,
    EmpaiaOutput,
    Gather,
    InputConverter,
    Items,
    ItemTransform,
    Loader,
    Publisher,
    RunContext,
    Runtime,
    RuntimeContext,
    Split,
    Validity,
    Value,
)
from components.value_types import VALUE_TYPES
from tests.components.helpers import chain, offline
from tests.components.helpers.empaia import FakeGateway, sample_artifact


if TYPE_CHECKING:
    from components import Component


# A band no transform gives by chance, to tell whether a transform passed its own on.
FAKE_BAND = Validity().narrow_regions([box(0, 0, 64, 64)])


def check(component: type[Component], work_dir: Path) -> list[str]:
    """Run the conformance suite of the component's kind.

    Args:
        component: A component class.
        work_dir: An empty directory for artifacts and fake inputs.

    Returns:
        One sentence per failed check; empty when the component conforms.
    """
    failures = _declaration(component)
    if not failures and not declaration_only(component):
        built = component.from_options(component.example_options)
        try:
            if isinstance(built, Chained):
                failures += chain.declared_arguments(built)
            if isinstance(built, ItemTransform):
                failures += _transform(built, work_dir)
            elif isinstance(built, Split):
                failures += chain.split(built, work_dir)
            elif isinstance(built, Gather):
                failures += chain.gather(built, work_dir)
            elif isinstance(built, Loader):
                failures += _loader(built, work_dir)
            elif isinstance(built, Runtime):
                failures += _runtime(built, work_dir)
            elif isinstance(built, InputConverter):
                failures += _converter(built, work_dir)
            elif isinstance(built, Publisher):
                failures += _publisher(built, work_dir)
        except Exception as error:
            failures.append(f"raised {type(error).__name__}: {error}")
    return [f"{component.kind} `{component.name}`: {f}" for f in failures]


def declaration_only(component: type[Component]) -> bool:
    """Whether the suite checks only a component's declaration.

    True for a loader or runtime with no entry in `offline`.

    Args:
        component: A component class.

    Returns:
        True when `check` can't exercise the component.
    """
    if issubclass(component, Loader):
        return component.name not in offline.LOADERS
    if issubclass(component, Runtime):
        return component.name not in offline.RUNTIMES
    return False


def _declaration(component: type[Component]) -> list[str]:
    """Check what every kind declares: docstring, options, dimensions, hint.

    Args:
        component: The component class.

    Returns:
        What failed.
    """
    failures = []
    if not (component.__doc__ or "").strip() or "__doc__" not in component.__dict__:
        failures.append("needs a docstring; it becomes its reference page")
    for name, field in component.Options.model_fields.items():
        if not field.description:
            failures.append(
                f"option `{name}` needs a description (Field(description=…))"
            )
    try:
        component.Options.model_validate(component.example_options)
    except ValidationError as error:
        failures.append(f"example_options do not validate: {error}")
    options = set(component.Options.model_fields)
    declared = {name: getattr(component, name) for name in component.declares}
    failures += _unknown_types(component, declared)
    taken = {
        d
        for d in (declared.get("takes", Value(type=None, dtype="")).shape or ())
        if isinstance(d, str)
    }
    for dim in declared.get("gives", Value(type=None, dtype="")).shape or ():
        if isinstance(dim, str) and dim not in options | taken:
            failures.append(
                f"`gives` has size `{dim}`, which is neither an option nor a size "
                "named in `takes`"
            )
    return failures


def _unknown_types(component: type[Component], declared: dict[str, Value]) -> list[str]:
    """Check every value type a component declares is one a module declares.

    Args:
        component: The component class.
        declared: Its declared values by attribute name, e.g. `takes`.

    Returns:
        What failed.
    """
    return [
        f"`{what}` is the value type `{value.type}`, which no module of "
        "components/value_types declares"
        for what, value in declared.items()
        if value.type is not None and value.type not in VALUE_TYPES
    ]


def _transform(transform: ItemTransform, work_dir: Path) -> list[str]:
    """Check a transform keeps every item, gives its value as declared and keeps the band.

    Args:
        transform: The transform, built from its example options.
        work_dir: An empty directory for a fake slide.

    Returns:
        What failed.
    """
    takes = transform.takes.resolve(transform.options)
    if "slide" in (takes.type, transform.gives.type) or takes.count == "one":
        return _one_item_transform(transform, takes, work_dir)
    failures = []
    with RunContext(chain.fake_inputs(transform, work_dir)) as run:
        for n in (1, 3):
            items = chain.fake_items(takes, n)
            values = items.values
            out = np.asarray(transform.transform(items, run).values)
            if out.ndim == 0 or len(out) != n:
                got = 0 if out.ndim == 0 else len(out)
                failures.append(
                    f"gave {got} values for {n}; a transform keeps every item"
                )
                continue
            taken = Value(
                type=None, dtype=str(values.dtype), shape=tuple(values.shape[1:])
            )
            want = transform.gives.resolve(transform.options).given(takes, taken)
            failures += _value_matches(want, out, "gives")
        if not failures:
            item = chain.fake_items(takes, 1).with_validity(FAKE_BAND)
            failures += _band_kept(transform, item, transform.transform(item, run))
    return failures


def _one_item_transform(
    transform: ItemTransform, takes: Value, work_dir: Path
) -> list[str]:
    """Check a transform of one item maps it to one that fits what it gives.

    A transform that takes or gives the slide needs the run; it is given the slide
    (or a fake item of what it takes) and the inputs it requires. One that takes
    one item, such as a stitched map, is given one fake item.

    Args:
        transform: The transform, built from its example options.
        takes: What it takes, resolved.
        work_dir: An empty directory for a fake slide and inputs.

    Returns:
        What failed.
    """
    with RunContext(chain.fake_inputs(transform, work_dir)) as run:
        contract = transform.link(takes)
        item = (
            run.slide_item()
            if takes.type == "slide"
            else chain.fake_items(replace(chain.known(takes), count="one"), 1)
        ).with_validity(FAKE_BAND)
        out = transform.transform(item, run)
    # Until masks are values, a step that gives a mask hands on the slide itself
    # with its band narrowed.
    makes_mask = transform.gives.type == "mask"
    failures = [] if makes_mask else _band_kept(transform, item, out)
    if len(out) != 1 or out.keys != item.keys:
        failures.append(
            f"gave {len(out)} items with keys {out.keys}; a transform keeps them"
        )
    if makes_mask:
        return failures
    taken = Value(
        type=takes.type,
        dtype=takes.dtype,
        shape=item.values.shape[1:],
        count=takes.count,
    )
    want = replace(contract.gives.given(contract.takes, taken), count="many")
    return failures + _value_matches(want, np.asarray(out.values), "gives")


def _band_kept(transform: ItemTransform, item: Items, out: Items) -> list[str]:
    """Check a transform that does not give the slide gives on the band it was given.

    Args:
        transform: The transform.
        item: What it was given, with a band that is not the default.
        out: What its `transform` gave.

    Returns:
        What failed.
    """
    if transform.gives.type == "slide" or out.validity is item.validity:
        return []
    return [
        (
            "gave another band than it was given; only a transform that gives the slide "
            "may change it"
        )
    ]


def _value_matches(declared: Value, values: np.ndarray, what: str) -> list[str]:
    """Check values fit their declaration.

    Args:
        declared: The declared value.
        values: One value per item, stacked.
        what: Which declaration, e.g. `gives`.

    Returns:
        What failed.
    """
    have = Value(type=None, dtype=str(values.dtype), shape=tuple(values.shape[1:]))
    if not declared.fits(have):
        return [f"{what} is declared as {declared}, but the values are {have}"]
    return []


def _text(value: object) -> bool:
    """Whether a value is a non-empty string.

    Args:
        value: Anything.

    Returns:
        True for a non-empty string.
    """
    return isinstance(value, str) and bool(value)


def _loader(loader: Loader, work_dir: Path) -> list[str]:
    """Check a loader names its weights and fetches a local file.

    Args:
        loader: The loader, built from its example options.
        work_dir: An empty directory for the weights file.

    Returns:
        What failed.
    """
    failures = []
    if not _text(loader.revision()):
        failures.append("revision() must return a non-empty string naming the weights")
    weights = work_dir / "weights.bin"
    weights.write_bytes(b"tiny weights")
    local = type(loader).from_options(offline.LOADERS[loader.name](weights))
    assert isinstance(local, Loader)
    cache = work_dir / "cache"
    cache.mkdir()
    fetched = local.fetch(cache)
    if not isinstance(fetched, Path) or not fetched.exists():
        failures.append(f"fetch returned {fetched!r}, which does not exist")
    revision = local.revision()
    if not _text(revision):
        failures.append("revision() must return a non-empty string after fetch")
    return failures


def _runtime(runtime: Runtime, work_dir: Path) -> list[str]:
    """Check a runtime loads tiny weights into a batch function.

    Args:
        runtime: The runtime, built from its example options.
        work_dir: An empty directory for the weights and its cache.

    Returns:
        What failed.
    """
    directory = work_dir / "weights"
    directory.mkdir()
    tiny = offline.RUNTIMES[runtime.name](directory)
    batch = tiny.batch
    run = runtime.load(
        tiny.weights,
        RuntimeContext(
            cache_dir=work_dir / "cache",
            shape=tuple(batch.shape[1:]),
            max_batch_size=len(batch),
        ),
    )
    if not callable(run):
        return [f"load returned {run!r}, not a function of a batch"]
    output = np.asarray(run(batch))
    failures = []
    if output.ndim == 0 or len(output) != len(batch):
        got = 0 if output.ndim == 0 else len(output)
        failures.append(
            f"the loaded function returned {got} rows for {len(batch)}; "
            "it maps each tile of a batch to one output"
        )
    providers = runtime.active_providers()
    if not isinstance(providers, list) or not all(_text(p) for p in providers):
        failures.append(f"active_providers() returned {providers!r}, not names")
    return failures


def _converter(converter: InputConverter, work_dir: Path) -> list[str]:
    """Check a converter's EAD entry and its input from a fake job.

    Args:
        converter: The converter, built from its example options.
        work_dir: An empty directory for the fake job and the input.

    Returns:
        What failed.
    """
    item = EmpaiaInput("input", slide="slide")
    failures = []
    fragment = converter.io_fragment(item)
    if not isinstance(fragment, dict) or not _text(fragment.get("type")):
        failures.append(
            f"io_fragment needs a string `type`, e.g. {{'type': 'wsi'}}; got {fragment!r}"
        )
    gateway = FakeGateway(work_dir, input_types={item.name: converter.ead_type})
    directory = work_dir / "input"
    directory.mkdir()
    value = asyncio.run(converter.materialize(gateway, item, directory))
    if not isinstance(value, Path) or value.parent != directory or not value.exists():
        failures.append(
            f"materialize returned {value!r}; it writes a file in the directory "
            "it is given"
        )
    if gateway.writes:
        failures.append("materialize wrote to EMPAIA; a converter only reads")
    return failures


def _publisher(publisher: Publisher, work_dir: Path) -> list[str]:
    """Check a publisher's EAD entry and its prepare-then-commit on a fake job.

    Args:
        publisher: The publisher, built from its example options.
        work_dir: An empty directory for the fake job and the sample file.

    Returns:
        What failed.
    """
    item = EmpaiaOutput("output", slide="slide")
    failures = []
    fragment = publisher.io_fragment(item)
    if not isinstance(fragment, dict) or fragment.get("type") not in publisher.emits:
        failures.append(
            f"io_fragment's `type` must be one it emits ({sorted(publisher.emits)}); "
            f"got {fragment!r}"
        )
    kind = VALUE_TYPES.get(publisher.reads_type)
    if kind is None or kind.format is None:
        return [
            *failures,
            f"reads_type `{publisher.reads_type}` is not a value type with a data format",
        ]
    sample = sample_artifact(kind.format, work_dir)
    if sample is None:
        return [
            *failures,
            (
                f"tests.components.helpers.empaia.SAMPLES has no `{kind.format.name}` "
                "file to publish; add a writer for the format"
            ),
        ]
    artifact, media_type = sample
    gateway = FakeGateway(work_dir)

    async def publish() -> list[tuple[str, str]]:
        """Prepare the publication, note the writes so far, then commit.

        Returns:
            The writes `prepare` made.
        """
        commit = await publisher.prepare(gateway, item, artifact, media_type)
        prepared = list(gateway.writes)
        await commit()
        return prepared

    prepared = asyncio.run(publish())
    if prepared:
        calls = ", ".join(call for call, _ in prepared)
        failures.append(f"prepare wrote to EMPAIA ({calls}); only its commit may")
    if len(gateway.writes) == len(prepared):
        failures.append("commit wrote nothing to EMPAIA")
    return failures
