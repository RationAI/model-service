"""A pipeline's `providers.empaia`: the one EMPAIA app the pipeline becomes.

```yaml
providers:
  empaia:
    name: Prostate cancer heatmap     # the app's name, at most 30 characters
    name_short: ProstHM
    description: Classifies prostate tissue and shows the scores as a heatmap.
    modes:
      standalone: {parameters: [stride_fraction]}   # standalone parameters
      preprocessing: {triggers: [{tissue: PROSTATE, stain: H_AND_E}]}
    inputs:                           # optional: slide is wsi, region_of_interest rectangle
      region_of_interest: {type: rectangle}
    outputs:
      heatmap: {type: continuous_pixelmap}
    viewer: {outputs: {heatmap: {render: shader, …}}}
```

Each input's `type` picks its converter, and an output's `type` with the
value type it writes picks its publisher; other keys are that component's
options. Each listed output must be a value the pipeline publishes; the app
publishes them in the order listed, and a published value left out stays a
file of the run. Loading checks
that every input has a converter and exactly one is the slide, that preprocessing (started with a
slide alone) needs no other input, that parameters are plain per-run
settings, that each output has a publisher that takes what it writes,
and EMPAIA's limits on names.

`EMPAIA` is the catalog's `PipelineSection` for the key; read a pipeline's
app with `pipeline.offer(EMPAIA)`. The package splits by concern: `fields`
holds the keys a file may write, `resolution` picks the converters and
publishers and runs the checks, and `lookup` picks a converter or publisher
by its declared type, at load and again at job time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model_service.catalog.pipelines.section import PipelineSection
from model_service.providers.empaia.section.resolution import (
    ResolvedEmpaiaApp,
    resolve_empaia,
)


if TYPE_CHECKING:
    from model_service.catalog.context import ResolveContext
    from model_service.catalog.pipelines.declaration import Pipeline


class EmpaiaSection(PipelineSection[ResolvedEmpaiaApp]):
    """`providers.empaia`: the EMPAIA app a pipeline becomes."""

    key = "empaia"
    description = "The EMPAIA app the pipeline becomes."

    def resolve(
        self, ctx: ResolveContext, raw: object, pipeline: Pipeline
    ) -> ResolvedEmpaiaApp | None:
        """Resolve the app and run the EMPAIA checks.

        Args:
            ctx: Resolves the converters and publishers and collects errors.
            raw: The `providers.empaia` value.
            pipeline: The pipeline, resolved without its offers.

        Returns:
            The app, or None after an error.
        """
        return resolve_empaia(ctx, raw, pipeline)


EMPAIA = EmpaiaSection()


__all__ = ["EMPAIA", "EmpaiaSection", "ResolvedEmpaiaApp"]
