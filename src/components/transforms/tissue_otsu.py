"""The `tissue_otsu` item transform: narrows the slide's band to the tissue multi-Otsu finds."""

from __future__ import annotations

from typing import TYPE_CHECKING

from components.transforms._narrowing import SlideNarrowing


if TYPE_CHECKING:
    from components import RunContext, Validity


class TissueOtsu(SlideNarrowing):
    """Finds tissue on the slide's coarse level and narrows the band to it.

    Put it before `tiles` to leave empty glass out: a `{step: tissue_otsu, from: {slide: slide},
    keep_as: tissue}` step whose name `tiles` lists under `masks`. Detection is ratiopath's `tissue_mask` (grayscale,
    multi-Otsu, closing and opening) on the level closest to 8 µm/px, with
    transparent regions counted as white. Multi-Otsu treats only the
    brightest class as glass, so on a slide with little tissue and a large
    white fill real glass can come out as tissue: filtering then skips less,
    it never drops tissue. A slide with no level coarse enough, or too
    uniform to threshold, is refused; use a pipeline without this transform.
    """

    name = "tissue_otsu"

    def narrowed(self, band: Validity, run: RunContext) -> Validity:
        """Add the tissue mask as a layer over the level it was found on.

        Args:
            band: Where the slide is valid so far.
            run: The run's artifacts.

        Returns:
            The band with the tissue layer added.

        Raises:
            InvalidInvocation: The slide has no level coarse enough for
                tissue detection or is too uniform for it.
        """
        from components.slides.tissue import find_tissue

        tissue = find_tissue(run.slide())
        return band.narrow_raster(tissue.pixels, run.level_placement(tissue.level))
