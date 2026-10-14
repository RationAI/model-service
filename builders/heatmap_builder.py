import asyncio
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from fastapi import FastAPI
from ray import serve


logger = logging.getLogger(__name__)


class Config(TypedDict):
    num_threads: int
    max_concurrent_tasks: int


class _GeometryStorage:
    """Storage placeholder that allocates nothing.

    ``MaskBuilder`` only needs a storage object to derive the geometry of the mask, so
    handing it this placeholder keeps its geometry math authoritative without allocating
    the full-resolution accumulator.
    """

    def __new__(cls, shape: tuple[int, ...], dtype: Any, **kwargs: Any) -> Any:
        storage = super().__new__(cls)
        storage.shape = shape
        storage.dtype = dtype
        return storage


def _to_uint8(mask: np.ndarray) -> np.ndarray:
    """Scale a float mask to 0-255, mirroring ``(image * 255).cast(UCHAR)``."""
    return np.trunc(mask * 255).clip(0, 255).astype(np.uint8)


class MaskStripBuffer:
    """Accumulates the mask in strips instead of one slide-sized array.

    Every tile of a tile row overlaps the same ``tile_extent`` tall window, so the first
    ``stride`` rows of that window are final as soon as the tile row is done. Only the
    ``tile_extent - stride`` rows shared with the next tile row are carried over, which
    keeps the memory proportional to the width of the mask instead of its area.
    """

    def __init__(
        self,
        *,
        tile_extent: int,
        stride: int,
        mask_width: int,
        n_channels: int,
    ) -> None:
        self.tile_extent = tile_extent
        self.stride = stride
        self.carry_rows = tile_extent - stride
        self.accumulator = np.zeros((n_channels, tile_extent, mask_width), np.float32)
        self.overlap_counter = np.zeros(
            (n_channels, tile_extent, mask_width), np.uint16
        )
        self.base_row = 0

    def start_strip(self, base_row: int) -> None:
        """Slide the window onto the tile row that starts at ``base_row``."""
        if base_row == self.base_row:
            return
        if base_row != self.base_row + self.stride:
            raise ValueError(
                f"Expected the next strip at row {self.base_row + self.stride}, "
                f"got {base_row}."
            )
        if self.carry_rows:
            self.accumulator[:, : self.carry_rows] = self.accumulator[:, self.stride :]
            self.overlap_counter[:, : self.carry_rows] = self.overlap_counter[
                :, self.stride :
            ]
        self.accumulator[:, self.carry_rows :] = 0
        self.overlap_counter[:, self.carry_rows :] = 0
        self.base_row = base_row

    def add(self, mask_x: int, sample: np.ndarray) -> None:
        """Add a single tile prediction to the strip."""
        columns = slice(mask_x, mask_x + sample.shape[-1])
        rows = slice(0, sample.shape[-2])
        self.accumulator[:, rows, columns] += sample
        self.overlap_counter[:, rows, columns] += 1

    def average(self, row_start: int, row_end: int) -> np.ndarray:
        """Average the finished window rows ``[row_start, row_end)``."""
        rows = slice(row_start - self.base_row, row_end - self.base_row)
        return self.accumulator[:, rows] / self.overlap_counter[:, rows].clip(min=1)


@dataclass
class _Progress:
    """Tracks a single mask build and publishes it next to the mask."""

    output_path: str
    slide_path: str
    strips_total: int
    tiles_total: int
    rows_total: int
    started: float = field(default_factory=time.monotonic)
    strips_done: int = 0
    rows_done: int = 0
    tiles_done: int = 0

    def report(self, status: str, error: str | None = None) -> None:
        elapsed = time.monotonic() - self.started
        remaining = self.rows_total - self.rows_done
        eta = elapsed * remaining / self.rows_done if self.rows_done else None
        path = Path(f"{self.output_path}.progress.json")
        tmp_path = path.with_name(f".{path.name}.tmp")
        tmp_path.write_text(
            json.dumps(
                {
                    "status": status,
                    "slide_path": self.slide_path,
                    "output_path": self.output_path,
                    "strips_done": self.strips_done,
                    "strips_total": self.strips_total,
                    "rows_done": self.rows_done,
                    "rows_total": self.rows_total,
                    "tiles_done": self.tiles_done,
                    "tiles_total": self.tiles_total,
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": round(eta, 1) if eta is not None else None,
                    "updated_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                    "error": error,
                },
                indent=2,
            )
        )
        os.replace(tmp_path, path)


fastapi = FastAPI()


@serve.deployment(num_replicas="auto")
@serve.ingress(fastapi)
class HeatmapBuilder:
    num_threads: int
    max_concurrent_tasks: int

    async def reconfigure(self, config: Config) -> None:
        self.num_threads = config["num_threads"]
        self.max_concurrent_tasks = config["max_concurrent_tasks"]

    @fastapi.post("/")
    async def root(
        self,
        model_id: str,
        slide_path: str,
        tissue_mask_path: str,
        output_path: str,
        stride_fraction: float,
        output_bigtiff_tile_height: int,
        output_bigtiff_tile_width: int,
    ) -> str:
        import pyvips
        from ratiopath.masks.mask_builders import MaskBuilder
        from ratiopath.openslide import OpenSlide
        from ratiopath.tiling import grid_tiles

        from misc.fetch_tissue_tile import fetch_tissue_tile

        model = serve.get_app_handle(model_id)
        model_config = await model.get_config.remote()
        tile_size: int = model_config["tile_size"]
        output_tile_size: int = model_config["output_tile_size"]
        n_channels: int = model_config["n_channels"]
        stride: int = round(stride_fraction * tile_size)

        loop = asyncio.get_running_loop()
        with (
            OpenSlide(slide_path) as slide,
            OpenSlide(tissue_mask_path) as tissue_slide,
            ThreadPoolExecutor(max_workers=self.num_threads) as executor,
        ):
            level = slide.closest_level(model_config["mpp"])
            mpp_x, mpp_y = slide.slide_resolution(level)
            extent_x, extent_y = slide.level_dimensions[level]

            tissue_level = tissue_slide.closest_level(model_config["mpp"])
            tissue_extent_x, tissue_extent_y = tissue_slide.level_dimensions[
                tissue_level
            ]
            scale_x = tissue_extent_x / extent_x
            scale_y = tissue_extent_y / extent_y

            # Take the mask geometry from ``MaskBuilder`` so that the strips land on
            # exactly the pixels a full-size accumulator would produce.
            geometry = MaskBuilder(
                source_extents=(extent_y, extent_x),
                source_tile_extent=tile_size,
                output_tile_extent=output_tile_size,
                stride=stride,
                n_channels=n_channels,
                storage=_GeometryStorage,  # type: ignore[arg-type]
            )
            mask_height = int(geometry.mask_extents[0])
            mask_width = int(geometry.mask_extents[1])
            aligned = (
                np.all(geometry.mask_extents == geometry.span)
                and np.all(geometry.upscale_factor == 1)
                and np.all(geometry.mask_stride == stride)
            )
            if not aligned:
                raise NotImplementedError(
                    "The heatmap builder can stream the mask only when model tiles "
                    f"map 1:1 onto mask pixels (tile_size={tile_size}, "
                    f"output_tile_size={output_tile_size}, stride={stride})."
                )
            mask_stride_x = int(geometry.mask_stride[1])
            output_height = min(mask_height, extent_y)
            output_width = min(mask_width, extent_x)
            num_tile_rows = (mask_height - tile_size) // stride + 1
            num_tile_columns = (mask_width - tile_size) // stride + 1

            strips = MaskStripBuffer(
                tile_extent=tile_size,
                stride=stride,
                mask_width=mask_width,
                n_channels=n_channels,
            )
            progress = _Progress(
                output_path=output_path,
                slide_path=slide_path,
                strips_total=num_tile_rows + int(strips.carry_rows > 0),
                tiles_total=num_tile_rows * num_tile_columns,
                rows_total=output_height,
            )
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            progress.report("running")
            logger.info(
                "heatmap %s: mask %dx%d, %d strips, %d tiles",
                output_path,
                mask_width,
                mask_height,
                progress.strips_total,
                progress.tiles_total,
            )

            async def process_tile(x: int, y: int) -> None:
                tile = await loop.run_in_executor(
                    executor,
                    fetch_tissue_tile,
                    slide,
                    tissue_slide,
                    x,
                    y,
                    level,
                    scale_x,
                    scale_y,
                    tissue_level,
                    tile_size,
                )
                if tile is None:
                    progress.tiles_done += 1
                    return

                prediction = await model.predict.remote(tile)
                arr = np.asarray(prediction, dtype=np.float32)

                if arr.ndim == 2:
                    batch = arr[np.newaxis, np.newaxis, ...]
                elif arr.ndim == 3:
                    batch = arr[np.newaxis, ...]
                else:
                    raise ValueError(f"Unexpected prediction shape: {arr.shape}")

                sample = np.broadcast_to(
                    batch, (*batch.shape[:2], output_tile_size, output_tile_size)
                )[0]
                strips.add(mask_x=(x // stride) * mask_stride_x, sample=sample)
                progress.tiles_done += 1

            # The mask is written to a temporary file strip by strip and is handed to
            # libvips only once it is complete, so it never has to fit in memory.
            raw_fd, raw_path = tempfile.mkstemp(prefix="heatmap_", suffix=".mask")
            os.close(raw_fd)
            try:
                output = np.memmap(
                    raw_path,
                    dtype=np.uint8,
                    mode="w+",
                    shape=(output_height, output_width),
                )

                def write_rows(row_start: int, row_end: int) -> None:
                    """Store the finished mask rows ``[row_start, row_end)``."""
                    end = min(row_end, output_height)
                    if end <= row_start:
                        return
                    mask = _to_uint8(strips.average(row_start, end))
                    output[row_start:end] = mask[0, :, :output_width]

                tasks: set[asyncio.Task[Any]] = set()
                current_row: int | None = None
                for x, y in grid_tiles(
                    slide_extent=(extent_x, extent_y),
                    tile_extent=(tile_size, tile_size),
                    stride=(stride, stride),
                ):
                    tile_x, tile_y = int(x), int(y)
                    if tile_y != current_row:
                        if tasks:
                            done, _ = await asyncio.wait(tasks)
                            for task in done:
                                task.result()
                            tasks.clear()
                            write_rows(strips.base_row, strips.base_row + stride)
                            progress.strips_done += 1
                            progress.rows_done = min(
                                progress.rows_done + stride, output_height
                            )
                            progress.report("running")
                            logger.info(
                                "heatmap %s: strip %d/%d, rows %d/%d, tiles %d/%d",
                                output_path,
                                progress.strips_done,
                                progress.strips_total,
                                progress.rows_done,
                                output_height,
                                progress.tiles_done,
                                progress.tiles_total,
                            )
                        strips.start_strip(tile_y)
                        current_row = tile_y

                    if len(tasks) >= self.max_concurrent_tasks:
                        done, tasks = await asyncio.wait(
                            tasks, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done:
                            task.result()
                    tasks.add(asyncio.create_task(process_tile(tile_x, tile_y)))

                if tasks:
                    done, _ = await asyncio.wait(tasks)
                    for task in done:
                        task.result()

                # The last tile row has no successor to drain its window, so flush every
                # strip the loop has not written yet.
                for row_start in range(strips.base_row, mask_height, stride):
                    write_rows(row_start, row_start + stride)
                    progress.strips_done += 1
                    progress.rows_done = min(progress.rows_done + stride, output_height)
                progress.report("running")

                output.flush()
                # libvips reads the mask straight out of the memory-mapped file, so the
                # buffer has to stay alive until the pyramid has been written.
                raw_buffer = output.data
                mask_image = pyvips.Image.new_from_memory(
                    raw_buffer, output_width, output_height, 1, "uchar"
                )
                mask_image.tiffsave(
                    output_path,
                    bigtiff=True,
                    compression=pyvips.enums.ForeignTiffCompression.DEFLATE,
                    tile=True,
                    tile_width=output_bigtiff_tile_width,
                    tile_height=output_bigtiff_tile_height,
                    xres=1000 / mpp_x,
                    yres=1000 / mpp_y,
                    pyramid=True,
                )
            except Exception as error:
                progress.report("failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                Path(raw_path).unlink(missing_ok=True)

            progress.rows_done = output_height
            progress.report("done")

        return output_path


app = HeatmapBuilder.bind()  # type: ignore[attr-defined]
