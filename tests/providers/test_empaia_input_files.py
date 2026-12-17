"""Input files: slides keep the names readers rely on."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from components.providers.empaia.converters.wsi import link_slide


class LinkSlideTests(unittest.TestCase):
    def test_mirax_slide_is_linked_with_its_data_directory(self) -> None:
        with TemporaryDirectory() as directory:
            shared = Path(directory) / "shared"
            (shared / "slide").mkdir(parents=True)
            (shared / "slide.mrxs").write_text("index")
            (shared / "slide" / "Slidedat.ini").write_text("data")
            workspace = Path(directory) / "workspace" / "inputs" / "slide"
            workspace.mkdir(parents=True)

            link = link_slide(shared / "slide.mrxs", workspace)

            self.assertEqual(link, workspace / "slide.mrxs")
            self.assertEqual(link.read_text(), "index")
            self.assertEqual((workspace / "slide" / "Slidedat.ini").read_text(), "data")

    def test_single_file_slide_keeps_its_extension(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "scan.svs"
            source.write_text("svs")
            workspace = Path(directory) / "in"
            workspace.mkdir()

            link = link_slide(source, workspace)

            self.assertEqual(link.name, "scan.svs")
            self.assertEqual(
                sorted(p.name for p in link.parent.iterdir()), ["scan.svs"]
            )
