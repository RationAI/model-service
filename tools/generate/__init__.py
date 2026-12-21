"""Generated files: catalog JSON Schemas and the reference docs.

`generated(repo)` computes every generated file from the component classes and
the format modules; `uv run -m tools.generate` writes them and a test fails
when the committed copies differ. The generated files are:

- `catalog/.schemas/<folder>.schema.json` and `<folder>.patch.schema.json`
  for model and pipeline files;
- the `# yaml-language-server: $schema=…` first line of each catalog file;
- `docs/reference/components.md`, `formats.md` and `pipelines.md`.
"""

from __future__ import annotations

from pathlib import Path

from model_service import catalog as catalogs
from model_service.composition.catalog import SECTIONS
from model_service.registry import default_registry
from tools.generate.components_page import components_page
from tools.generate.formats_page import formats_page
from tools.generate.pipelines_page import pipelines_page
from tools.generate.schemas import linked_files, schema_files


CATALOG = Path("catalog")
ENVIRONMENTS = Path("deploy/helm/environments")
REFERENCE = Path("docs/reference")


def generated(repo: Path) -> dict[Path, str]:
    """Every generated file's content.

    Args:
        repo: The repository root.

    Returns:
        Contents by path relative to `repo`.
    """
    registry = default_registry()
    return {
        **schema_files(registry, CATALOG),
        **linked_files(repo, CATALOG, ENVIRONMENTS),
        REFERENCE / "components.md": components_page(registry),
        REFERENCE / "formats.md": formats_page(registry),
        REFERENCE / "pipelines.md": pipelines_page(
            catalogs.load_catalog(repo / CATALOG, registry=registry, sections=SECTIONS)
        ),
    }


def stale(repo: Path) -> list[Path]:
    """The generated files whose committed copy differs, and leftovers.

    A leftover is a file in `catalog/.schemas/` or `docs/reference/` that
    generation no longer writes.

    Args:
        repo: The repository root.

    Returns:
        Paths relative to `repo`, sorted.
    """
    return _stale(repo, generated(repo))


def write(repo: Path) -> list[Path]:
    """Write every generated file that changed and remove leftovers.

    Args:
        repo: The repository root.

    Returns:
        The paths written or removed, relative to `repo`.
    """
    files = generated(repo)
    changed = _stale(repo, files)
    _put(repo, files, changed)
    return changed


def _put(repo: Path, files: dict[Path, str], changed: list[Path]) -> None:
    """Write each changed path from `files`, removing the ones it lacks.

    Args:
        repo: The repository root.
        files: What generation writes, by path relative to the root.
        changed: The paths to write or remove.
    """
    for path in changed:
        target = repo / path
        if path in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(files[path])
        else:
            target.unlink()


def _stale(repo: Path, files: dict[Path, str]) -> list[Path]:
    """The generated files that differ from the repository, or that it holds but generation no longer writes.

    Args:
        repo: The repository root.
        files: What generation writes, by path relative to the root.

    Returns:
        The stale paths, relative to the root, sorted.
    """
    differ = {
        path
        for path, text in files.items()
        if not (repo / path).is_file() or (repo / path).read_text() != text
    }
    leftovers = {
        path.relative_to(repo)
        for folder in (CATALOG / ".schemas", REFERENCE)
        for path in (repo / folder).glob("*")
        if path.relative_to(repo) not in files
    }
    return sorted(differ | leftovers)
