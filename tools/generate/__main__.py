"""Write the catalog JSON Schemas and the reference docs from the code.

Usage: uv run -m tools.generate [--check]

Writes `catalog/.schemas/`, the schema line at the top of each catalog file
and `docs/reference/`. With `--check` it writes nothing and exits 1 if any of
them is stale, which `tests/test_generated.py` checks too.
"""

import sys
from pathlib import Path

from tools.generate import stale, write


REPO = Path(__file__).resolve().parents[2]
check = "--check" in sys.argv

paths = stale(REPO) if check else write(REPO)
for path in paths:
    print(path)
if check and paths:
    sys.exit("Stale; run: uv run -m tools.generate")
