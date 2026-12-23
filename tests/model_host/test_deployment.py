"""The host reads back the model Helm hands it in `user_config`."""

from __future__ import annotations

from pathlib import Path

from model_service.catalog.models import resolve_model
from model_service.model_host.deployment import DEFAULT_CACHE_ROOT, host_config
from tests.support.model_documents import model_document


def test_the_host_reads_back_the_model_the_catalog_resolved() -> None:
    declaration = model_document()
    user_config = {"id": "small", "declaration": declaration}

    model, cache_root = host_config(user_config | {"cache_root": "/cache"})
    _, default_root = host_config(user_config)

    assert (model.id, model.digest) == (
        "small",
        resolve_model("small", declaration).digest,
    )
    assert (cache_root, default_root) == (Path("/cache"), Path(DEFAULT_CACHE_ROOT))
