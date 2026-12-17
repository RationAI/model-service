"""The `cls_mean_pool` transform: a ViT's class token and the mean of its patch tokens."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
from pydantic import Field

from components import Options, Transform, Value


class ClsMeanPoolOptions(Options):
    """Options of the `cls_mean_pool` transform.

    Attributes:
        registers: Register tokens between the class token and the patch tokens.
    """

    registers: int = Field(
        0,
        ge=0,
        description=(
            "Register tokens after the class token, left out of the mean "
            "(Virchow2 has 4)."
        ),
        strict=True,
    )


class ClsMeanPool(Transform):
    """Pools a ViT's tokens into two vectors: the class token and the patch mean.

    `post: [{use: cls_mean_pool, registers: 4}]` turns Virchow2's tokens
    `(1 + registers + patches, dim)` into `(2, dim)`, the summaries
    `[global, local_mean]`. It runs in the model, so only the two
    vectors leave the replica.

    The mean is computed with PyTorch, the way the encoder's own code pools,
    so the features match it bit for bit; PyTorch must be installed where
    the transform runs.
    """

    name = "cls_mean_pool"
    Options = ClsMeanPoolOptions
    example_options: ClassVar[dict[str, Any]] = {"registers": 4}
    takes: ClassVar[Value] = Value(type=None, dtype="float32", shape=("tokens", "dim"))
    gives: ClassVar[Value] = Value(type="embedding", dtype="float32", shape=(2, "dim"))
    options: ClsMeanPoolOptions

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Replace each item's tokens with its class token and patch mean.

        Args:
            values: Tokens, `(items, tokens, dim)`.

        Returns:
            The pooled vectors, `(items, 2, dim)`.
        """
        import torch

        tokens = torch.from_numpy(values)
        patches = tokens[:, 1 + self.options.registers :]
        pooled = torch.stack([tokens[:, 0], patches.mean(dim=1)], dim=1)
        return pooled.numpy()
