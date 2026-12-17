"""Tiny ONNX graphs standing in for real weights, built with `onnx.helper`.

Every graph takes uint8 RGB tiles `(N, 3, T, T)` like the real ONNX models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import ArrayLike


OPSET = 17
IR_VERSION = 8


def scores(
    path: Path,
    *,
    shift: float = -4.0,
    sigmoid: bool = True,
    input_name: str = "input",
    output_name: str = "output",
) -> Path:
    """A classifier: `sigmoid(8 * mean / 255 + shift)` per tile, `(N, 1)`.

    Args:
        path: Where to write the graph.
        shift: Added after scaling; `inf` makes every score infinite.
        sigmoid: False returns the logits.
        input_name: The graph input's name.
        output_name: The graph output's name.

    Returns:
        The path.
    """
    axes = [1, 2, 3]
    nodes = [
        helper.make_node("Cast", [input_name], ["x"], to=TensorProto.FLOAT),
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=axes, keepdims=1),
        helper.make_node("Div", ["mean", "c255"], ["unit"]),
        helper.make_node("Mul", ["unit", "scale"], ["scaled"]),
        helper.make_node("Add", ["scaled", "shift"], ["_logits"]),
    ]
    last = "_logits"
    if sigmoid:
        nodes.append(helper.make_node("Sigmoid", [last], ["_probs"]))
        last = "_probs"
    nodes.append(helper.make_node("Reshape", [last, "flat"], [output_name]))
    constants: dict[str, ArrayLike] = {
        "c255": np.float32(255),
        "scale": np.float32(8),
        "shift": np.float32(shift),
        "flat": np.array([-1, 1], dtype=np.int64),
    }
    return _save(path, nodes, constants, input_name, output_name, ["N", 1])


def linear_head(path: Path, weight: np.ndarray, bias: np.ndarray) -> Path:
    """A head over embeddings: `softmax(features @ weight + bias)`, `(N, C)`.

    Unlike the tile graphs, it takes float32 features `(N, D)`.

    Args:
        path: Where to write the graph.
        weight: `(D, C)`.
        bias: `(C,)`.

    Returns:
        The path.
    """
    nodes = [
        helper.make_node("MatMul", ["features", "weight"], ["product"]),
        helper.make_node("Add", ["product", "bias"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["scores"], axis=1),
    ]
    constants = {
        "weight": weight.astype(np.float32),
        "bias": bias.astype(np.float32),
    }
    return _save(
        path,
        nodes,
        constants,
        "features",
        "scores",
        ["N", weight.shape[1]],
        input_type=TensorProto.FLOAT,
        input_shape=["N", weight.shape[0]],
    )


def _save(
    path: Path,
    nodes: list[onnx.NodeProto],
    constants: Mapping[str, ArrayLike],
    input_name: str,
    output_name: str,
    out_shape: list[int | str],
    *,
    input_type: int = TensorProto.UINT8,
    input_shape: list[int | str] | None = None,
) -> Path:
    graph = helper.make_graph(
        nodes,
        "stand-in",
        [
            helper.make_tensor_value_info(
                input_name, input_type, input_shape or ["N", 3, "T", "T"]
            )
        ],
        [helper.make_tensor_value_info(output_name, TensorProto.FLOAT, out_shape)],
        [numpy_helper.from_array(np.asarray(v), k) for k, v in constants.items()],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=IR_VERSION,
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path
