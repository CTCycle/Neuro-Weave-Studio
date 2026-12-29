# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

# pyright: reportUnknownLambdaType=false, reportUnknownArgumentType=false, reportUnknownMemberType=false

"""Compare the values computed by every native backend with the Keras reference."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from math import erf, prod
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_native_backend_parity import edge, native_parity_backends, node, require_backend

from common.catalogs.loader import get_node_catalog
from compilation.compiler import compile_to_ir
from domain.enums import ExecutionBackend
from domain.graph import ModelGraph
from exporters.keras_exporter import KerasSourceExporter
from models.native_runtime import build_native_model, forward_native
from services.validation_service import ValidationService
from validation.graph_utils import ordered_incoming_edges

FILL = 0.1
Case = tuple[str, dict[str, Any], list[list[int]]]
# Input dtypes of nodes that do not take float32 on every port.
INPUT_DTYPES = {
    "attention.causal_self": ["float32", "bool"],
    "layer.embedding": ["int64"],
    "math.take_along_axis": ["float32", "int32"],
    "math.where": ["bool", "float32", "float32"],
}


###############################################################################
def _to_numpy(value: Any) -> np.ndarray:
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


###############################################################################
def _graph(definition_id: str, parameters: dict[str, Any], shapes: list[list[int]]) -> ModelGraph:
    ports = [port.id for port in get_node_catalog().get(definition_id, 1).inputs]
    dtypes = INPUT_DTYPES.get(definition_id, ["float32"] * len(shapes))
    inputs = [
        node(f"input_{index}", "input.tensor", {"shape": shape, "dtype": dtype})
        for index, (shape, dtype) in enumerate(zip(shapes, dtypes, strict=False))
    ]
    return ModelGraph(
        nodes=[*inputs, node("operation", definition_id, parameters)],
        edges=[
            edge(f"edge_{index}", item.id, "operation", ports[min(index, len(ports) - 1)])
            for index, item in enumerate(inputs)
        ],
    )


###############################################################################
def _inputs(definition_id: str, shapes: list[list[int]]) -> list[np.ndarray]:
    generator = np.random.default_rng(7)
    if definition_id == "attention.causal_self":
        query, *masks = (generator.normal(size=(2, *shape)) for shape in shapes)
        masks = [mask > 0 for mask in masks]
        for mask in masks:
            # One sequence starts with padding, the other holds nothing else.
            mask[0, 0], mask[1] = False, False
        return [query.astype("float32"), *masks]
    if definition_id == "layer.embedding":
        return [generator.integers(0, 10, (2, *shape)) for shape in shapes]
    if definition_id == "math.take_along_axis":
        return [
            generator.normal(size=(2, *shapes[0])).astype("float32"),
            generator.integers(-2, 2, (2, *shapes[1])).astype("int32"),
        ]
    if definition_id == "math.where":
        condition, when_true, when_false = (generator.normal(size=(2, *s)) for s in shapes)
        # Multiplying by a mask would turn an unselected infinity into NaN.
        when_true[..., 0], when_false[..., 0] = np.inf, -np.inf
        return [condition > 0, when_true.astype("float32"), when_false.astype("float32")]
    return [generator.normal(size=(2, *shape)).astype("float32") for shape in shapes]


###############################################################################
def _weight(path: str, shape: Any, split_bias: bool) -> np.ndarray:
    """One value for every weight, so layouts that differ between frameworks still agree."""

    value = np.full(tuple(int(item) for item in shape), FILL, dtype="float32")
    if "moving_mean" in path:
        value[:] = 0
    elif "moving_variance" in path:
        value[:] = 1
    elif split_bias and "bias" in path and value.ndim == 2:
        # Keras and TensorFlow GRU cells keep separate input and recurrent bias rows.
        value[0] = 0
    return value


###############################################################################
def _is_gru(definition_id: str, parameters: dict[str, Any]) -> bool:
    return definition_id == "recurrent.gru" or parameters.get("cell") == "gru"


###############################################################################
def _keras_output(
    definition_id: str,
    parameters: dict[str, Any],
    inputs: list[np.ndarray],
    weights: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    keras: Any = pytest.importorskip("keras")
    build_model = importlib.import_module("models.keras_worker").build_model
    # TensorFlow has no channels-first CPU kernels: run the reference channels-last.
    channels_first = parameters.get("data_format") == "channels_first"
    if channels_first:
        parameters = {**parameters, "data_format": "channels_last"}
        inputs = [np.moveaxis(value, 1, -1) for value in inputs]
    model = build_model(
        _graph(definition_id, parameters, [list(value.shape[1:]) for value in inputs])
    )
    variables = [item for item in model.weights if "seed" not in item.path]
    if weights is None:
        split_bias = _is_gru(definition_id, parameters)
        weights = [_weight(item.path, item.shape, split_bias) for item in variables]
    for variable, value in zip(variables, weights, strict=True):
        variable.assign(value)
    tensors = [keras.ops.convert_to_tensor(value) for value in inputs]
    result = model(tensors if len(tensors) > 1 else tensors[0], training=False)
    output = _to_numpy(result[0] if isinstance(result, (list, tuple)) else result)
    if channels_first and output.ndim == inputs[0].ndim:
        output = np.moveaxis(output, -1, 1)
    return output, weights


###############################################################################
def _native_handle(backend: ExecutionBackend, graph: ModelGraph, inputs: list[np.ndarray]) -> Any:
    convert = {
        ExecutionBackend.TENSORFLOW: ("tensorflow", "constant"),
        ExecutionBackend.PYTORCH: ("torch", "as_tensor"),
        ExecutionBackend.JAX: ("jax.numpy", "asarray"),
    }[backend]
    factory = getattr(importlib.import_module(convert[0]), convert[1])
    return build_native_model(
        graph, backend, zero_parameters=False, input_values=[factory(value) for value in inputs]
    )


###############################################################################
def _native_variables(handle: Any) -> dict[str, Any]:
    if handle.backend is ExecutionBackend.PYTORCH:
        return dict(handle.model.named_parameters())
    if handle.backend is ExecutionBackend.TENSORFLOW:
        return {item.name: item for item in handle.model.variables if "moving" not in item.name}
    flatten = importlib.import_module("flax.traverse_util").flatten_dict
    return flatten(handle.variables, sep="/")


###############################################################################
def _assign_native(handle: Any, values: dict[str, np.ndarray]) -> None:
    if handle.backend is ExecutionBackend.PYTORCH:
        torch = importlib.import_module("torch")
        with torch.no_grad():
            for name, parameter in handle.model.named_parameters():
                parameter.copy_(torch.as_tensor(values[name]))
    elif handle.backend is ExecutionBackend.TENSORFLOW:
        for name, variable in _native_variables(handle).items():
            variable.assign(values[name])
    else:
        jnp = importlib.import_module("jax.numpy")
        unflatten = importlib.import_module("flax.traverse_util").unflatten_dict
        handle.variables = unflatten(
            {name: jnp.asarray(value) for name, value in values.items()}, sep="/"
        )


###############################################################################
def _uniform_native_weights(handle: Any, split_bias: bool) -> dict[str, np.ndarray]:
    values: dict[str, np.ndarray] = {}
    for name, variable in _native_variables(handle).items():
        if name.startswith("batch_stats"):
            values[name] = np.asarray(variable)
            continue
        values[name] = _weight(name, variable.shape, split_bias)
        # PyTorch and Flax expose the same input bias as a separate vector.
        if "bias_ih" in name or name.endswith("in/bias"):
            values[name] = np.zeros_like(values[name])
    return values


###############################################################################
def _assert_native_matches(
    backend: ExecutionBackend,
    case: Case,
    expected: np.ndarray,
    inputs: list[np.ndarray],
    native_weights: Callable[[Any], dict[str, np.ndarray]] | None = None,
) -> None:
    definition_id, parameters, shapes = case
    graph = _graph(definition_id, parameters, shapes)
    result = ValidationService(get_node_catalog()).validate(graph, backend, False)
    assert result.valid, result.diagnostics
    summary = next(item for item in result.shape_summaries if item.node_id == "operation")
    handle = _native_handle(backend, graph, inputs)
    if native_weights is None:
        values = _uniform_native_weights(handle, _is_gru(definition_id, parameters))
    else:
        values = native_weights(handle)
    _assign_native(handle, values)
    outputs = [_to_numpy(item) for item in forward_native(handle)]

    assert len(outputs) == len(summary.outputs)
    inferred = next(iter(summary.outputs.values()))
    assert [None, *outputs[0].shape[1:]] == inferred.shape
    assert str(outputs[0].dtype) == inferred.dtype.value
    assert handle.parameter_count() == summary.parameter_count
    np.testing.assert_allclose(outputs[0], expected, rtol=1e-3, atol=1e-4)


###############################################################################
def _spatial(dimensions: int, channels: int = 2, size: int = 7) -> list[list[int]]:
    return [[size] * dimensions + [channels]]


CASES: list[Case] = []
for dims in (1, 2, 3):
    channels_first_shape = [[2] + [7] * dims]
    convolution = {"filters": 4, "kernel_size": [3] * dims, "strides": [1] * dims}
    CASES.extend(
        [
            (f"conv.conv{dims}d", {**convolution, "groups": 2}, _spatial(dims)),
            (f"conv.conv{dims}d", {**convolution, "strides": [2] * dims}, _spatial(dims)),
            (
                f"conv.conv{dims}d",
                {**convolution, "data_format": "channels_first", "padding": "valid"},
                channels_first_shape,
            ),
            ("conv.padding", {"dimensions": dims, "padding": [[1, 2]] * dims}, _spatial(dims)),
            (
                "conv.cropping",
                {"dimensions": dims, "cropping": [[2, 1]] * dims, "data_format": "channels_first"},
                channels_first_shape,
            ),
            ("conv.upsampling", {"dimensions": dims, "size": [2] * dims}, _spatial(dims)),
        ]
    )
    CASES.extend(
        [
            (
                f"conv.{mode}_pool{dims}d",
                {"pool_size": [3] * dims, "strides": [2] * dims, "padding": "same"},
                _spatial(dims, size=6),
            )
            for mode in ("average", "max")
        ]
    )
    CASES.extend(
        [
            (
                "conv.transposed",
                {
                    "dimensions": dims,
                    "filters": 3,
                    "kernel_size": [kernel] * dims,
                    "strides": [stride] * dims,
                    "padding": padding,
                    **extra,
                },
                _spatial(dims, size=5),
            )
            for kernel, stride, padding, extra in (
                (3, 2, "same", {}),
                (2, 3, "valid", {}),
                (4, 2, "same", {"output_padding": [1] * dims}),
            )
        ]
    )
CASES.extend(
    [
        ("conv.conv1d", {"filters": 4, "kernel_size": [3], "dilation_rate": [2]}, _spatial(1)),
        (
            "conv.conv2d",
            {"filters": 4, "kernel_size": [3, 3], "dilation_rate": [2, 2]},
            _spatial(2),
        ),
        (
            "conv.depthwise",
            {"dimensions": 1, "kernel_size": [3], "dilation_rate": [2]},
            _spatial(1),
        ),
        (
            "conv.separable",
            {"filters": 3, "kernel_size": [3, 3], "dilation_rate": [2, 2]},
            _spatial(2),
        ),
        (
            "conv.separable",
            {"dimensions": 1, "filters": 3, "kernel_size": [3], "depth_multiplier": 2},
            _spatial(1),
        ),
        ("conv.separable", {"filters": 3, "kernel_size": [3, 3]}, _spatial(2)),
        ("layer.batch_norm", {"epsilon": 0.1}, [[3, 4]]),
        ("layer.batch_norm", {"axis": 1}, [[3, 5, 4]]),
        ("layer.layer_norm", {}, [[3, 4]]),
        ("layer.layer_norm", {"axis": [-2, -1]}, [[3, 5, 4]]),
        ("layer.rms_norm", {}, [[3, 4]]),
        ("layer.group_norm", {"groups": 2}, [[3, 4]]),
        ("layer.unit_norm", {}, [[3, 4]]),
        ("layer.flatten", {"data_format": "channels_first"}, [[2, 3, 4]]),
        ("layer.embedding", {"vocabulary_size": 10, "embedding_dim": 3}, [[5]]),
        ("layer.prelu", {}, [[3, 4]]),
        ("transformer.positional_encoding", {"mode": "sinusoidal"}, [[5, 7]]),
        ("transformer.positional_encoding", {"mode": "learned"}, [[5, 8]]),
        ("transformer.feed_forward", {}, [[5, 8]]),
        ("attention.multi_head", {"num_heads": 2, "key_dim": 3}, [[5, 8], [3, 8]]),
        ("attention.cross", {"num_heads": 2, "key_dim": 3}, [[5, 8], [3, 6]]),
        ("attention.self", {"num_heads": 2, "key_dim": 3, "value_dim": 5}, [[5, 8]]),
        ("attention.causal_self", {"num_heads": 2, "key_dim": 3}, [[5, 8]]),
        ("attention.causal_self", {"num_heads": 2, "key_dim": 3, "use_bias": False}, [[5, 8], [5]]),
    ]
)
for cell in ("simple_rnn", "gru", "lstm"):
    CASES.extend(
        [
            (f"recurrent.{cell}", {"units": 3, "return_sequences": True}, [[5, 4]]),
            ("recurrent.stack", {"cell": cell, "units": 3, "layers": 2}, [[5, 4]]),
            ("recurrent.bidirectional", {"cell": cell, "units": 3, "merge_mode": "sum"}, [[5, 4]]),
            (
                "recurrent.bidirectional",
                {"cell": cell, "units": 3, "merge_mode": "concat", "return_sequences": True},
                [[5, 4]],
            ),
        ]
    )
for pre_norm in (True, False):
    block = {"num_heads": 2, "key_dim": 3, "layers": 2, "pre_norm": pre_norm}
    CASES.extend(
        [
            ("transformer.encoder_block", block, [[5, 8]]),
            ("transformer.stack", block, [[5, 8]]),
            ("transformer.decoder_block", block, [[5, 8], [3, 6]]),
            ("transformer.decoder_block", {**block, "causal": True}, [[5, 8], [3, 6]]),
        ]
    )
CASES.extend(
    [
        ("layer.activation", {"activation": option}, [[3, 4]])
        for option in get_node_catalog().get("layer.activation", 1).parameters[0].options
    ]
)


###############################################################################
@pytest.mark.parametrize("backend", native_parity_backends())
@pytest.mark.parametrize(
    "case", CASES, ids=[f"{index}-{case[0]}" for index, case in enumerate(CASES)]
)
def test_native_node_matches_keras(backend: ExecutionBackend, case: Case) -> None:
    require_backend(backend)
    inputs = _inputs(case[0], case[2])
    expected, _ = _keras_output(case[0], case[1], inputs)
    _assert_native_matches(backend, case, expected, inputs)


def _softmax(value: np.ndarray, axis: int = -1) -> np.ndarray:
    exponential = np.exp(value)
    return exponential / exponential.sum(axis=axis, keepdims=True)


ONE, TWO, THREE = [[3, 4]], [[3, 4]] * 2, [[3, 4]] * 3
LAST = {"axis": -1}
# Every mathematical node against a NumPy definition, independent of any backend.
OPERATION_CASES: list[tuple[str, dict[str, Any], list[list[int]], Callable[..., Any]]] = [
    ("math.abs", {}, ONE, np.abs),
    ("math.ceil", {}, ONE, np.ceil),
    ("math.cos", {}, ONE, np.cos),
    ("math.cosh", {}, ONE, np.cosh),
    ("math.erf", {}, ONE, np.vectorize(erf)),
    ("math.exp", {}, ONE, np.exp),
    ("math.floor", {}, ONE, np.floor),
    ("math.log", {}, ONE, np.log),
    ("math.log1p", {}, ONE, np.log1p),
    ("math.negative", {}, ONE, np.negative),
    ("math.reciprocal", {}, ONE, lambda x: 1 / x),
    ("math.relu", {}, ONE, lambda x: np.maximum(x, 0)),
    ("math.round", {}, ONE, np.round),
    ("math.rsqrt", {}, ONE, lambda x: 1 / np.sqrt(x)),
    ("math.sigmoid", {}, ONE, lambda x: 1 / (1 + np.exp(-x))),
    ("math.sign", {}, ONE, np.sign),
    ("math.sin", {}, ONE, np.sin),
    ("math.sinh", {}, ONE, np.sinh),
    ("math.softplus", {}, ONE, lambda x: np.log1p(np.exp(x))),
    ("math.sqrt", {}, ONE, np.sqrt),
    ("math.square", {}, ONE, np.square),
    ("math.stop_gradient", {}, ONE, lambda x: x),
    ("math.tan", {}, ONE, np.tan),
    ("math.tanh", {}, ONE, np.tanh),
    ("math.cast", {"dtype": "int32"}, ONE, lambda x: x.astype("int32")),
    ("math.clip", {"min_value": -0.5, "max_value": 0.25}, ONE, lambda x: np.clip(x, -0.5, 0.25)),
    ("math.power", {"exponent": 3}, ONE, lambda x: x**3),
    ("math.softmax", {"axis": 1}, ONE, lambda x: _softmax(x, 1)),
    ("math.add", {}, THREE, lambda x, y, z: x + y + z),
    ("math.subtract", {}, TWO, np.subtract),
    ("math.multiply", {}, TWO, np.multiply),
    ("math.divide", {}, TWO, np.divide),
    ("math.maximum", {}, THREE, lambda x, y, z: np.maximum(np.maximum(x, y), z)),
    ("math.minimum", {}, THREE, lambda x, y, z: np.minimum(np.minimum(x, y), z)),
    ("math.equal", {}, TWO, np.equal),
    ("math.not_equal", {}, TWO, np.not_equal),
    ("math.greater", {}, TWO, np.greater),
    ("math.greater_equal", {}, TWO, np.greater_equal),
    ("math.less", {}, TWO, np.less),
    ("math.less_equal", {}, TWO, np.less_equal),
    ("math.logical_and", {}, TWO, np.logical_and),
    ("math.logical_or", {}, TWO, np.logical_or),
    ("math.logical_xor", {}, TWO, np.logical_xor),
    ("math.matmul", {}, [[3, 4], [4, 2]], np.matmul),
    ("math.concatenate", {"axis": 1}, [[3, 4], [2, 4]], lambda x, y: np.concatenate([x, y], 1)),
    ("math.stack", {"axis": 1}, TWO, lambda x, y: np.stack([x, y], 1)),
    ("math.all", LAST, ONE, lambda x: np.all(x, -1)),
    ("math.any", LAST, ONE, lambda x: np.any(x, -1)),
    ("math.argmax", LAST, ONE, lambda x: np.argmax(x, -1)),
    ("math.argmin", LAST, ONE, lambda x: np.argmin(x, -1)),
    ("math.logsumexp", LAST, ONE, lambda x: np.log(np.exp(x).sum(-1))),
    ("math.max", {"axis": 1, "keepdims": True}, ONE, lambda x: np.max(x, 1, keepdims=True)),
    ("math.mean", LAST, ONE, lambda x: np.mean(x, -1)),
    ("math.min", LAST, ONE, lambda x: np.min(x, -1)),
    ("math.prod", LAST, ONE, lambda x: np.prod(x, -1)),
    ("math.stddev", LAST, ONE, lambda x: np.std(x, -1)),
    ("math.sum", LAST, ONE, lambda x: np.sum(x, -1)),
    ("math.variance", LAST, ONE, lambda x: np.var(x, -1)),
    ("math.reduce", {"operation": "sum", "axis": 1}, ONE, lambda x: np.sum(x, 1)),
    ("math.expand_dims", {"axis": 1}, ONE, lambda x: x[:, None]),
    ("math.flatten", {}, ONE, lambda x: x.reshape(2, 12)),
    ("math.repeat", {"repeats": 2, "axis": 1}, ONE, lambda x: np.repeat(x, 2, 1)),
    ("math.reshape", {"target_shape": [-1, 2]}, ONE, lambda x: x.reshape(2, 6, 2)),
    ("math.squeeze", LAST, [[3, 1]], lambda x: x[..., 0]),
    ("math.take", {"index": -1, "axis": 1}, ONE, lambda x: x[:, -1]),
    ("math.where", {}, THREE, np.where),
    (
        "math.take_along_axis",
        {"axis": 1},
        [[3, 4], [2, 4]],
        lambda x, y: np.take_along_axis(x, y, 1),
    ),
    (
        "math.take_along_axis",
        {"axis": -1},
        [[3, 4], [3, 5]],
        lambda x, y: np.take_along_axis(x, y, -1),
    ),
    ("math.tile", {"multiples": [1, 2, 3]}, ONE, lambda x: np.tile(x, (1, 2, 3))),
    ("math.transpose", {"axes": [0, 2, 1]}, ONE, lambda x: x.transpose(0, 2, 1)),
    ("math.slice", {"expression": "x[:, 1:, ::2]"}, ONE, lambda x: x[:, 1:, ::2]),
    (
        "math.expression",
        {"expression": "maximum(x, 0.5) * x[:, 0:1] + 1"},
        ONE,
        lambda x: np.maximum(x, 0.5) * x[:, 0:1] + 1,
    ),
    ("merge.average", {}, THREE, lambda x, y, z: (x + y + z) / 3),
    ("merge.residual", {}, TWO, np.add),
    ("merge.split", {"sections": 2}, ONE, lambda x: x[..., :2]),
]


###############################################################################
def test_every_mathematical_node_has_a_numeric_reference() -> None:
    covered = {case[0] for case in OPERATION_CASES} | {"math.gelu"}
    nodes = {
        item.id for item in get_node_catalog().manifests if item.id.startswith(("math.", "merge."))
    }

    assert nodes == covered


###############################################################################
@pytest.mark.parametrize("backend", [None, *native_parity_backends()])
@pytest.mark.parametrize("case", OPERATION_CASES, ids=[case[0] for case in OPERATION_CASES])
def test_operation_matches_numpy(
    backend: ExecutionBackend | None,
    case: tuple[str, dict[str, Any], list[list[int]], Callable[..., Any]],
) -> None:
    definition_id, parameters, shapes, reference = case
    inputs = _inputs(definition_id, shapes)
    with np.errstate(invalid="ignore"):
        expected = np.asarray(reference(*inputs))
    if backend is None:
        output, _ = _keras_output(definition_id, parameters, inputs)
        np.testing.assert_allclose(output, expected, rtol=1e-3, atol=1e-4)
        return
    require_backend(backend)
    _assert_native_matches(backend, (definition_id, parameters, shapes), expected, inputs)


KERNEL_CASES: list[Case] = [
    ("layer.dense", {"units": 3, "activation": "tanh"}, [[4]]),
    ("conv.conv1d", {"filters": 4, "kernel_size": [3]}, _spatial(1)),
    ("conv.conv2d", {"filters": 4, "kernel_size": [3, 2]}, _spatial(2)),
    ("conv.conv3d", {"filters": 4, "kernel_size": [3, 2, 1]}, _spatial(3)),
    ("conv.depthwise", {"dimensions": 1, "kernel_size": [3], "depth_multiplier": 2}, _spatial(1)),
    ("conv.depthwise", {"kernel_size": [3, 2], "depth_multiplier": 2}, _spatial(2)),
    ("conv.transposed", {"filters": 3, "kernel_size": [3, 2], "strides": [2, 1]}, _spatial(2)),
    ("layer.embedding", {"vocabulary_size": 10, "embedding_dim": 3}, [[5]]),
    ("layer.layer_norm", {}, [[3, 4]]),
]


###############################################################################
def _native_kernel(backend: ExecutionBackend, definition_id: str, kernel: np.ndarray) -> np.ndarray:
    """Convert a Keras weight to the layout used by one native backend."""

    if definition_id == "conv.depthwise" and backend is not ExecutionBackend.TENSORFLOW:
        kernel = kernel.reshape(*kernel.shape[:-2], 1, prod(kernel.shape[-2:]))
    if backend is ExecutionBackend.PYTORCH and definition_id != "layer.embedding":
        return kernel.transpose(-1 % kernel.ndim, kernel.ndim - 2, *range(kernel.ndim - 2))
    return kernel


###############################################################################
@pytest.mark.parametrize("backend", native_parity_backends())
@pytest.mark.parametrize("case", KERNEL_CASES, ids=[case[0] for case in KERNEL_CASES])
def test_native_node_matches_keras_with_distinct_weights(
    backend: ExecutionBackend, case: Case
) -> None:
    require_backend(backend)
    inputs = _inputs(case[0], case[2])
    _, template = _keras_output(case[0], case[1], inputs)
    generator = np.random.default_rng(11)
    weights = [generator.normal(size=item.shape).astype("float32") for item in template]
    expected, _ = _keras_output(case[0], case[1], inputs, weights)

    def native_weights(handle: Any) -> dict[str, np.ndarray]:
        matrix = weights[0]
        vector = weights[-1]
        if matrix.ndim > 1:
            matrix = _native_kernel(backend, case[0], matrix)
        return {
            name: vector if any(key in name for key in ("bias", "beta")) else matrix
            for name in _native_variables(handle)
        }

    _assert_native_matches(backend, case, expected, inputs, native_weights)


CAUSAL = {"num_heads": 2, "key_dim": 3, "use_bias": False}


###############################################################################
def _causal_reference(query: np.ndarray, keep: np.ndarray, weights: list[np.ndarray]) -> np.ndarray:
    """Causal attention written out one position at a time."""

    query_kernel, key_kernel, value_kernel, output_kernel = weights
    queries = np.einsum("btc,chd->bthd", query, query_kernel)
    keys = np.einsum("btc,chd->bthd", query, key_kernel)
    values = np.einsum("btc,chd->bthd", query, value_kernel)
    output = np.zeros_like(query)
    for batch, position in np.ndindex(query.shape[:2]):
        seen = [item for item in range(position + 1) if keep[batch, item] or item == position]
        scores = np.einsum("hd,shd->hs", queries[batch, position], keys[batch, seen])
        shares = _softmax(scores / np.sqrt(queries.shape[-1]))
        attended = np.einsum("hs,shd->hd", shares, values[batch, seen])
        output[batch, position] = np.einsum("hd,hdc->c", attended, output_kernel)
    return output


###############################################################################
def _causal_weights() -> list[np.ndarray]:
    generator = np.random.default_rng(11)
    shapes = [(8, 2, 3)] * 3 + [(2, 3, 8)]
    return [generator.normal(size=shape).astype("float32") for shape in shapes]


###############################################################################
def test_keras_causal_attention_matches_reference() -> None:
    weights = _causal_weights()
    query, keep = _inputs("attention.causal_self", [[5, 8], [5]])

    actual, _ = _keras_output("attention.causal_self", CAUSAL, [query, keep], weights)
    unmasked, _ = _keras_output("attention.causal_self", CAUSAL, [query], weights)

    expected = _causal_reference(query, keep, weights)
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    expected = _causal_reference(query, np.ones_like(keep), weights)
    np.testing.assert_allclose(unmasked, expected, rtol=1e-3, atol=1e-4)


###############################################################################
@pytest.mark.parametrize("backend", native_parity_backends())
def test_native_causal_attention_matches_reference(backend: ExecutionBackend) -> None:
    require_backend(backend)
    shapes = [[5, 8], [5]]
    weights = _causal_weights()
    query, keep = _inputs("attention.causal_self", shapes)

    def native_weights(handle: Any) -> dict[str, np.ndarray]:
        matrices = {
            "query": weights[0].reshape(8, 6),
            "key": weights[1].reshape(8, 6),
            "value": weights[2].reshape(8, 6),
            "output": weights[3].reshape(6, 8),
        }
        values: dict[str, np.ndarray] = {}
        for name in _native_variables(handle):
            matrix = next(value for key, value in matrices.items() if f"_{key}" in name)
            values[name] = matrix.T if backend is ExecutionBackend.PYTORCH else matrix
        return values

    expected = _causal_reference(query, keep, weights)
    case = ("attention.causal_self", CAUSAL, shapes)
    _assert_native_matches(backend, case, expected, [query, keep], native_weights)


###############################################################################
def test_exported_keras_causal_attention_survives_save_and_reload(tmp_path: Path) -> None:
    keras: Any = pytest.importorskip("keras")
    model = _generated_keras_model(_graph("attention.causal_self", CAUSAL, [[5, 8], [5]]))
    weights = _causal_weights()
    model.set_weights(weights)
    model.save(tmp_path / "model.keras")
    restored: Any = keras.models.load_model(tmp_path / "model.keras")
    query, keep = _inputs("attention.causal_self", [[5, 8], [5]])

    tensors = [keras.ops.convert_to_tensor(value) for value in (query, keep)]
    result = restored(tensors, training=False)

    output = _to_numpy(result[0] if isinstance(result, (list, tuple)) else result)
    np.testing.assert_allclose(
        output, _causal_reference(query, keep, weights), rtol=1e-3, atol=1e-4
    )


###############################################################################
def _generated_keras_model(graph: ModelGraph) -> Any:
    catalog = get_node_catalog()
    summaries = ValidationService(catalog).validate(graph, ExecutionBackend.JAX, True)
    assert summaries.valid, summaries.diagnostics
    ir = compile_to_ir(
        graph,
        ExecutionBackend.JAX,
        True,
        catalog,
        shape_summaries=summaries.shape_summaries,
    )
    namespace: dict[str, Any] = {"__name__": "generated"}
    exec(KerasSourceExporter().generate(graph, ir, catalog), namespace)
    return namespace["build_model"]()


###############################################################################
def _random_weight(shape: Any, generator: np.random.Generator) -> np.ndarray:
    return generator.normal(size=tuple(int(item) for item in shape)).astype("float32")


###############################################################################
def _assert_decoder_visibility(run: Callable[[list[np.ndarray]], np.ndarray], causal: bool) -> None:
    query, context = _inputs("transformer.decoder_block", [[5, 8], [3, 6]])
    generator = np.random.default_rng(13)
    later_query, later_context = query.copy(), context.copy()
    later_query[:, -1] = generator.normal(size=query[:, -1].shape)
    later_context[:, -1] = generator.normal(size=context[:, -1].shape)

    expected = run([query, context])
    query_change = np.abs(run([later_query, context]) - expected).max(axis=(0, 2))
    context_change = np.abs(run([query, later_context]) - expected).max(axis=(0, 2))

    assert (query_change[:-1] < 1e-5).all() if causal else (query_change[:-1] > 1e-3).all()
    assert query_change[-1] > 1e-3
    assert (context_change > 1e-3).all()


DECODER = {"num_heads": 2, "key_dim": 3, "layers": 2, "ffn_multiplier": 2}


###############################################################################
@pytest.mark.parametrize("pre_norm", [True, False])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("source", ["runtime", "generated"])
def test_keras_decoder_block_hides_later_positions_only_when_causal(
    source: str, causal: bool, pre_norm: bool
) -> None:
    keras: Any = pytest.importorskip("keras")
    parameters = {**DECODER, "causal": causal, "pre_norm": pre_norm}
    graph = _graph("transformer.decoder_block", parameters, [[5, 8], [3, 6]])
    if source == "runtime":
        model = importlib.import_module("models.keras_worker").build_model(graph)
    else:
        model = _generated_keras_model(graph)
    generator = np.random.default_rng(11)
    for variable in model.weights:
        if "seed" not in variable.path:
            variable.assign(_random_weight(variable.shape, generator))

    def run(inputs: list[np.ndarray]) -> np.ndarray:
        result = model([keras.ops.convert_to_tensor(value) for value in inputs], training=False)
        return _to_numpy(result[0] if isinstance(result, (list, tuple)) else result)

    _assert_decoder_visibility(run, causal)


###############################################################################
@pytest.mark.parametrize("pre_norm", [True, False])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("backend", native_parity_backends())
def test_native_decoder_block_hides_later_positions_only_when_causal(
    backend: ExecutionBackend, causal: bool, pre_norm: bool
) -> None:
    require_backend(backend)
    parameters = {**DECODER, "causal": causal, "pre_norm": pre_norm}
    graph = _graph("transformer.decoder_block", parameters, [[5, 8], [3, 6]])

    def run(inputs: list[np.ndarray]) -> np.ndarray:
        handle = _native_handle(backend, graph, inputs)
        generator = np.random.default_rng(11)
        weights = {
            name: _random_weight(variable.shape, generator)
            for name, variable in _native_variables(handle).items()
        }
        _assign_native(handle, weights)
        return _to_numpy(forward_native(handle)[0])

    _assert_decoder_visibility(run, causal)


###############################################################################
@pytest.mark.parametrize("backend", native_parity_backends())
def test_native_batch_norm_uses_moving_statistics(backend: ExecutionBackend) -> None:
    require_backend(backend)
    inputs = _inputs("layer.batch_norm", [[4]])
    mean = np.array([0.5, -1.0, 2.0, 0.0], dtype="float32")
    variance = np.array([4.0, 1.0, 0.25, 9.0], dtype="float32")
    handle = _native_handle(backend, _graph("layer.batch_norm", {"epsilon": 0.0}, [[4]]), inputs)
    if backend is ExecutionBackend.PYTORCH:
        torch = importlib.import_module("torch")
        for name, buffer in handle.model.named_buffers():
            if name.endswith("running_mean"):
                buffer.copy_(torch.as_tensor(mean))
            elif name.endswith("running_var"):
                buffer.copy_(torch.as_tensor(variance))
    elif backend is ExecutionBackend.TENSORFLOW:
        for variable in handle.model.variables:
            if "moving_mean" in variable.name:
                variable.assign(mean)
            elif "moving_variance" in variable.name:
                variable.assign(variance)
    else:
        _assign_native(
            handle,
            {
                name: mean
                if name.endswith("/mean")
                else variance
                if name.endswith("/var")
                else np.asarray(value)
                for name, value in _native_variables(handle).items()
            },
        )
    expected = (inputs[0] - mean) / np.sqrt(variance)

    np.testing.assert_allclose(_to_numpy(forward_native(handle)[0]), expected, rtol=1e-4)


###############################################################################
@pytest.mark.parametrize(
    ("definition_id", "parameters", "shape", "backend", "keras_enabled"),
    [
        ("layer.layer_norm", {"axis": 1}, [3, 4], ExecutionBackend.PYTORCH, True),
        ("layer.layer_norm", {"axis": [0]}, [3, 4], ExecutionBackend.JAX, True),
        ("layer.rms_norm", {"axis": 1}, [3, 4], ExecutionBackend.JAX, True),
        (
            "attention.self",
            {"num_heads": 2, "key_dim": 3, "value_dim": 5},
            [5, 8],
            ExecutionBackend.JAX,
            True,
        ),
        (
            "conv.transposed",
            {
                "dimensions": 1,
                "filters": 3,
                "kernel_size": [4],
                "strides": [2],
                "padding": "same",
                "output_padding": [0],
            },
            [5, 2],
            ExecutionBackend.TENSORFLOW,
            True,
        ),
        ("layer.batch_norm", {"axis": [1]}, [3, 4], ExecutionBackend.JAX, False),
        ("recurrent.gru", {"use_bias": False}, [5, 4], ExecutionBackend.JAX, False),
        ("recurrent.stack", {"return_state": True}, [5, 4], ExecutionBackend.JAX, True),
        ("recurrent.bidirectional", {"go_backwards": True}, [5, 4], ExecutionBackend.JAX, True),
        ("math.reshape", {"target_shape": [5, 5]}, [3, 4], ExecutionBackend.JAX, True),
        ("math.take", {"index": 4}, [3, 4], ExecutionBackend.JAX, True),
        ("math.clip", {"min_value": 2, "max_value": 1}, [4], ExecutionBackend.JAX, True),
        ("math.slice", {"expression": "x[:, ::-1]"}, [3, 4], ExecutionBackend.JAX, True),
        ("math.slice", {"expression": "x[:, 5:9]"}, [3, 4], ExecutionBackend.JAX, True),
        ("math.expression", {"expression": "pow(x)"}, [3, 4], ExecutionBackend.JAX, True),
        ("merge.split", {"sections": 0}, [3, 4], ExecutionBackend.JAX, True),
        ("merge.split", {"sections": "two"}, [3, 4], ExecutionBackend.JAX, True),
        ("merge.split", {"sections": 3}, [3, 4], ExecutionBackend.JAX, True),
    ],
)
def test_configuration_without_backend_support_is_rejected(
    definition_id: str,
    parameters: dict[str, Any],
    shape: list[int],
    backend: ExecutionBackend,
    keras_enabled: bool,
) -> None:
    graph = _graph(definition_id, parameters, [shape])

    result = ValidationService(get_node_catalog()).validate(graph, backend, keras_enabled)

    assert not result.valid
    assert any(item.node_id == "operation" for item in result.diagnostics)


###############################################################################
def test_float_only_operation_rejects_integer_input() -> None:
    graph = _graph("math.sqrt", {}, [[4]])
    graph.nodes[0].parameters["dtype"] = "int32"

    result = ValidationService(get_node_catalog()).validate(graph, ExecutionBackend.JAX, True)

    assert not result.valid
    assert any("Cast node" in item.message for item in result.diagnostics)


###############################################################################
@pytest.mark.parametrize(
    ("dtypes", "shapes", "message"),
    [
        (["float32", "float32", "float32"], THREE, "must be boolean"),
        (["bool", "float32", "int32"], THREE, "same dtype"),
        (["bool", "float32", "float32"], [[3, 4], [3, 4], [3, 5]], "same shape"),
        (["bool", "float32", "float32"], [[4], [3, 4], [3, 4]], "same rank"),
    ],
)
def test_select_rejects_mismatched_inputs(
    dtypes: list[str], shapes: list[list[int]], message: str
) -> None:
    graph = _graph("math.where", {}, shapes)
    for item, dtype in zip(graph.nodes, dtypes, strict=False):
        item.parameters["dtype"] = dtype

    result = ValidationService(get_node_catalog()).validate(graph, ExecutionBackend.JAX, True)

    assert not result.valid
    assert any(message in item.message for item in result.diagnostics)


###############################################################################
@pytest.mark.parametrize(
    ("dtypes", "mask_shape", "message"),
    [
        (["int32", "bool"], [5], "floating-point query"),
        (["float32", "float32"], [5], "must be boolean"),
        (["float32", "bool"], [5, 5], "rank 2"),
        (["float32", "bool"], [4], "must match the query"),
    ],
)
def test_causal_attention_rejects_mismatched_inputs(
    dtypes: list[str], mask_shape: list[int], message: str
) -> None:
    graph = _graph("attention.causal_self", {}, [[5, 8], mask_shape])
    for item, dtype in zip(graph.nodes, dtypes, strict=False):
        item.parameters["dtype"] = dtype

    result = ValidationService(get_node_catalog()).validate(graph, ExecutionBackend.JAX, True)

    assert not result.valid
    assert any(message in item.message for item in result.diagnostics)


###############################################################################
@pytest.mark.parametrize(
    ("axis", "index_dtype", "shapes", "message"),
    [
        (-1, "float32", [[3, 4], [3, 1]], "int32 or int64"),
        (-1, "int32", [[3, 4], [1]], "same rank"),
        (-1, "int32", [[3, 4], [2, 1]], "only on the axis"),
        (0, "int32", [[3, 4], [3, 4]], "batch axis"),
        (3, "int32", [[3, 4], [3, 4]], "axis"),
    ],
)
def test_gather_rejects_mismatched_inputs(
    axis: int, index_dtype: str, shapes: list[list[int]], message: str
) -> None:
    graph = _graph("math.take_along_axis", {"axis": axis}, shapes)
    graph.nodes[1].parameters["dtype"] = index_dtype

    result = ValidationService(get_node_catalog()).validate(graph, ExecutionBackend.JAX, True)

    assert not result.valid
    assert any(message in item.message.lower() for item in result.diagnostics)


###############################################################################
def test_select_uses_port_names_rather_than_connection_order() -> None:
    graph = _graph("math.where", {}, THREE)
    catalog = get_node_catalog()

    reversed_graph = graph.model_copy(update={"edges": graph.edges[::-1]})

    assert [
        item.target_port_id
        for item in ordered_incoming_edges(reversed_graph, "operation", catalog.get("math.where"))
    ] == ["condition", "when_true", "when_false"]


###############################################################################
@pytest.mark.parametrize(("keras_enabled", "expected"), [(True, ["data_format"]), (False, [])])
def test_gpu_only_tensorflow_options_are_reported(keras_enabled: bool, expected: list[str]) -> None:
    parameters = {"filters": 3, "kernel_size": [3, 3], "data_format": "channels_first"}
    graph = _graph("conv.conv2d", parameters, [[2, 6, 6]])

    result = ValidationService(get_node_catalog()).validate(
        graph, ExecutionBackend.TENSORFLOW, keras_enabled
    )

    assert result.valid
    assert [
        item.parameter_id for item in result.diagnostics if item.code == "tensorflow_requires_gpu"
    ] == expected
