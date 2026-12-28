# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

# pyright: reportUnknownLambdaType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

"""Compare every native loss and metric with its Keras counterpart."""

from __future__ import annotations

import importlib
from functools import partial
from typing import Any, cast

import numpy as np
import pytest
from test_native_backend_parity import edge, native_parity_backends, node, require_backend

from domain.compilation_catalog import CompilationOption, get_compilation_catalog
from domain.compilation_plan import CompilationObject, CompilationPlan
from domain.enums import ExecutionBackend
from domain.graph import ModelGraph
from exporters.keras_exporter import KerasSourceExporter
from models.native_runtime import build_native_model
from validation.compile_configuration import validate_model_configuration

CATALOG = get_compilation_catalog()
OPTIONS: dict[tuple[str, str], CompilationOption] = {
    (category, option.id): option
    for category, options in (("losses", CATALOG.losses), ("metrics", CATALOG.metrics))
    for option in options
}
GENERATOR = np.random.default_rng(3)


###############################################################################
def _uniform(*shape: int) -> np.ndarray:
    return GENERATOR.uniform(0.01, 0.99, shape).astype("float32")


###############################################################################
def _distribution(*shape: int) -> np.ndarray:
    values = _uniform(*shape) ** 3
    return values / values.sum(axis=-1, keepdims=True)


CLASSES = GENERATOR.integers(0, 4, 12)
SEQUENCE_CLASSES = GENERATOR.integers(0, 4, (3, 5))
ONE_HOT = np.eye(4, dtype="float32")
SINGLE, MULTIPLE = _uniform(12, 1), _uniform(12, 3)
SCORES, SEQUENCE_SCORES = _distribution(12, 4), _distribution(3, 5, 4)
# The second regression pair has errors large enough to overflow cosh.
SAMPLES: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
    "continuous_same_shape": [
        (_uniform(6, 3), _uniform(6, 3)),
        (_uniform(6, 3) * 300, MULTIPLE[:6]),
    ],
    "binary_same_shape": [
        (SINGLE, (_uniform(12, 1) < SINGLE).astype("float32")),
        (MULTIPLE, (_uniform(12, 3) < MULTIPLE).astype("float32")),
        (SCORES, ONE_HOT[CLASSES]),
    ],
    "one_hot_same_shape": [
        (SCORES, ONE_HOT[CLASSES]),
        (SEQUENCE_SCORES, ONE_HOT[SEQUENCE_CLASSES]),
    ],
    "probability_distribution_same_shape": [
        (SCORES, _distribution(12, 4)),
        (SEQUENCE_SCORES, _distribution(3, 5, 4)),
    ],
    "class_index": [
        (SCORES, CLASSES),
        (SCORES, CLASSES[:, None]),
        (SEQUENCE_SCORES, SEQUENCE_CLASSES),
    ],
}
# Settings compared in addition to the catalog defaults.
VARIANTS: dict[str, list[dict[str, Any]]] = {
    "binary_crossentropy": [{"from_logits": True, "label_smoothing": 0.1}],
    "categorical_crossentropy": [{"from_logits": True, "label_smoothing": 0.1}],
    "sparse_categorical_crossentropy": [{"from_logits": True}, {"ignore_class": 1}],
    "huber": [{"delta": 0.5}],
    "dice": [{"axis": -1}],
    "tversky": [{"alpha": 0.3, "beta": 0.7, "axis": -1}],
    "cosine_similarity": [{"axis": 0}],
    "top_k_categorical_accuracy": [{"k": 2}],
    "sparse_top_k_categorical_accuracy": [{"k": 2}],
    "precision": [{"threshold": 0.3}, {"top_k": 1}, {"class_id": 0}],
    "recall": [{"threshold": 0.3}, {"top_k": 1}, {"class_id": 0}],
    "auc": [
        {"curve": "PR"},
        {"curve": "PR", "num_thresholds": 20, "summation_method": "minoring"},
        {"num_thresholds": 20, "summation_method": "majoring"},
        {"thresholds": [0.8, 0.2, 0.5]},
        {"multi_label": True, "curve": "PR"},
        {"from_logits": True},
    ],
    **{
        f"{outcome}_{label}": [{"threshold": 0.3}]
        for outcome in ("true", "false")
        for label in ("positives", "negatives")
    },
}
# With default k the top-k metrics accept every class, which Keras rejects.
WITHOUT_DEFAULTS = {"top_k_categorical_accuracy", "sparse_top_k_categorical_accuracy"}


###############################################################################
def _graph() -> ModelGraph:
    return ModelGraph(
        nodes=[
            node("input", "input.tensor", {"shape": [4], "dtype": "float32"}),
            node("dense", "layer.dense", {"units": 3}),
            node("output", "output.regression", {}),
        ],
        edges=[
            edge("edge_1", "input", "dense", "input"),
            edge("edge_2", "dense", "output", "input"),
        ],
    )


###############################################################################
@pytest.fixture(scope="module", params=native_parity_backends(), ids=lambda item: item.value)
def native_functions(request: pytest.FixtureRequest) -> tuple[dict[str, Any], Any, Any]:
    """Return the generated module, its tensor constructor, and its tracer."""

    backend = cast(ExecutionBackend, request.param)
    require_backend(backend)
    namespace: dict[str, Any] = {"__name__": "generated"}
    exec(build_native_model(_graph(), backend).source, namespace)
    if backend is ExecutionBackend.PYTORCH:
        return namespace, importlib.import_module("torch").as_tensor, lambda function: function
    if backend is ExecutionBackend.JAX:
        jax = importlib.import_module("jax")
        return namespace, jax.numpy.asarray, jax.jit
    tensorflow = importlib.import_module("tensorflow")
    return namespace, tensorflow.constant, tensorflow.function


###############################################################################
def _reference(
    category: str, option: CompilationOption, parameters: dict[str, Any], sample: Any
) -> float:
    keras = pytest.importorskip("keras")
    runtime = importlib.import_module("models.keras_runtime")
    prediction, target = sample
    function = runtime._compile_option(
        category, CompilationObject(id=option.id, parameters=parameters), CATALOG
    )
    if category == "losses":
        return float(function(target, prediction))
    if function == "accuracy":
        function = (
            keras.metrics.BinaryAccuracy()
            if prediction.shape[-1] == 1
            else keras.metrics.CategoricalAccuracy()
        )
    function.update_state(target, prediction)
    return float(function.result())


###############################################################################
@pytest.mark.parametrize(("category", "identifier"), list(OPTIONS), ids=lambda item: item)
def test_native_losses_and_metrics_match_keras(
    native_functions: tuple[dict[str, Any], Any, Any], category: str, identifier: str
) -> None:
    namespace, tensor, trace = native_functions
    option = OPTIONS[category, identifier]
    adapters = namespace["_LOSS_ADAPTERS" if category == "losses" else "_METRIC_ADAPTERS"]
    defaults = {parameter.id: parameter.default for parameter in option.parameters}
    variants = VARIANTS.get(identifier, [])
    if identifier not in WITHOUT_DEFAULTS:
        variants = [{}, *variants]
    for sample in SAMPLES[str(option.target_contract)]:
        for variant in variants:
            if variant.get("top_k") and sample[0].shape[-1] == 1:
                continue
            parameters = {**defaults, **variant}
            function = trace(partial(adapters[identifier], **parameters))
            actual = float(function(tensor(sample[0]), tensor(sample[1])))
            expected = _reference(category, option, parameters, sample)
            assert actual == pytest.approx(expected, rel=2e-3, abs=1e-4), (
                variant,
                sample[0].shape,
                sample[1].shape,
            )


###############################################################################
def test_native_metrics_accept_class_index_targets(
    native_functions: tuple[dict[str, Any], Any, Any],
) -> None:
    namespace, tensor, _ = native_functions
    for identifier in ("accuracy", "precision", "recall", "auc", "true_positives"):
        metric = namespace["_METRIC_ADAPTERS"][identifier]
        from_index = float(metric(tensor(SCORES), tensor(CLASSES)))
        from_one_hot = float(metric(tensor(SCORES), tensor(ONE_HOT[CLASSES])))
        assert from_index == pytest.approx(from_one_hot), identifier


###############################################################################
def test_native_sparse_crossentropy_handles_a_fully_ignored_batch(
    native_functions: tuple[dict[str, Any], Any, Any],
) -> None:
    namespace, tensor, _ = native_functions
    loss = namespace["_LOSS_ADAPTERS"]["sparse_categorical_crossentropy"]
    assert float(loss(tensor(SCORES), tensor(np.full(12, -1)), ignore_class=-1)) == 0.0


###############################################################################
def test_keras_sparse_crossentropy_omits_label_smoothing() -> None:
    option = OPTIONS["losses", "sparse_categorical_crossentropy"]
    value = CompilationObject(id=option.id, parameters={"label_smoothing": 0.0, "axis": -1})
    source = KerasSourceExporter._keras_value_source(option, value=value)  # pyright: ignore[reportPrivateUsage]
    assert source == "keras.losses.SparseCategoricalCrossentropy(axis=-1)"


###############################################################################
@pytest.mark.parametrize(("smoothing", "rejected"), [(0.0, False), (0.1, True)])
def test_keras_rejects_sparse_label_smoothing(smoothing: float, rejected: bool) -> None:
    graph = _graph()
    graph.model_configuration.keras.compilation = CompilationPlan(
        losses={
            "__default__": CompilationObject(
                id="sparse_categorical_crossentropy", parameters={"label_smoothing": smoothing}
            )
        }
    )
    diagnostics = validate_model_configuration(graph, ExecutionBackend.PYTORCH, True)
    codes = {item.code for item in diagnostics}
    assert ("unsupported_compile_parameter" in codes) is rejected
