# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Any, cast

from common.catalogs.defaults import graph_with_default_parameters
from common.catalogs.loader import NodeCatalog, get_node_catalog
from common.catalogs.operation_emitter import emit_operation_source
from domain.compilation import CanonicalModelIR
from domain.compilation_catalog import (
    CompilationCatalog,
    CompilationOption,
    get_compilation_catalog,
)
from domain.compilation_plan import CompilationObject
from domain.convolution import transposed_crop
from domain.graph import ModelGraph
from domain.ports import materialized_outputs
from domain.tensor import TensorSpec
from exporters.base import SourceExporter
from exporters.node_emitters import NodeEmitterContext, registry_for_backend
from validation.output_resolution import resolved_outputs, selected_output_value
from validation.safe_expression import normalize_index_expression, validate_safe_expression


###############################################################################
class NativeTensorFlowSourceExporter(SourceExporter):
    """Generate a native TensorFlow ``tf.Module`` for the verified subset."""

    # -------------------------------------------------------------------------
    @staticmethod
    def _summary_map(ir: CanonicalModelIR) -> dict[str, TensorSpec]:
        return {
            summary.node_id: next(iter(summary.outputs.values()))
            for summary in ir.shape_summaries
            if summary.outputs
        }

    # -------------------------------------------------------------------------
    @staticmethod
    def _static_dimension(spec: TensorSpec | None, index: int) -> int | None:
        if spec is None:
            return None
        shape = cast(list[Any], spec.shape)
        if not -len(shape) <= index < len(shape):
            return None
        value = shape[index]
        return value if isinstance(value, int) else None

    # -------------------------------------------------------------------------
    @staticmethod
    def _spatial_tuple(parameters: dict[str, Any], key: str, default: list[int]) -> tuple[int, int]:
        value = parameters.get(key, default)
        if not isinstance(value, list) or len(cast(list[Any], value)) != 2:
            raise ValueError(f"TensorFlow {key} expects two values")
        values = cast(list[Any], value)
        if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in values):
            raise ValueError(f"TensorFlow {key} expects positive integer values")
        return int(values[0]), int(values[1])

    # -------------------------------------------------------------------------
    @staticmethod
    def _spatial_values(
        parameters: dict[str, Any],
        key: str,
        dimensions: int,
        default: list[int],
    ) -> tuple[int, ...]:
        value = parameters.get(key, default)
        if value is None:
            value = default
        if not isinstance(value, list) or len(cast(list[Any], value)) != dimensions:
            raise ValueError(f"TensorFlow {key} expects {dimensions} values")
        values = cast(list[Any], value)
        if any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in values):
            raise ValueError(f"TensorFlow {key} expects positive integer values")
        return tuple(int(item) for item in values)

    # -------------------------------------------------------------------------
    @staticmethod
    def _spatial_nonnegative(
        parameters: dict[str, Any],
        key: str,
        dimensions: int,
        default: list[int],
    ) -> tuple[int, ...]:
        value = parameters.get(key, default)
        if value is None:
            value = default
        if not isinstance(value, list) or len(cast(list[Any], value)) != dimensions:
            raise ValueError(f"TensorFlow {key} expects {dimensions} values")
        values = cast(list[Any], value)
        if any(not isinstance(item, int) or isinstance(item, bool) or item < 0 for item in values):
            raise ValueError(f"TensorFlow {key} expects non-negative integer values")
        return tuple(int(item) for item in values)

    # -------------------------------------------------------------------------
    @staticmethod
    def _spatial_pairs(
        parameters: dict[str, Any], key: str, dimensions: int
    ) -> tuple[tuple[int, int], ...]:
        value = parameters.get(key)
        if not isinstance(value, list) or len(cast(list[Any], value)) != dimensions:
            raise ValueError(f"TensorFlow {key} expects {dimensions} pairs")
        pairs: list[tuple[int, int]] = []
        for item in cast(list[Any], value):
            if (
                not isinstance(item, list)
                or len(cast(list[Any], item)) != 2
                or any(
                    not isinstance(entry, int) or isinstance(entry, bool) or entry < 0
                    for entry in cast(list[Any], item)
                )
            ):
                raise ValueError(f"TensorFlow {key} expects non-negative pairs")
            pair = cast(list[Any], item)
            pairs.append((int(pair[0]), int(pair[1])))
        return tuple(pairs)

    # -------------------------------------------------------------------------
    @staticmethod
    def _axis(value: object, rank: int) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("TensorFlow normalization expects an integer axis")
        axis = value if value >= 0 else rank + value
        if axis < 0 or axis >= rank:
            raise ValueError(f"Normalization axis {value} is outside rank {rank}")
        return axis

    # -------------------------------------------------------------------------
    @staticmethod
    def _index_expression(value: object) -> str:
        expression = normalize_index_expression(value if isinstance(value, str) else ":")
        validate_safe_expression(expression)
        return expression

    # -------------------------------------------------------------------------
    @staticmethod
    def _catalog_option(
        compilation_catalog: CompilationCatalog,
        category: str,
        identifier: str,
    ) -> CompilationOption:
        option = next(
            (item for item in getattr(compilation_catalog, category) if item.id == identifier),
            None,
        )
        if option is None:
            raise ValueError(f"No TensorFlow catalog option registered for {category}.{identifier}")
        implementation = option.implementations.get("tensorflow")
        if implementation is None or not implementation.supported or not implementation.adapter:
            raise ValueError(f"No TensorFlow adapter registered for {category}.{identifier}")
        return option

    # -------------------------------------------------------------------------
    @classmethod
    def _compilation_payload(
        cls,
        graph: ModelGraph,
        catalog: NodeCatalog,
        compilation_catalog: CompilationCatalog,
    ) -> dict[str, Any]:
        configuration = graph.model_configuration.native.tensorflow.compilation
        outputs = [output for output in resolved_outputs(graph, catalog) if output.node is not None]

        loss_ids: dict[str, str] = {}
        loss_parameters: dict[str, dict[str, Any]] = {}
        metric_ids: dict[str, list[str]] = {}
        metric_parameters: dict[str, list[dict[str, Any]]] = {}
        target_contracts: dict[str, str] = {}
        metric_target_contracts: dict[str, dict[str, str]] = {}
        losses: dict[str, dict[str, Any]] = {}
        metrics: dict[str, list[dict[str, Any]]] = {}
        for output in outputs:
            loss_value = selected_output_value(configuration.losses, output, None)
            if isinstance(loss_value, CompilationObject):
                option = cls._catalog_option(compilation_catalog, "losses", loss_value.id)
                loss_ids[output.name] = loss_value.id
                loss_parameters[output.name] = dict(loss_value.parameters)
                losses[output.name] = {
                    "id": loss_value.id,
                    "parameters": dict(loss_value.parameters),
                }
                if option.target_contract is not None:
                    target_contracts[output.name] = option.target_contract
            metric_values = selected_output_value(configuration.metrics, output, [])
            if not isinstance(metric_values, list):
                continue
            metric_values = cast(list[Any], metric_values)
            metric_ids[output.name] = []
            metric_parameters[output.name] = []
            metrics[output.name] = []
            metric_target_contracts[output.name] = {}
            for metric_value in metric_values:
                if not isinstance(metric_value, CompilationObject):
                    continue
                option = cls._catalog_option(compilation_catalog, "metrics", metric_value.id)
                metric_ids[output.name].append(metric_value.id)
                metric_parameters[output.name].append(dict(metric_value.parameters))
                metrics[output.name].append(
                    {"id": metric_value.id, "parameters": dict(metric_value.parameters)}
                )
                metric_target_contracts[output.name][metric_value.id] = (
                    option.target_contract or "continuous_same_shape"
                )
                target_contracts.setdefault(
                    output.name,
                    option.target_contract or "continuous_same_shape",
                )
        return {
            "loss_ids": loss_ids,
            "loss_parameters": loss_parameters,
            "metric_ids": metric_ids,
            "metric_parameters": metric_parameters,
            "target_contracts": target_contracts,
            "metric_target_contracts": metric_target_contracts,
            "losses": losses,
            "metrics": metrics,
        }

    # -------------------------------------------------------------------------
    @staticmethod
    def _compilation_formula_lines() -> list[str]:
        return [
            "",
            "",
            "def _loss_formula(prediction, target, kind, **parameters):",
            "    expected = tf.cast(target, prediction.dtype)",
            "    if kind == 'mean_squared_error': return tf.reduce_mean(tf.square(prediction - expected))",
            "    if kind == 'mean_absolute_error': return tf.reduce_mean(tf.abs(prediction - expected))",
            "    if kind == 'binary_crossentropy':",
            "        expected = expected * (1.0 - parameters.get('label_smoothing', 0.0)) + 0.5 * parameters.get('label_smoothing', 0.0)",
            "        values = tf.nn.sigmoid_cross_entropy_with_logits(labels=expected, logits=prediction) if parameters.get('from_logits', False) else -expected * tf.math.log(tf.clip_by_value(prediction, tf.cast(1e-7, prediction.dtype), tf.cast(1.0 - 1e-7, prediction.dtype))) - (1.0 - expected) * tf.math.log(tf.clip_by_value(1.0 - prediction, tf.cast(1e-7, prediction.dtype), tf.cast(1.0, prediction.dtype)))",
            "        axis = parameters.get('axis', -1)",
            "        return tf.reduce_mean(tf.reduce_mean(values, axis=axis)) if values.shape.rank and values.shape.rank > 1 else tf.reduce_mean(values)",
            "    if kind == 'categorical_crossentropy':",
            "        axis = parameters.get('axis', -1)",
            "        expected = expected * (1.0 - parameters.get('label_smoothing', 0.0)) + parameters.get('label_smoothing', 0.0) / tf.cast(tf.shape(prediction)[axis], prediction.dtype)",
            "        log_values = tf.nn.log_softmax(prediction, axis=axis) if parameters.get('from_logits', False) else tf.math.log(tf.clip_by_value(prediction, tf.cast(1e-7, prediction.dtype), tf.cast(1.0, prediction.dtype)))",
            "        return -tf.reduce_mean(tf.reduce_sum(expected * log_values, axis=axis))",
            "    if kind == 'sparse_categorical_crossentropy':",
            "        axis = parameters.get('axis', -1)",
            "        labels = tf.cast(target, tf.int32)",
            "        log_values = tf.nn.log_softmax(prediction, axis=axis) if parameters.get('from_logits', False) else tf.math.log(tf.clip_by_value(prediction, tf.cast(1e-7, prediction.dtype), tf.cast(1.0, prediction.dtype)))",
            "        if parameters.get('label_smoothing', 0.0) != 0.0:",
            "            expected = tf.one_hot(labels, tf.shape(prediction)[axis], dtype=prediction.dtype)",
            "            expected = expected * (1.0 - parameters.get('label_smoothing', 0.0)) + parameters.get('label_smoothing', 0.0) / tf.cast(tf.shape(prediction)[axis], prediction.dtype)",
            "            values = -tf.reduce_sum(expected * log_values, axis=axis)",
            "        else:",
            "            expected = tf.one_hot(labels, tf.shape(prediction)[axis], dtype=prediction.dtype)",
            "            values = -tf.reduce_sum(expected * log_values, axis=axis)",
            "        if parameters.get('ignore_class') is not None:",
            "            values = tf.boolean_mask(values, tf.not_equal(labels, parameters['ignore_class']))",
            "        return tf.reduce_mean(values)",
            "    if kind == 'huber':",
            "        delta = tf.cast(parameters.get('delta', 1.0), prediction.dtype)",
            "        difference = tf.abs(prediction - expected)",
            "        quadratic = tf.minimum(difference, delta)",
            "        linear = difference - quadratic",
            "        return tf.reduce_mean(0.5 * tf.square(quadratic) + delta * linear)",
            "    if kind == 'kullback_leibler_divergence':",
            "        actual = tf.clip_by_value(expected, tf.cast(1e-7, prediction.dtype), tf.cast(1.0, prediction.dtype))",
            "        predicted = tf.clip_by_value(prediction, tf.cast(1e-7, prediction.dtype), tf.cast(1.0, prediction.dtype))",
            "        return tf.reduce_mean(tf.reduce_sum(actual * tf.math.log(actual / predicted), axis=-1))",
            "    if kind == 'log_cosh': return tf.reduce_mean(tf.math.log(tf.cosh(prediction - expected)))",
            "    if kind == 'mean_absolute_percentage_error': return tf.reduce_mean(tf.abs(prediction - expected) / tf.maximum(tf.abs(expected), tf.cast(1e-7, prediction.dtype))) * 100.0",
            "    if kind == 'mean_squared_logarithmic_error': return tf.reduce_mean(tf.square(tf.math.log1p(tf.maximum(prediction, 0.0)) - tf.math.log1p(tf.maximum(expected, 0.0))))",
            "    if kind == 'hinge': return tf.reduce_mean(tf.maximum(0.0, 1.0 - expected * prediction))",
            "    if kind == 'squared_hinge': return tf.reduce_mean(tf.square(tf.maximum(0.0, 1.0 - expected * prediction)))",
            "    if kind == 'categorical_hinge':",
            "        positive = tf.reduce_sum(prediction * expected, axis=-1)",
            "        negative = tf.reduce_max((1.0 - expected) * prediction, axis=-1)",
            "        return tf.reduce_mean(tf.maximum(0.0, negative - positive + 1.0))",
            "    if kind == 'poisson':",
            "        rate = tf.maximum(prediction, tf.cast(1e-7, prediction.dtype))",
            "        return tf.reduce_mean(rate - expected * tf.math.log(rate))",
            "    if kind == 'dice':",
            "        axis = parameters.get('axis')",
            "        intersection = tf.reduce_sum(prediction * expected, axis=axis)",
            "        denominator = tf.reduce_sum(prediction, axis=axis) + tf.reduce_sum(expected, axis=axis)",
            "        return tf.reduce_mean(1.0 - 2.0 * intersection / tf.maximum(denominator, tf.cast(1e-7, prediction.dtype)))",
            "    if kind == 'tversky':",
            "        axis = parameters.get('axis')",
            "        true_positive = tf.reduce_sum(prediction * expected, axis=axis)",
            "        false_positive = tf.reduce_sum(prediction * (1.0 - expected), axis=axis)",
            "        false_negative = tf.reduce_sum((1.0 - prediction) * expected, axis=axis)",
            "        denominator = true_positive + parameters.get('alpha', 0.5) * false_positive + parameters.get('beta', 0.5) * false_negative",
            "        return tf.reduce_mean(1.0 - true_positive / tf.maximum(denominator, tf.cast(1e-7, prediction.dtype)))",
            "    raise ValueError(f'Unsupported TensorFlow loss adapter: {kind}')",
            "",
            "",
            "def _classification_labels(prediction, target):",
            "    if prediction.shape[-1] == 1:",
            "        return tf.cast(tf.reshape(prediction >= 0.5, [-1]), tf.int32), tf.cast(tf.reshape(target >= 0.5, [-1]), tf.int32)",
            "    predicted = tf.reshape(tf.argmax(prediction, axis=-1), [-1])",
            "    expected = tf.reshape(tf.argmax(target, axis=-1) if target.shape == prediction.shape else tf.cast(target, tf.int32), [-1])",
            "    return predicted, expected",
            "",
            "",
            "def _binary_vectors(prediction, target, threshold=0.5, top_k=None, class_id=None):",
            "    if class_id is not None and prediction.shape[-1] > 1:",
            "        scores = prediction[..., class_id]",
            "        expected = target[..., class_id] if target.shape == prediction.shape else tf.cast(tf.equal(tf.cast(target, tf.int32), class_id), prediction.dtype)",
            "        return tf.cast(tf.reshape(scores >= threshold, [-1]), tf.int32), tf.cast(tf.reshape(expected >= 0.5, [-1]), tf.int32)",
            "    if top_k is not None and prediction.shape[-1] > 1:",
            "        _, candidates = tf.math.top_k(prediction, k=tf.minimum(tf.cast(top_k, tf.int32), tf.shape(prediction)[-1]))",
            "        predicted = tf.reduce_any(tf.one_hot(candidates, tf.shape(prediction)[-1], dtype=tf.bool), axis=-2)",
            "        expected = target >= 0.5 if target.shape == prediction.shape else tf.one_hot(tf.cast(target, tf.int32), tf.shape(prediction)[-1], dtype=tf.bool)",
            "        return tf.cast(tf.reshape(predicted, [-1]), tf.int32), tf.cast(tf.reshape(expected, [-1]), tf.int32)",
            "    if prediction.shape[-1] == 1:",
            "        expected = target[..., 0] if target.shape == prediction.shape else target",
            "        return tf.cast(tf.reshape(prediction[..., 0] >= threshold, [-1]), tf.int32), tf.cast(tf.reshape(expected >= 0.5, [-1]), tf.int32)",
            "    return _classification_labels(prediction, target)",
            "",
            "",
            "def _auc_binary(scores, labels, parameters):",
            "    expected = labels >= 0.5",
            "    positives = tf.reduce_sum(tf.cast(expected, tf.float32))",
            "    negatives = tf.reduce_sum(tf.cast(tf.logical_not(expected), tf.float32))",
            "    if bool(tf.equal(positives, 0)) or bool(tf.equal(negatives, 0)): return tf.constant(0.5, dtype=scores.dtype)",
            "    explicit = parameters.get('thresholds')",
            "    thresholds = tf.convert_to_tensor(explicit, dtype=scores.dtype) if explicit else tf.linspace(tf.cast(0.0, scores.dtype), tf.cast(1.0, scores.dtype), max(int(parameters.get('num_thresholds', 200)), 2))",
            "    x_values = []",
            "    y_values = []",
            "    for threshold in tf.unstack(thresholds):",
            "        predicted = scores >= threshold",
            "        true_positive = tf.reduce_sum(tf.cast(tf.logical_and(predicted, expected), tf.float32))",
            "        false_positive = tf.reduce_sum(tf.cast(tf.logical_and(predicted, tf.logical_not(expected)), tf.float32))",
            "        if parameters.get('curve', 'ROC') == 'PR':",
            "            x_values.append(true_positive / tf.maximum(positives, 1.0))",
            "            y_values.append(true_positive / tf.maximum(tf.reduce_sum(tf.cast(predicted, tf.float32)), 1.0))",
            "        else:",
            "            x_values.append(false_positive / tf.maximum(negatives, 1.0))",
            "            y_values.append(true_positive / tf.maximum(positives, 1.0))",
            "    x = tf.stack(x_values)",
            "    y = tf.stack(y_values)",
            "    order = tf.argsort(x)",
            "    x = tf.gather(x, order)",
            "    y = tf.gather(y, order)",
            "    widths = tf.abs(x[1:] - x[:-1])",
            "    lower = tf.minimum(y[1:], y[:-1])",
            "    upper = tf.maximum(y[1:], y[:-1])",
            "    heights = lower if parameters.get('summation_method', 'interpolation') == 'minoring' else upper if parameters.get('summation_method') == 'majoring' else (y[1:] + y[:-1]) * 0.5",
            "    return tf.clip_by_value(tf.reduce_sum(widths * heights), 0.0, 1.0)",
            "",
            "",
            "def _metric_formula(prediction, target, kind, **parameters):",
            "    expected = tf.cast(target, prediction.dtype)",
            "    if kind == 'accuracy':",
            "        predicted, labels = _classification_labels(prediction, target)",
            "        return tf.reduce_mean(tf.cast(tf.equal(predicted, labels), tf.float32))",
            "    if kind == 'binary_accuracy':",
            "        threshold = parameters.get('threshold', 0.5)",
            "        return tf.reduce_mean(tf.cast(tf.equal(prediction >= threshold, expected >= 0.5), tf.float32))",
            "    if kind == 'categorical_accuracy': return tf.reduce_mean(tf.cast(tf.equal(tf.argmax(prediction, -1), tf.argmax(expected, -1)), tf.float32))",
            "    if kind == 'sparse_categorical_accuracy': return tf.reduce_mean(tf.cast(tf.equal(tf.argmax(prediction, -1), tf.cast(target, tf.int64)), tf.float32))",
            "    if kind in ('top_k_categorical_accuracy', 'sparse_top_k_categorical_accuracy'):",
            "        k = min(max(int(parameters.get('k', 5)), 1), int(prediction.shape[-1]))",
            "        candidates = tf.math.top_k(prediction, k=k).indices",
            "        labels = tf.argmax(expected, -1) if kind == 'top_k_categorical_accuracy' else tf.cast(target, tf.int64)",
            "        return tf.reduce_mean(tf.cast(tf.reduce_any(tf.equal(candidates, labels[..., None]), axis=-1), tf.float32))",
            "    if kind in ('precision', 'recall'):",
            "        predicted, labels = _binary_vectors(prediction, target, parameters.get('threshold', 0.5), parameters.get('top_k'), parameters.get('class_id'))",
            "        true_positive = tf.reduce_sum(tf.cast(tf.logical_and(predicted == 1, labels == 1), tf.float32))",
            "        denominator = tf.reduce_sum(tf.cast(predicted == 1, tf.float32)) if kind == 'precision' else tf.reduce_sum(tf.cast(labels == 1, tf.float32))",
            "        return true_positive / tf.maximum(denominator, 1.0)",
            "    if kind == 'auc':",
            "        scores = tf.sigmoid(prediction) if parameters.get('from_logits', False) else prediction",
            "        if parameters.get('multi_label', False):",
            "            scores = tf.reshape(scores, [-1, scores.shape[-1]])",
            "            labels = tf.reshape(expected, [-1, expected.shape[-1]])",
            "            values = [_auc_binary(scores[:, index], labels[:, index], parameters) for index in range(int(scores.shape[-1]))]",
            "            result = tf.stack(values)",
            "            weights = parameters.get('label_weights')",
            "            if weights: return tf.reduce_sum(result * tf.convert_to_tensor(weights, dtype=result.dtype)) / tf.maximum(tf.reduce_sum(tf.convert_to_tensor(weights, dtype=result.dtype)), 1e-7)",
            "            return tf.reduce_mean(result)",
            "        scores = scores[..., 0] if scores.shape[-1] == 1 else scores[..., 1]",
            "        labels = expected[..., 0] if expected.shape[-1] == 1 else expected[..., 1] if target.shape == prediction.shape else expected",
            "        return _auc_binary(tf.reshape(scores, [-1]), tf.reshape(labels, [-1]), parameters)",
            "    if kind in ('true_positives', 'true_negatives', 'false_positives', 'false_negatives'):",
            "        predicted, labels = _binary_vectors(prediction, target, parameters.get('threshold', 0.5))",
            "        if kind == 'true_positives': return tf.reduce_sum(tf.cast(tf.logical_and(predicted == 1, labels == 1), tf.float32))",
            "        if kind == 'true_negatives': return tf.reduce_sum(tf.cast(tf.logical_and(predicted == 0, labels == 0), tf.float32))",
            "        if kind == 'false_positives': return tf.reduce_sum(tf.cast(tf.logical_and(predicted == 1, labels == 0), tf.float32))",
            "        return tf.reduce_sum(tf.cast(tf.logical_and(predicted == 0, labels == 1), tf.float32))",
            "    if kind == 'mean_absolute_error': return tf.reduce_mean(tf.abs(prediction - expected))",
            "    if kind == 'mean_squared_error': return tf.reduce_mean(tf.square(prediction - expected))",
            "    if kind == 'root_mean_squared_error': return tf.sqrt(tf.reduce_mean(tf.square(prediction - expected)))",
            "    if kind == 'mean_absolute_percentage_error': return tf.reduce_mean(tf.abs(prediction - expected) / tf.maximum(tf.abs(expected), 1e-7)) * 100.0",
            "    if kind == 'mean_squared_logarithmic_error': return tf.reduce_mean(tf.square(tf.math.log1p(tf.maximum(prediction, 0.0)) - tf.math.log1p(tf.maximum(expected, 0.0))))",
            "    if kind == 'cosine_similarity': return tf.reduce_mean(tf.math.l2_normalize(prediction, axis=parameters.get('axis', -1)) * tf.math.l2_normalize(expected, axis=parameters.get('axis', -1)))",
            "    if kind == 'log_cosh_error': return tf.reduce_mean(tf.math.log(tf.cosh(prediction - expected)))",
            "    if kind == 'prediction_mean': return tf.reduce_mean(prediction)",
            "    if kind == 'prediction_sum': return tf.reduce_sum(prediction)",
            "    raise ValueError(f'Unsupported TensorFlow metric adapter: {kind}')",
            "",
            "",
            "_LOSS_ADAPTERS = {",
            "    identifier: functools.partial(_loss_formula, kind=identifier) for identifier in [",
            "        'mean_squared_error', 'mean_absolute_error', 'binary_crossentropy', 'categorical_crossentropy',",
            "        'sparse_categorical_crossentropy', 'huber', 'kullback_leibler_divergence', 'log_cosh',",
            "        'mean_absolute_percentage_error', 'mean_squared_logarithmic_error', 'hinge', 'squared_hinge',",
            "        'categorical_hinge', 'poisson', 'dice', 'tversky',",
            "    ]",
            "}",
            "_METRIC_ADAPTERS = {",
            "    identifier: functools.partial(_metric_formula, kind=identifier) for identifier in [",
            "        'accuracy', 'binary_accuracy', 'categorical_accuracy', 'sparse_categorical_accuracy',",
            "        'top_k_categorical_accuracy', 'sparse_top_k_categorical_accuracy', 'precision', 'recall', 'auc',",
            "        'true_positives', 'true_negatives', 'false_positives', 'false_negatives',",
            "        'mean_absolute_error', 'mean_squared_error', 'root_mean_squared_error',",
            "        'mean_absolute_percentage_error', 'mean_squared_logarithmic_error', 'cosine_similarity',",
            "        'log_cosh_error', 'prediction_mean', 'prediction_sum',",
            "    ]",
            "}",
        ]

    # -------------------------------------------------------------------------
    @staticmethod
    def _condition_matches(condition: dict[str, object], parameters: dict[str, object]) -> bool:
        for parameter_id, expected in condition.items():
            actual = parameters.get(parameter_id)
            if isinstance(expected, dict):
                if "equals" in expected and actual != expected["equals"]:
                    return False
                if "not_equals" in expected and actual == expected["not_equals"]:
                    return False
                if "in" in expected and actual not in expected["in"]:
                    return False
                if "not_in" in expected and actual in expected["not_in"]:
                    return False
            elif (isinstance(expected, list) and actual not in expected) or (
                not isinstance(expected, (dict, list)) and actual != expected
            ):
                return False
        return True

    # -------------------------------------------------------------------------
    @classmethod
    def _normalization_axes(cls, value: object, rank: int) -> list[int]:
        values = cast(list[Any], value) if isinstance(value, list) else [value]
        return sorted({cls._axis(item, rank) for item in values})

    # -------------------------------------------------------------------------
    @classmethod
    def _transposed_values(
        cls, parameters: dict[str, Any], dimensions: int
    ) -> list[dict[str, Any]]:
        kernel_size = cls._spatial_values(parameters, "kernel_size", dimensions, [3] * dimensions)
        strides = cls._spatial_values(parameters, "strides", dimensions, [1] * dimensions)
        dilation = cls._spatial_values(parameters, "dilation_rate", dimensions, [1] * dimensions)
        output_padding = (
            (None,) * dimensions
            if parameters.get("output_padding") is None
            else cls._spatial_nonnegative(parameters, "output_padding", dimensions, [])
        )
        return [
            {
                "kernel": kernel_size[index],
                "stride": strides[index],
                "dilation": dilation[index],
                "padding": str(parameters.get("padding", "valid")),
                "output_padding": output_padding[index],
            }
            for index in range(dimensions)
        ]

    # -------------------------------------------------------------------------
    def generate(
        self,
        graph: ModelGraph,
        ir: CanonicalModelIR,
        catalog: NodeCatalog | None = None,
        *,
        compilation_catalog: CompilationCatalog | None = None,
    ) -> str:
        catalog = catalog or get_node_catalog()
        compilation_catalog = compilation_catalog or get_compilation_catalog()
        graph = graph_with_default_parameters(graph, catalog)
        nodes = {node.id: node for node in graph.nodes}
        summaries = self._summary_map(ir)
        lines = [
            "from __future__ import annotations",
            "",
            "import functools",
            "import tensorflow as tf",
            "",
            "",
            "def _activation(value, name):",
            "    if name == 'linear': return value",
            "    if name == 'relu': return tf.nn.relu(value)",
            "    if name == 'sigmoid': return tf.nn.sigmoid(value)",
            "    if name == 'tanh': return tf.nn.tanh(value)",
            "    if name == 'gelu': return tf.nn.gelu(value)",
            "    if name == 'softmax': return tf.nn.softmax(value, axis=-1)",
            "    if name == 'softplus': return tf.nn.softplus(value)",
            "    if name == 'softsign': return tf.nn.softsign(value)",
            "    if name == 'elu': return tf.nn.elu(value)",
            "    if name == 'selu': return tf.nn.selu(value)",
            "    if name in {'silu', 'swish'}: return tf.nn.silu(value)",
            "    if name == 'mish': return value * tf.math.tanh(tf.nn.softplus(value))",
            "    if name == 'hard_sigmoid': return tf.nn.relu6(value + 3.0) / 6.0",
            "    if name == 'exponential': return tf.math.exp(value)",
            "    raise ValueError(f'Unsupported TensorFlow activation: {name}')",
            "",
            "",
            "def _layer_norm(value, gamma, beta, epsilon=0.001):",
            "    mean, variance = tf.nn.moments(value, axes=[-1], keepdims=True)",
            "    normalized = (value - mean) * tf.math.rsqrt(variance + epsilon)",
            "    return normalized * gamma + beta",
            "",
            "",
            "def _same_pad(value, kernel_size, strides, dilation, fill_value=0.0):",
            "    shape = tf.shape(value)",
            "    output_height = (shape[1] + strides[0] - 1) // strides[0]",
            "    output_width = (shape[2] + strides[1] - 1) // strides[1]",
            "    effective_height = dilation[0] * (kernel_size[0] - 1) + 1",
            "    effective_width = dilation[1] * (kernel_size[1] - 1) + 1",
            "    total_height = tf.maximum((output_height - 1) * strides[0] + effective_height - shape[1], 0)",
            "    total_width = tf.maximum((output_width - 1) * strides[1] + effective_width - shape[2], 0)",
            "    top = total_height // 2",
            "    left = total_width // 2",
            "    paddings = [[0, 0], [top, total_height - top], [left, total_width - left], [0, 0]]",
            "    return tf.pad(value, paddings, constant_values=tf.cast(fill_value, value.dtype))",
            "",
            "",
            "def _dilate_kernel(kernel, dilation):",
            "    for axis, rate in enumerate(dilation):",
            "        if rate > 1:",
            "            size = kernel.shape[axis]",
            "            kernel = tf.repeat(kernel, rate, axis=axis)",
            "            mask = tf.reshape(tf.cast(tf.range(size * rate) % rate == 0, kernel.dtype), [-1 if index == axis else 1 for index in range(kernel.shape.rank)])",
            "            kernel = tf.gather(kernel * mask, tf.range((size - 1) * rate + 1), axis=axis)",
            "    return kernel",
            "",
            "",
            "def _grouped(operation, value, kernel, groups):",
            "    if groups == 1: return operation(value, kernel)",
            "    parts = zip(tf.split(value, groups, axis=-1), tf.split(kernel, groups, axis=-1))",
            "    return tf.concat([operation(part, kernel_part) for part, kernel_part in parts], axis=-1)",
            "",
            "",
            "def _conv2d(value, kernel, bias, strides, dilation, padding, data_format, groups):",
            "    channels_first = data_format == 'channels_first'",
            "    current = tf.transpose(value, [0, 2, 3, 1]) if channels_first else value",
            "    if padding == 'same': current = _same_pad(current, kernel.shape[:2], strides, dilation)",
            "    operation = functools.partial(tf.nn.conv2d, strides=[1, strides[0], strides[1], 1], dilations=[1, dilation[0], dilation[1], 1], padding='VALID')",
            "    current = _grouped(operation, current, kernel, groups)",
            "    if bias is not None: current = tf.nn.bias_add(current, bias)",
            "    return tf.transpose(current, [0, 3, 1, 2]) if channels_first else current",
            "",
            "",
            "def _conv3d(value, kernel, bias, strides, dilation, padding, data_format, groups):",
            "    channels_first = data_format == 'channels_first'",
            "    current = tf.transpose(value, [0, 2, 3, 4, 1]) if channels_first else value",
            "    stride_value = [1, strides[0], strides[1], strides[2], 1]",
            "    kernel = _dilate_kernel(kernel, dilation)",
            "    operation = functools.partial(tf.nn.conv3d, strides=stride_value, padding=padding.upper(), data_format='NDHWC')",
            "    current = _grouped(operation, current, kernel, groups)",
            "    if bias is not None: current = tf.nn.bias_add(current, bias, data_format='NDHWC')",
            "    return tf.transpose(current, [0, 4, 1, 2, 3]) if channels_first else current",
            "",
            "",
            "def _depthwise(value, kernel, bias, strides, dilation, padding, data_format, dimensions):",
            "    channels_first = data_format == 'channels_first'",
            "    if dimensions == 1:",
            "        current = tf.transpose(value, [0, 2, 1]) if channels_first else value",
            "        current = tf.expand_dims(current, axis=1)",
            "        current = tf.raw_ops.DepthwiseConv2dNative(input=current, filter=kernel[None, ...], strides=[1, strides[0], strides[0], 1], dilations=[1, 1, dilation[0], 1], padding=padding.upper())",
            "        current = tf.squeeze(current, axis=1)",
            "        if bias is not None: current = tf.nn.bias_add(current, bias, data_format='NWC')",
            "        return tf.transpose(current, [0, 2, 1]) if channels_first else current",
            "    current = tf.transpose(value, [0, 2, 3, 1]) if channels_first else value",
            "    current = tf.raw_ops.DepthwiseConv2dNative(input=current, filter=kernel, strides=[1, strides[0], strides[1], 1], dilations=[1, dilation[0], dilation[1], 1], padding=padding.upper())",
            "    if bias is not None: current = tf.nn.bias_add(current, bias, data_format='NHWC')",
            "    return tf.transpose(current, [0, 3, 1, 2]) if channels_first else current",
            "",
            "",
            "def _separable(value, depthwise_kernel, pointwise_kernel, bias, strides, dilation, padding, data_format, dimensions):",
            "    current = _depthwise(value, depthwise_kernel, None, strides, dilation, padding, data_format, dimensions)",
            "    if dimensions == 1:",
            "        return _conv1d(current, pointwise_kernel, bias, 1, 1, 'valid', data_format, 1)",
            "    return _conv2d(current, pointwise_kernel, bias, (1, 1), (1, 1), 'valid', data_format, 1)",
            "",
            "",
            "def _transposed(value, kernel, bias, filters, strides, dilation, crops, data_format, dimensions):",
            "    channels_first = data_format == 'channels_first'",
            "    if channels_first:",
            "        value = tf.transpose(value, [0, *range(2, dimensions + 2), 1])",
            "    kernel = _dilate_kernel(kernel, dilation)",
            "    input_shape = tf.shape(value)",
            "    sizes = [(input_shape[index + 1] - 1) * strides[index] + kernel.shape[index] + max(0, -crops[index][1]) for index in range(dimensions)]",
            "    data_name = {1: 'NWC', 2: 'NHWC', 3: 'NDHWC'}[dimensions]",
            "    operation = getattr(tf.nn, f'conv{dimensions}d_transpose')",
            "    current = operation(value, kernel, output_shape=tf.stack([input_shape[0], *sizes, filters]), strides=strides, padding='VALID', data_format=data_name)",
            "    current = current[(slice(None), *(slice(left, size - max(0, right)) for size, (left, right) in zip(sizes, crops)), slice(None))]",
            "    if bias is not None: current = tf.nn.bias_add(current, bias, data_format=data_name)",
            "    if channels_first: current = tf.transpose(current, [0, dimensions + 1, *range(1, dimensions + 1)])",
            "    return current",
            "",
            "",
            "def _same_pad_1d(value, kernel_size, stride, dilation, fill_value=0.0):",
            "    length = tf.shape(value)[1]",
            "    output_length = (length + stride - 1) // stride",
            "    effective_kernel = dilation * (kernel_size - 1) + 1",
            "    total = tf.maximum((output_length - 1) * stride + effective_kernel - length, 0)",
            "    left = total // 2",
            "    paddings = [[0, 0], [left, total - left], [0, 0]]",
            "    return tf.pad(value, paddings, constant_values=tf.cast(fill_value, value.dtype))",
            "",
            "",
            "def _conv1d(value, kernel, bias, stride, dilation, padding, data_format, groups):",
            "    channels_first = data_format == 'channels_first'",
            "    current = tf.transpose(value, [0, 2, 1]) if channels_first else value",
            "    if padding == 'same': current = _same_pad_1d(current, kernel.shape[0], stride, dilation)",
            "    operation = functools.partial(tf.nn.conv1d, stride=stride, dilations=dilation, padding='VALID', data_format='NWC')",
            "    current = _grouped(operation, current, kernel, groups)",
            "    if bias is not None: current = tf.nn.bias_add(current, bias, data_format='NWC')",
            "    return tf.transpose(current, [0, 2, 1]) if channels_first else current",
            "",
            "",
            "def _max_pool2d(value, pool_size, strides, padding, data_format):",
            "    channels_first = data_format == 'channels_first'",
            "    current = tf.transpose(value, [0, 2, 3, 1]) if channels_first else value",
            "    if padding == 'same': current = _same_pad(current, pool_size, strides, (1, 1), float('-inf'))",
            "    current = tf.nn.max_pool2d(current, ksize=pool_size, strides=strides, padding='VALID' if padding == 'same' else padding.upper(), data_format='NHWC')",
            "    return tf.transpose(current, [0, 3, 1, 2]) if channels_first else current",
            "",
            "",
            "def _pool_nd(value, pool_size, strides, padding, data_format, mode):",
            "    dimensions = len(pool_size)",
            "    channels_first = data_format == 'channels_first'",
            "    if channels_first:",
            "        value = tf.transpose(value, [0, *range(2, dimensions + 2), 1])",
            "    operation = getattr(tf.nn, f'{mode}_pool{dimensions}d')",
            "    format_name = {1: 'NWC', 2: 'NHWC', 3: 'NDHWC'}[dimensions]",
            "    current = operation(value, ksize=pool_size, strides=strides, padding=padding.upper(), data_format=format_name)",
            "    if channels_first:",
            "        current = tf.transpose(current, [0, dimensions + 1, *range(1, dimensions + 1)])",
            "    return current",
            "",
            "",
            "def _global_pool_nd(value, dimensions, data_format, mode, keepdims):",
            "    channels_first = data_format == 'channels_first'",
            "    if channels_first:",
            "        value = tf.transpose(value, [0, *range(2, dimensions + 2), 1])",
            "    spatial_axes = list(range(1, dimensions + 1))",
            "    operation = tf.reduce_mean if mode == 'average' else tf.reduce_max",
            "    current = operation(value, axis=spatial_axes, keepdims=keepdims)",
            "    if channels_first and keepdims:",
            "        current = tf.transpose(current, [0, dimensions + 1, *range(1, dimensions + 1)])",
            "    return current",
            "",
            "",
            "def _upsample_nd(value, size, data_format, interpolation):",
            "    dimensions = len(size)",
            "    channels_first = data_format == 'channels_first'",
            "    if channels_first:",
            "        value = tf.transpose(value, [0, *range(2, dimensions + 2), 1])",
            "    if interpolation == 'bilinear' and dimensions == 2:",
            "        target = [tf.shape(value)[1] * size[0], tf.shape(value)[2] * size[1]]",
            "        current = tf.image.resize(value, target, method='bilinear')",
            "    else:",
            "        current = value",
            "        for axis, multiplier in enumerate(size, start=1):",
            "            current = tf.repeat(current, multiplier, axis=axis)",
            "    if channels_first:",
            "        current = tf.transpose(current, [0, dimensions + 1, *range(1, dimensions + 1)])",
            "    return current",
            "",
            "",
            "def _pad_nd(value, pairs, data_format):",
            "    dimensions = len(pairs)",
            "    if data_format == 'channels_first':",
            "        paddings = [[0, 0], [0, 0], *pairs]",
            "    else:",
            "        paddings = [[0, 0], *pairs, [0, 0]]",
            "    return tf.pad(value, paddings)",
            "",
            "",
            "def _lstm(value, kernel, bias, units, return_sequences):",
            "    initial = (tf.zeros([tf.shape(value)[0], units], value.dtype), tf.zeros([tf.shape(value)[0], units], value.dtype))",
            "    def step(carry, current):",
            "        hidden, cell = carry",
            "        gates = tf.matmul(tf.concat([current, hidden], axis=-1), kernel)",
            "        if bias is not None: gates = gates + bias",
            "        input_gate, forget_gate, candidate, output_gate = tf.split(gates, 4, axis=-1)",
            "        next_cell = tf.sigmoid(forget_gate) * cell + tf.sigmoid(input_gate) * tf.tanh(candidate)",
            "        next_hidden = tf.sigmoid(output_gate) * tf.tanh(next_cell)",
            "        return next_hidden, next_cell",
            "    hidden_sequence, _ = tf.scan(step, tf.transpose(value, [1, 0, 2]), initializer=initial)",
            "    sequence = tf.transpose(hidden_sequence, [1, 0, 2])",
            "    return sequence if return_sequences else sequence[:, -1, :]",
            "",
            "",
            "def _gru(value, kernel, bias, units, return_sequences):",
            "    initial = tf.zeros([tf.shape(value)[0], units], value.dtype)",
            "    def step(hidden, current):",
            "        projected = tf.matmul(current, kernel[:-units])",
            "        recurrent = tf.matmul(hidden, kernel[-units:])",
            "        if bias is not None: projected, recurrent = projected + bias[0], recurrent + bias[1]",
            "        update_input, reset_input, candidate_input = tf.split(projected, 3, axis=-1)",
            "        update_state, reset_state, candidate_state = tf.split(recurrent, 3, axis=-1)",
            "        update_gate = tf.sigmoid(update_input + update_state)",
            "        reset_gate = tf.sigmoid(reset_input + reset_state)",
            "        candidate = tf.tanh(candidate_input + reset_gate * candidate_state)",
            "        return (1.0 - update_gate) * candidate + update_gate * hidden",
            "    hidden_sequence = tf.scan(step, tf.transpose(value, [1, 0, 2]), initializer=initial)",
            "    sequence = tf.transpose(hidden_sequence, [1, 0, 2])",
            "    return sequence if return_sequences else sequence[:, -1, :]",
            "",
            "",
            "def _simple_rnn(value, kernel, bias, units, return_sequences):",
            "    initial = tf.zeros([tf.shape(value)[0], units], value.dtype)",
            "    def step(hidden, current):",
            "        state = tf.matmul(tf.concat([current, hidden], axis=-1), kernel)",
            "        if bias is not None: state = state + bias",
            "        return tf.tanh(state)",
            "    hidden_sequence = tf.scan(step, tf.transpose(value, [1, 0, 2]), initializer=initial)",
            "    sequence = tf.transpose(hidden_sequence, [1, 0, 2])",
            "    return sequence if return_sequences else sequence[:, -1, :]",
            "",
            "",
            "def _recurrent(value, cell, kernel, bias, units, return_sequences):",
            "    if cell == 'simple_rnn': return _simple_rnn(value, kernel, bias, units, return_sequences)",
            "    if cell == 'lstm': return _lstm(value, kernel, bias, units, return_sequences)",
            "    if cell == 'gru': return _gru(value, kernel, bias, units, return_sequences)",
            "    raise ValueError(f'Unsupported recurrent cell: {cell}')",
            "",
            "",
            "def _bidirectional(value, cell, forward_kernel, forward_bias, backward_kernel, backward_bias, units, merge_mode, return_sequences):",
            "    forward = _recurrent(value, cell, forward_kernel, forward_bias, units, return_sequences)",
            "    backward = _recurrent(tf.reverse(value, axis=[1]), cell, backward_kernel, backward_bias, units, return_sequences)",
            "    if return_sequences: backward = tf.reverse(backward, axis=[1])",
            "    if merge_mode == 'sum': merged = forward + backward",
            "    elif merge_mode == 'mul': merged = forward * backward",
            "    elif merge_mode == 'ave': merged = (forward + backward) / 2.0",
            "    elif merge_mode == 'concat': merged = tf.concat([forward, backward], axis=-1)",
            "    else: raise ValueError(f'Unsupported bidirectional merge mode: {merge_mode}')",
            "    return merged",
            "",
            "",
            "def _sinusoidal_encoding(value):",
            "    positions = tf.cast(tf.range(tf.shape(value)[1])[:, None], value.dtype)",
            "    indices = tf.cast(tf.range(tf.shape(value)[2])[None, :], value.dtype)",
            "    dimension = tf.cast(tf.shape(value)[2], value.dtype)",
            "    rates = tf.pow(tf.cast(10000.0, value.dtype), (2.0 * tf.floor(indices / 2.0)) / dimension)",
            "    angles = positions / rates",
            "    even = tf.equal(tf.math.floormod(tf.cast(indices, tf.int32), 2), 0)",
            "    encoding = tf.where(even, tf.sin(angles), tf.cos(angles))",
            "    return value + encoding[None, :, :]",
            "",
            "",
            "def _multi_head_attention(query, context, query_kernel, query_bias, key_kernel, key_bias, value_kernel, value_bias, output_kernel, output_bias, heads, key_dim, value_dim, output_shape):",
            "    query_projection = tf.matmul(query, query_kernel)",
            "    key_projection = tf.matmul(context, key_kernel)",
            "    value_projection = tf.matmul(context, value_kernel)",
            "    if query_bias is not None: query_projection = query_projection + query_bias",
            "    if key_bias is not None: key_projection = key_projection + key_bias",
            "    if value_bias is not None: value_projection = value_projection + value_bias",
            "    query_projection = tf.transpose(tf.reshape(query_projection, [tf.shape(query)[0], tf.shape(query)[1], heads, key_dim]), [0, 2, 1, 3])",
            "    key_projection = tf.transpose(tf.reshape(key_projection, [tf.shape(context)[0], tf.shape(context)[1], heads, key_dim]), [0, 2, 1, 3])",
            "    value_projection = tf.transpose(tf.reshape(value_projection, [tf.shape(context)[0], tf.shape(context)[1], heads, value_dim]), [0, 2, 1, 3])",
            "    scores = tf.einsum('bhqd,bhkd->bhqk', query_projection, key_projection) / tf.sqrt(tf.cast(key_dim, query.dtype))",
            "    weights = tf.nn.softmax(scores, axis=-1)",
            "    attended = tf.einsum('bhqk,bhkv->bhqv', weights, value_projection)",
            "    attended = tf.reshape(tf.transpose(attended, [0, 2, 1, 3]), [tf.shape(query)[0], tf.shape(query)[1], heads * value_dim])",
            "    result = tf.matmul(attended, output_kernel)",
            "    if output_bias is not None: result = result + output_bias",
            "    if output_shape is not None: result = tf.reshape(result, [tf.shape(result)[0], tf.shape(result)[1], *output_shape])",
            "    return result",
            "",
            "",
            "def _glorot_uniform(shape):",
            "    receptive = functools.reduce(lambda left, right: left * right, shape[:-2], 1)",
            "    limit = (6.0 / (receptive * (shape[-2] + shape[-1]))) ** 0.5",
            "    return tf.random.uniform(shape, -limit, limit)",
            "",
            "",
            "def _recurrent_kernel(input_size, units, gates):",
            "    orthogonal, _ = tf.linalg.qr(tf.random.normal([units * gates, units]))",
            "    return tf.concat([_glorot_uniform([input_size, units * gates]), tf.transpose(orthogonal)], axis=0)",
            "",
            "",
            "def _recurrent_bias(cell, units):",
            "    if cell == 'gru': return tf.zeros([2, 3 * units], tf.float32)",
            "    if cell == 'lstm': return tf.concat([tf.zeros([units]), tf.ones([units]), tf.zeros([2 * units])], axis=0)",
            "    return tf.zeros([units], tf.float32)",
            "",
            "",
            "def _initialize(shape, initializer, dtype):",
            "    identifier = initializer.get('id', 'zeros') if isinstance(initializer, dict) else initializer",
            "    if identifier in (None, 'zeros'): return tf.zeros(shape, dtype=dtype)",
            "    if identifier == 'ones': return tf.ones(shape, dtype=dtype)",
            "    if identifier in ('random_normal', 'normal'): return tf.random.normal(shape, dtype=dtype)",
            "    if identifier in ('random_uniform', 'uniform'): return tf.random.uniform(shape, dtype=dtype)",
            "    return tf.zeros(shape, dtype=dtype)",
            "",
            "",
            "class GeneratedModel(tf.Module):",
            "    def __init__(self) -> None:",
            "        super().__init__(name='neuro_weave_model')",
        ]

        for item in ir.ordered_nodes:
            node = nodes[item.node_id]
            params = node.parameters
            definition = item.definition_id
            name = item.variable_name
            source_spec = summaries.get(item.input_node_ids[0]) if item.input_node_ids else None
            if definition == "input.constant":
                shape = params.get("shape", [1])
                dtype = params.get("dtype", "float32")
                value = params.get("value", 0)
                lines.append(
                    f"        self.{name} = tf.broadcast_to(tf.cast(tf.convert_to_tensor({value!r}), {dtype!r}), {shape!r})"
                )
            elif definition == "input.parameter":
                shape = params.get("shape", [1])
                dtype = params.get("dtype", "float32")
                initializer = params.get("initializer", "zeros")
                lines.append(
                    f"        self.{name} = tf.Variable(_initialize({shape!r}, {initializer!r}, {dtype!r}), trainable={bool(params.get('trainable', True))!r}, name={name!r})"
                )
            elif definition == "layer.prelu":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow PReLU node {node.id} requires a known input shape"
                    )
                alpha_shape = list(source_spec.shape[1:])
                if not all(isinstance(value, int) for value in alpha_shape):
                    raise ValueError(
                        f"TensorFlow PReLU node {node.id} requires known input dimensions"
                    )
                shared_axes = params.get("shared_axes")
                if shared_axes is not None:
                    if not isinstance(shared_axes, list):
                        raise ValueError("TensorFlow PReLU shared_axes must be a list or null")
                    for shared_axis in cast(list[Any], shared_axes):
                        if (
                            not isinstance(shared_axis, int)
                            or not 1 <= shared_axis < source_spec.rank
                        ):
                            raise ValueError(
                                "TensorFlow PReLU shared_axes must contain non-batch axes"
                            )
                        alpha_shape[shared_axis - 1] = 1
                lines.append(
                    f"        self.{name}_alpha = tf.Variable(_initialize({alpha_shape!r}, {params.get('alpha_initializer', 'zeros')!r}, 'float32'), name={name + '_alpha'!r})"
                )
            elif definition == "layer.rms_norm":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow RMSNormalization node {node.id} requires a known input shape"
                    )
                axis = self._axis(params.get("axis", -1), source_spec.rank)
                dimension = self._static_dimension(source_spec, axis)
                if dimension is None:
                    raise ValueError(
                        f"TensorFlow RMSNormalization node {node.id} requires a known normalized dimension"
                    )
                broadcast = [1] * source_spec.rank
                broadcast[axis] = dimension
                lines.append(f"        self.{name}_axis = {axis}")
                lines.append(f"        self.{name}_broadcast = {broadcast!r}")
                lines.append(
                    f"        self.{name}_epsilon = {float(params.get('epsilon', 1e-6))!r}"
                )
                lines.append(
                    f"        self.{name}_scale = tf.Variable(tf.ones([{dimension}], tf.float32), name={name + '_scale'!r})"
                )
            elif definition == "layer.unit_norm":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow UnitNormalization node {node.id} requires a known input rank"
                    )
                lines.append(
                    f"        self.{name}_axis = {self._axis(params.get('axis', -1), source_spec.rank)}"
                )
            elif definition == "layer.group_norm":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow GroupNormalization node {node.id} requires a known input shape"
                    )
                rank = source_spec.rank
                axis = self._axis(params.get("axis", -1), rank)
                channels = self._static_dimension(source_spec, axis)
                groups = int(params.get("groups", 32))
                if channels is None:
                    raise ValueError(
                        f"TensorFlow GroupNormalization node {node.id} requires a known channel dimension"
                    )
                if channels % groups != 0:
                    raise ValueError(
                        "TensorFlow GroupNormalization channels must be divisible by groups"
                    )
                permutation = [index for index in range(rank) if index != axis] + [axis]
                inverse = [permutation.index(index) for index in range(rank)]
                reduction_axes = [index for index in range(1, rank + 1) if index != rank - 1]
                broadcast = [1] * rank
                broadcast[-1] = channels
                lines.append(f"        self.{name}_axis = {axis}")
                lines.append(f"        self.{name}_groups = {groups}")
                lines.append(f"        self.{name}_permutation = {permutation!r}")
                lines.append(f"        self.{name}_inverse = {inverse!r}")
                lines.append(f"        self.{name}_reduction_axes = {reduction_axes!r}")
                lines.append(f"        self.{name}_broadcast = {broadcast!r}")
                lines.append(
                    f"        self.{name}_epsilon = {float(params.get('epsilon', 0.001))!r}"
                )
                lines.append(
                    f"        self.{name}_gamma = tf.Variable(_initialize([{channels}], {params.get('gamma_initializer', 'ones')!r}, 'float32'), name={name + '_gamma'!r})"
                    if bool(params.get("scale", True))
                    else f"        self.{name}_gamma = None"
                )
                lines.append(
                    f"        self.{name}_beta = tf.Variable(_initialize([{channels}], {params.get('beta_initializer', 'zeros')!r}, 'float32'), name={name + '_beta'!r})"
                    if bool(params.get("center", True))
                    else f"        self.{name}_beta = None"
                )
            elif definition == "layer.dense":
                input_features = self._static_dimension(source_spec, -1)
                if input_features is None:
                    raise ValueError(
                        f"TensorFlow Dense node {node.id} requires a known input feature dimension"
                    )
                units = int(params.get("units", 32))
                lines.append(
                    f"        self.{name}_kernel = tf.Variable(_glorot_uniform([{input_features}, {units}]), name={name + '_kernel'!r})"
                )
                if bool(params.get("use_bias", True)):
                    lines.append(
                        f"        self.{name}_bias = tf.Variable(tf.zeros([{units}], tf.float32), name={name + '_bias'!r})"
                    )
                else:
                    lines.append(f"        self.{name}_bias = None")
            elif definition == "layer.embedding":
                vocab = int(params.get("vocabulary_size", 10000))
                dim = int(params.get("embedding_dim", 128))
                lines.append(
                    f"        self.{name}_table = tf.Variable(tf.random.uniform([{vocab}, {dim}], -0.05, 0.05), name={name + '_table'!r})"
                )
            elif definition == "layer.batch_norm":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow BatchNorm node {node.id} requires a known input rank"
                    )
                rank = source_spec.rank
                axis = self._axis(params.get("axis", -1), rank)
                channels = self._static_dimension(source_spec, axis)
                if channels is None:
                    raise ValueError(
                        f"TensorFlow BatchNorm node {node.id} requires a known normalized dimension"
                    )
                lines.append(f"        self.{name}_axis = {axis}")
                lines.append(
                    f"        self.{name}_epsilon = {float(params.get('epsilon', 0.001))!r}"
                )
                lines.append(
                    f"        self.{name}_moving_mean = tf.Variable(tf.zeros([{channels}], tf.float32), trainable=False, name={name + '_moving_mean'!r})"
                )
                lines.append(
                    f"        self.{name}_moving_variance = tf.Variable(tf.ones([{channels}], tf.float32), trainable=False, name={name + '_moving_variance'!r})"
                )
                lines.append(
                    f"        self.{name}_gamma = tf.Variable(tf.ones([{channels}], tf.float32), name={name + '_gamma'!r})"
                    if bool(params.get("scale", True))
                    else f"        self.{name}_gamma = None"
                )
                lines.append(
                    f"        self.{name}_beta = tf.Variable(tf.zeros([{channels}], tf.float32), name={name + '_beta'!r})"
                    if bool(params.get("center", True))
                    else f"        self.{name}_beta = None"
                )
            elif definition == "layer.layer_norm":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow LayerNorm node {node.id} requires a known input shape"
                    )
                axes = self._normalization_axes(params.get("axis", [-1]), source_spec.rank)
                shape = cast(list[Any], source_spec.shape)
                normalized_shape = [shape[index] for index in axes]
                if not all(isinstance(value, int) for value in normalized_shape):
                    raise ValueError(
                        f"TensorFlow LayerNorm node {node.id} requires known normalized dimensions"
                    )
                broadcast = [1] * source_spec.rank
                for axis, dimension in zip(axes, normalized_shape, strict=True):
                    broadcast[axis] = int(dimension)
                lines.append(f"        self.{name}_axes = {axes!r}")
                lines.append(
                    f"        self.{name}_epsilon = {float(params.get('epsilon', 0.001))!r}"
                )
                lines.append(f"        self.{name}_broadcast = {broadcast!r}")
                lines.append(
                    f"        self.{name}_gamma = tf.Variable(tf.ones({normalized_shape!r}, tf.float32), name={name + '_gamma'!r})"
                    if bool(params.get("scale", True))
                    else f"        self.{name}_gamma = None"
                )
                lines.append(
                    f"        self.{name}_beta = tf.Variable(tf.zeros({normalized_shape!r}, tf.float32), name={name + '_beta'!r})"
                    if bool(params.get("center", True))
                    else f"        self.{name}_beta = None"
                )
            elif definition == "conv.conv3d":
                if source_spec is None or source_spec.rank != 5:
                    raise ValueError(f"TensorFlow Conv3D node {node.id} requires a rank-5 input")
                data_format = str(params.get("data_format", "channels_last"))
                channel_index = 4 if data_format == "channels_last" else 1
                input_channels = self._static_dimension(source_spec, channel_index)
                if input_channels is None:
                    raise ValueError(
                        f"TensorFlow Conv3D node {node.id} requires known input channels"
                    )
                kernel_size = self._spatial_values(params, "kernel_size", 3, [3, 3, 3])
                filters = int(params.get("filters", 32))
                groups = int(params.get("groups", 1))
                if input_channels % groups != 0 or filters % groups != 0:
                    raise ValueError(
                        "TensorFlow Conv3D channels and filters must be divisible by groups"
                    )
                lines.append(
                    f"        self.{name}_kernel = tf.Variable(_glorot_uniform([{kernel_size[0]}, {kernel_size[1]}, {kernel_size[2]}, {input_channels // groups}, {filters}]), name={name + '_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_bias = tf.Variable(tf.zeros([{filters}], tf.float32), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )
            elif definition == "conv.depthwise":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow depthwise node {node.id} requires a known input shape"
                    )
                dimensions = int(params.get("dimensions", 2))
                if dimensions not in {1, 2} or source_spec.rank != dimensions + 2:
                    raise ValueError(
                        f"TensorFlow depthwise node {node.id} expects a rank {dimensions + 2} input"
                    )
                data_format = str(params.get("data_format", "channels_last"))
                channel_index = dimensions + 1 if data_format == "channels_last" else 1
                input_channels = self._static_dimension(source_spec, channel_index)
                if input_channels is None:
                    raise ValueError(
                        f"TensorFlow depthwise node {node.id} requires known input channels"
                    )
                kernel_size = self._spatial_values(
                    params, "kernel_size", dimensions, [3] * dimensions
                )
                depth_multiplier = int(params.get("depth_multiplier", 1))
                kernel_shape = (*kernel_size, input_channels, depth_multiplier)
                lines.append(
                    f"        self.{name}_depthwise_kernel = tf.Variable(_glorot_uniform({kernel_shape!r}), name={name + '_depthwise_kernel'!r})"
                )
                output_channels = input_channels * depth_multiplier
                lines.append(
                    f"        self.{name}_bias = tf.Variable(tf.zeros([{output_channels}], tf.float32), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )
            elif definition == "conv.separable":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow separable node {node.id} requires a known input shape"
                    )
                dimensions = int(params.get("dimensions", 2))
                if dimensions not in {1, 2} or source_spec.rank != dimensions + 2:
                    raise ValueError(
                        f"TensorFlow separable node {node.id} expects a rank {dimensions + 2} input"
                    )
                data_format = str(params.get("data_format", "channels_last"))
                channel_index = dimensions + 1 if data_format == "channels_last" else 1
                input_channels = self._static_dimension(source_spec, channel_index)
                if input_channels is None:
                    raise ValueError(
                        f"TensorFlow separable node {node.id} requires known input channels"
                    )
                kernel_size = self._spatial_values(
                    params, "kernel_size", dimensions, [3] * dimensions
                )
                depth_multiplier = int(params.get("depth_multiplier", 1))
                filters = int(params.get("filters", 32))
                depth_channels = input_channels * depth_multiplier
                depthwise_shape = (*kernel_size, input_channels, depth_multiplier)
                pointwise_shape = (*([1] * dimensions), depth_channels, filters)
                lines.append(
                    f"        self.{name}_depthwise_kernel = tf.Variable(_glorot_uniform({depthwise_shape!r}), name={name + '_depthwise_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_pointwise_kernel = tf.Variable(_glorot_uniform({pointwise_shape!r}), name={name + '_pointwise_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_bias = tf.Variable(tf.zeros([{filters}], tf.float32), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )
            elif definition == "conv.transposed":
                if source_spec is None:
                    raise ValueError(
                        f"TensorFlow transposed convolution node {node.id} requires a known input shape"
                    )
                dimensions = int(params.get("dimensions", 2))
                if dimensions not in {1, 2, 3} or source_spec.rank != dimensions + 2:
                    raise ValueError(
                        f"TensorFlow transposed convolution node {node.id} expects a rank {dimensions + 2} input"
                    )
                data_format = str(params.get("data_format", "channels_last"))
                channel_index = dimensions + 1 if data_format == "channels_last" else 1
                input_channels = self._static_dimension(source_spec, channel_index)
                if input_channels is None:
                    raise ValueError(
                        f"TensorFlow transposed convolution node {node.id} requires known input channels"
                    )
                kernel_size = self._spatial_values(
                    params, "kernel_size", dimensions, [3] * dimensions
                )
                filters = int(params.get("filters", 32))
                lines.append(
                    f"        self.{name}_kernel = tf.Variable(_glorot_uniform({(*kernel_size, filters, input_channels)!r}), name={name + '_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_bias = tf.Variable(tf.zeros([{filters}], tf.float32), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )
            elif definition == "conv.conv1d":
                if source_spec is None or source_spec.rank != 3:
                    raise ValueError(f"TensorFlow Conv1D node {node.id} requires a rank-3 input")
                data_format = str(params.get("data_format", "channels_last"))
                channel_index = 2 if data_format == "channels_last" else 1
                input_channels = self._static_dimension(source_spec, channel_index)
                if input_channels is None:
                    raise ValueError(
                        f"TensorFlow Conv1D node {node.id} requires known input channels"
                    )
                kernel_size = params.get("kernel_size", [3])
                if not isinstance(kernel_size, list) or len(cast(list[Any], kernel_size)) != 1:
                    raise ValueError("TensorFlow Conv1D expects one kernel_size value")
                filters = int(params.get("filters", 32))
                groups = int(params.get("groups", 1))
                if input_channels % groups != 0 or filters % groups != 0:
                    raise ValueError(
                        "TensorFlow Conv1D channels and filters must be divisible by groups"
                    )
                kernel = int(cast(int, kernel_size[0]))
                lines.append(
                    f"        self.{name}_kernel = tf.Variable(_glorot_uniform([{kernel}, {input_channels // groups}, {filters}]), name={name + '_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_bias = tf.Variable(tf.zeros([{filters}], tf.float32), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )
            elif definition == "conv.conv2d":
                if source_spec is None or source_spec.rank != 4:
                    raise ValueError(f"TensorFlow Conv2D node {node.id} requires a rank-4 input")
                data_format = str(params.get("data_format", "channels_last"))
                channel_index = 3 if data_format == "channels_last" else 1
                input_channels = self._static_dimension(source_spec, channel_index)
                if input_channels is None:
                    raise ValueError(
                        f"TensorFlow Conv2D node {node.id} requires known input channels"
                    )
                groups = int(params.get("groups", 1))
                kernel_size = self._spatial_tuple(params, "kernel_size", [3, 3])
                filters = int(params.get("filters", 32))
                lines.append(
                    f"        self.{name}_kernel = tf.Variable(_glorot_uniform([{kernel_size[0]}, {kernel_size[1]}, {input_channels // groups}, {filters}]), name={name + '_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_bias = tf.Variable(tf.zeros([{filters}], tf.float32), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )
            elif definition in {
                "recurrent.simple_rnn",
                "recurrent.bidirectional",
                "recurrent.stack",
            }:
                if source_spec is None or source_spec.rank != 3:
                    raise ValueError(f"TensorFlow recurrent node {node.id} requires a rank-3 input")
                input_size = self._static_dimension(source_spec, -1)
                if input_size is None:
                    raise ValueError(f"Recurrent node {node.id} requires a known feature dimension")
                if (
                    params.get("activation", "tanh") != "tanh"
                    or params.get("recurrent_activation", "sigmoid") != "sigmoid"
                ):
                    raise ValueError(
                        "Native TensorFlow recurrent export supports tanh/sigmoid only"
                    )
                if (
                    float(params.get("dropout", 0.0)) != 0.0
                    or float(params.get("recurrent_dropout", 0.0)) != 0.0
                ):
                    raise ValueError(
                        "TensorFlow recurrent export does not support recurrent dropout"
                    )
                if (
                    params.get("go_backwards", False)
                    or params.get("stateful", False)
                    or params.get("unroll", False)
                ):
                    raise ValueError(
                        "TensorFlow recurrent export does not support go_backwards, stateful, or unroll"
                    )
                units = int(params.get("units", 64))
                cell = (
                    "simple_rnn"
                    if definition == "recurrent.simple_rnn"
                    else str(params.get("cell", "lstm"))
                )
                if cell not in {"simple_rnn", "lstm", "gru"}:
                    raise ValueError(f"Unsupported recurrent cell: {cell}")
                if definition == "recurrent.bidirectional":
                    merge_mode = str(params.get("merge_mode", "concat"))
                    if merge_mode not in {"sum", "mul", "concat", "ave"}:
                        raise ValueError(f"Unsupported bidirectional merge mode: {merge_mode}")
                    if params.get("return_state", False):
                        raise ValueError(
                            "TensorFlow bidirectional export does not expose recurrent state ports"
                        )
                if definition == "recurrent.stack":
                    if str(params.get("merge_mode", "concat")) != "concat":
                        raise ValueError("Recurrent stack merge_mode must remain concat")
                    if params.get("return_state", False):
                        raise ValueError(
                            "TensorFlow recurrent stack does not expose recurrent state ports"
                        )
                gate_count = {"simple_rnn": 1, "lstm": 4, "gru": 3}[cell]
                bias = bool(params.get("use_bias", True))
                if definition == "recurrent.simple_rnn":
                    lines.append(
                        f"        self.{name}_kernel = tf.Variable(_recurrent_kernel({input_size}, {units}, 1), name={name + '_kernel'!r})"
                    )
                    lines.append(
                        f"        self.{name}_bias = tf.Variable(_recurrent_bias('simple_rnn', {units}), name={name + '_bias'!r})"
                        if bias
                        else f"        self.{name}_bias = None"
                    )
                elif definition == "recurrent.bidirectional":
                    for direction in ("forward", "backward"):
                        lines.append(
                            f"        self.{name}_{direction}_kernel = tf.Variable(_recurrent_kernel({input_size}, {units}, {gate_count}), name={name + '_' + direction + '_kernel'!r})"
                        )
                        lines.append(
                            f"        self.{name}_{direction}_bias = tf.Variable(_recurrent_bias({cell!r}, {units}), name={name + '_' + direction + '_bias'!r})"
                            if bias
                            else f"        self.{name}_{direction}_bias = None"
                        )
                else:
                    layers = int(params.get("layers", 2))
                    if layers < 1:
                        raise ValueError("Recurrent stack layers must be positive")
                    layer_input_size = input_size
                    for layer_index in range(layers):
                        lines.append(
                            f"        self.{name}_layer{layer_index}_kernel = tf.Variable(_recurrent_kernel({layer_input_size}, {units}, {gate_count}), name={name + '_layer' + str(layer_index) + '_kernel'!r})"
                        )
                        lines.append(
                            f"        self.{name}_layer{layer_index}_bias = tf.Variable(_recurrent_bias({cell!r}, {units}), name={name + '_layer' + str(layer_index) + '_bias'!r})"
                            if bias
                            else f"        self.{name}_layer{layer_index}_bias = None"
                        )
                        layer_input_size = units
            elif definition == "transformer.positional_encoding":
                if source_spec is None or source_spec.rank != 3:
                    raise ValueError(
                        f"TensorFlow positional encoding node {node.id} requires a rank-3 input"
                    )
                if str(params.get("mode", "sinusoidal")) == "learned":
                    sequence_length = self._static_dimension(source_spec, 1)
                    feature_dimension = self._static_dimension(source_spec, 2)
                    if sequence_length is None or feature_dimension is None:
                        raise ValueError(
                            f"TensorFlow learned positional encoding node {node.id} requires static sequence and feature dimensions"
                        )
                    lines.append(
                        f"        self.{name}_embedding = tf.Variable(tf.zeros([{sequence_length}, {feature_dimension}], tf.float32), trainable={bool(params.get('trainable', True))!r}, name={name + '_embedding'!r})"
                    )
            elif definition in {
                "transformer.encoder_block",
                "transformer.decoder_block",
                "transformer.stack",
            }:
                if source_spec is None or source_spec.rank != 3:
                    raise ValueError(
                        f"TensorFlow {definition} node {node.id} requires a rank-3 query input"
                    )
                if float(params.get("dropout", 0.0)) != 0.0:
                    raise ValueError("Native TensorFlow transformer blocks support dropout=0 only")
                query_dimension = self._static_dimension(source_spec, -1)
                context_spec = source_spec
                for binding in item.input_bindings:
                    if binding.target_port_id == "context":
                        context_spec = summaries.get(binding.source_node_id)
                if query_dimension is None or (
                    definition == "transformer.decoder_block"
                    and (context_spec is None or context_spec.rank != 3)
                ):
                    raise ValueError(
                        f"TensorFlow {definition} node {node.id} requires known rank-3 dimensions"
                    )
                context_dimension = self._static_dimension(context_spec, -1)
                if context_dimension is None:
                    raise ValueError(
                        f"TensorFlow {definition} node {node.id} requires a known context dimension"
                    )
                layer_count = int(params.get("layers", 1))
                if layer_count < 1:
                    raise ValueError("Transformer block layers must be positive")
                heads = int(params.get("num_heads", 8))
                key_dimension = int(params.get("key_dim", 64))
                hidden_dimension = query_dimension * int(params.get("ffn_multiplier", 4))
                pre_norm = bool(params.get("pre_norm", True))
                for layer_index in range(layer_count):
                    prefix = f"{name}_layer{layer_index}"
                    attention_specs = [("self", query_dimension)]
                    if definition == "transformer.decoder_block":
                        attention_specs.append(("cross", context_dimension))
                    for attention_kind, attention_context_dimension in attention_specs:
                        projection_shapes = {
                            "query": (query_dimension, heads * key_dimension),
                            "key": (attention_context_dimension, heads * key_dimension),
                            "value": (attention_context_dimension, heads * key_dimension),
                            "output": (heads * key_dimension, query_dimension),
                        }
                        for projection, (
                            input_dimension,
                            output_width,
                        ) in projection_shapes.items():
                            lines.append(
                                f"        self.{prefix}_{attention_kind}_{projection}_kernel = tf.Variable(_glorot_uniform([{input_dimension}, {output_width}]), name={prefix + '_' + attention_kind + '_' + projection + '_kernel'!r})"
                            )
                            lines.append(
                                f"        self.{prefix}_{attention_kind}_{projection}_bias = tf.Variable(tf.zeros([{output_width}], tf.float32), name={prefix + '_' + attention_kind + '_' + projection + '_bias'!r})"
                            )
                    lines.extend(
                        [
                            f"        self.{prefix}_expand_kernel = tf.Variable(_glorot_uniform([{query_dimension}, {hidden_dimension}]), name={prefix + '_expand_kernel'!r})",
                            f"        self.{prefix}_expand_bias = tf.Variable(tf.zeros([{hidden_dimension}], tf.float32), name={prefix + '_expand_bias'!r})",
                            f"        self.{prefix}_project_kernel = tf.Variable(_glorot_uniform([{hidden_dimension}, {query_dimension}]), name={prefix + '_project_kernel'!r})",
                            f"        self.{prefix}_project_bias = tf.Variable(tf.zeros([{query_dimension}], tf.float32), name={prefix + '_project_bias'!r})",
                        ]
                    )
                    norm_names = (
                        ["self_norm", "cross_norm", "ffn_norm"]
                        if definition == "transformer.decoder_block" and pre_norm
                        else ["self_norm", "cross_norm", "output_norm"]
                        if definition == "transformer.decoder_block"
                        else ["attention_norm", "ffn_norm"]
                        if pre_norm
                        else ["attention_norm", "output_norm"]
                    )
                    for norm_name in norm_names:
                        lines.extend(
                            [
                                f"        self.{prefix}_{norm_name}_gamma = tf.Variable(tf.ones([{query_dimension}], tf.float32), name={prefix + '_' + norm_name + '_gamma'!r})",
                                f"        self.{prefix}_{norm_name}_beta = tf.Variable(tf.zeros([{query_dimension}], tf.float32), name={prefix + '_' + norm_name + '_beta'!r})",
                            ]
                        )
            elif definition == "transformer.feed_forward":
                if source_spec is None or source_spec.rank != 3:
                    raise ValueError(
                        f"TensorFlow feed-forward node {node.id} requires a rank-3 input"
                    )
                if float(params.get("dropout", 0.0)) != 0.0:
                    raise ValueError(
                        "Native TensorFlow feed-forward export supports dropout=0 only"
                    )
                input_dimension = self._static_dimension(source_spec, -1)
                if input_dimension is None:
                    raise ValueError(
                        f"TensorFlow feed-forward node {node.id} requires a known embedding dimension"
                    )
                hidden_dimension = input_dimension * int(params.get("ffn_multiplier", 4))
                lines.extend(
                    [
                        f"        self.{name}_expand_kernel = tf.Variable(_glorot_uniform([{input_dimension}, {hidden_dimension}]), name={name + '_expand_kernel'!r})",
                        f"        self.{name}_expand_bias = tf.Variable(tf.zeros([{hidden_dimension}], tf.float32), name={name + '_expand_bias'!r})",
                        f"        self.{name}_project_kernel = tf.Variable(_glorot_uniform([{hidden_dimension}, {input_dimension}]), name={name + '_project_kernel'!r})",
                        f"        self.{name}_project_bias = tf.Variable(tf.zeros([{input_dimension}], tf.float32), name={name + '_project_bias'!r})",
                    ]
                )
            elif definition in {"attention.multi_head", "attention.self", "attention.cross"}:
                if int(params.get("layers", 1)) != 1:
                    raise ValueError("Native TensorFlow attention supports layers=1 only")
                query_spec = source_spec
                context_spec = source_spec
                for binding in item.input_bindings:
                    binding_spec = summaries.get(binding.source_node_id)
                    if binding.target_port_id == "query":
                        query_spec = binding_spec
                    elif binding.target_port_id == "context":
                        context_spec = binding_spec
                if (
                    query_spec is None
                    or context_spec is None
                    or query_spec.rank != 3
                    or context_spec.rank != 3
                ):
                    raise ValueError(
                        f"TensorFlow attention node {node.id} requires rank-3 query and context inputs"
                    )
                query_dimension = self._static_dimension(query_spec, -1)
                context_dimension = self._static_dimension(context_spec, -1)
                if query_dimension is None or context_dimension is None:
                    raise ValueError(
                        f"TensorFlow attention node {node.id} requires known embedding dimensions"
                    )
                heads = int(params.get("num_heads", 8))
                key_dimension = int(params.get("key_dim", 64))
                value_dimension = int(params.get("value_dim", key_dimension) or key_dimension)
                raw_output_shape = params.get("output_shape")
                if raw_output_shape is None:
                    output_shape = None
                    output_dimension = query_dimension
                elif isinstance(raw_output_shape, int) and not isinstance(raw_output_shape, bool):
                    output_shape = (int(raw_output_shape),)
                    output_dimension = int(raw_output_shape)
                elif isinstance(raw_output_shape, list) and raw_output_shape:
                    output_shape = tuple(int(value) for value in cast(list[Any], raw_output_shape))
                    output_dimension = 1
                    for value in output_shape:
                        output_dimension *= value
                else:
                    raise ValueError(
                        f"TensorFlow attention node {node.id} has an invalid output_shape"
                    )
                projection_shapes = {
                    "query": (query_dimension, heads * key_dimension),
                    "key": (context_dimension, heads * key_dimension),
                    "value": (context_dimension, heads * value_dimension),
                    "output": (heads * value_dimension, output_dimension),
                }
                for projection, (input_dimension, output_width) in projection_shapes.items():
                    lines.append(
                        f"        self.{name}_{projection}_kernel = tf.Variable(_glorot_uniform([{input_dimension}, {output_width}]), name={name + '_' + projection + '_kernel'!r})"
                    )
                    lines.append(
                        f"        self.{name}_{projection}_bias = tf.Variable(tf.zeros([{output_width}], tf.float32), name={name + '_' + projection + '_bias'!r})"
                        if bool(params.get("use_bias", True))
                        else f"        self.{name}_{projection}_bias = None"
                    )
            elif definition in {"recurrent.lstm", "recurrent.gru"}:
                if source_spec is None or source_spec.rank != 3:
                    raise ValueError(f"TensorFlow recurrent node {node.id} requires a rank-3 input")
                input_size = self._static_dimension(source_spec, -1)
                if input_size is None:
                    raise ValueError(
                        f"TensorFlow recurrent node {node.id} requires a known feature dimension"
                    )
                if (
                    params.get("activation", "tanh") != "tanh"
                    or params.get("recurrent_activation", "sigmoid") != "sigmoid"
                ):
                    raise ValueError(
                        "Native TensorFlow recurrent export supports tanh/sigmoid only"
                    )
                units = int(params.get("units", 64))
                gate_count = 4 if definition == "recurrent.lstm" else 3
                lines.append(
                    f"        self.{name}_kernel = tf.Variable(_recurrent_kernel({input_size}, {units}, {gate_count}), name={name + '_kernel'!r})"
                )
                lines.append(
                    f"        self.{name}_bias = tf.Variable(_recurrent_bias({definition.removeprefix('recurrent.')!r}, {units}), name={name + '_bias'!r})"
                    if bool(params.get("use_bias", True))
                    else f"        self.{name}_bias = None"
                )

        jit_compile = bool(
            graph.model_configuration.native.tensorflow.compiler.parameters.get(
                "jit_compile", False
            )
        )
        lines.extend(
            [
                "",
                f"    @tf.function(jit_compile={jit_compile!r})",
                "    def __call__(self, inputs, return_intermediates=False):",
            ]
        )
        variables: dict[str, str] = {}
        port_variables: dict[tuple[str, str], str] = {}
        emitter_registry = registry_for_backend("tensorflow")
        for item in ir.ordered_nodes:
            node = nodes[item.node_id]
            definition = item.definition_id
            name = item.variable_name
            params = node.parameters
            source_vars = [
                port_variables[(binding.source_node_id, binding.source_port_id)]
                for binding in item.input_bindings
            ]
            source = source_vars[0] if source_vars else ""
            source_by_port = {
                binding.target_port_id: port_variables[
                    (binding.source_node_id, binding.source_port_id)
                ]
                for binding in item.input_bindings
            }
            manifest = catalog.get(definition, node.definition_version)
            mapping = manifest.implementations.get("tensorflow")
            if mapping is not None and emitter_registry.has_authoritative(mapping.adapter):
                output_ports = [
                    port
                    for port in materialized_outputs(manifest, params)
                    if self._condition_matches(port.enabled_when, params)
                ]
                if not output_ports:
                    raise ValueError(
                        f"No enabled TensorFlow output port registered for {definition}"
                    )
                input_expressions = {
                    f"{binding.target_port_id}:{index}": port_variables[
                        (binding.source_node_id, binding.source_port_id)
                    ]
                    for index, binding in enumerate(item.input_bindings)
                }
                emission = emitter_registry.resolve(mapping.adapter)(
                    NodeEmitterContext(
                        graph=graph,
                        canonical_ir_node=item,
                        manifest=manifest,
                        implementation_mapping=mapping,
                        normalized_parameters=params,
                        input_expressions_by_target_port=input_expressions,
                        materialized_output_ports=tuple(output_ports),
                    )
                )
                lines.extend(f"        {statement}" for statement in emission.setup_statements)
                expressions: list[str] = []
                for port in output_ports:
                    expression = emission.output_expressions.get(port.id)
                    if expression is None:
                        raise ValueError(
                            f"TensorFlow adapter {mapping.adapter} emitted an incomplete output set"
                        )
                    expressions.append(expression)
                if len(expressions) == 1:
                    lines.append(f"        {name} = {expressions[0]}")
                else:
                    lines.append(f"        {name} = ({', '.join(expressions)},)")
            elif manifest.operation is not None:
                lines.append(
                    f"        {name} = {emit_operation_source(manifest, 'tensorflow', source_vars, params)}"
                )
            elif manifest.source_kind == "runtime_input":
                expression = "inputs" if len(ir.input_node_ids) == 1 else f"inputs[{node.id!r}]"
                lines.append(f"        {name} = {expression}")
            elif definition in {"input.constant", "input.parameter"}:
                lines.append(f"        {name} = self.{name}")
            elif definition == "math.index":
                expression = self._index_expression(params.get("expression", ":"))
                lines.append(f"        {name} = {expression.replace('x', source, 1)}")
            elif definition == "merge.average":
                lines.append(
                    f"        {name} = tf.add_n([{', '.join(source_vars)}]) / {len(source_vars)!r}"
                )
            elif definition == "merge.split":
                lines.append(
                    f"        {name} = tf.split({source}, num_or_size_splits={int(params.get('sections', 2))!r}, axis={int(params.get('axis', -1))!r})"
                )
            elif definition == "output.detection":
                lines.append(f"        {name} = ({', '.join(source_vars)})")
            elif definition == "layer.dense":
                lines.append(f"        {name} = tf.matmul({source}, self.{name}_kernel)")
                lines.append(
                    f"        if self.{name}_bias is not None: {name} = {name} + self.{name}_bias"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition == "layer.activation":
                lines.append(
                    f"        {name} = _activation({source}, {str(params.get('activation', 'relu'))!r})"
                )
            elif definition == "layer.dropout":
                lines.append(f"        {name} = {source}")
            elif definition == "layer.flatten":
                lines.append(f"        {name} = tf.reshape({source}, [tf.shape({source})[0], -1])")
            elif definition == "layer.prelu":
                alpha_shape = [
                    1,
                    *[
                        int(value)
                        for value in cast(list[Any], summaries[item.input_node_ids[0]].shape[1:])
                    ],
                ]
                shared_axes = params.get("shared_axes")
                if isinstance(shared_axes, list):
                    for shared_axis in cast(list[Any], shared_axes):
                        alpha_shape[int(shared_axis)] = 1
                alpha = f"tf.reshape(self.{name}_alpha, {alpha_shape!r})"
                lines.append(
                    f"        {name} = tf.where({source} >= 0, {source}, {source} * {alpha})"
                )
            elif definition == "layer.rms_norm":
                lines.append(
                    f"        {name} = {source} / tf.sqrt(tf.reduce_mean(tf.square({source}), axis=self.{name}_axis, keepdims=True) + self.{name}_epsilon)"
                )
                lines.append(
                    f"        {name} = {name} * tf.reshape(self.{name}_scale, self.{name}_broadcast)"
                )
            elif definition == "layer.unit_norm":
                lines.append(
                    f"        {name} = tf.math.l2_normalize({source}, axis=self.{name}_axis)"
                )
            elif definition == "layer.group_norm":
                lines.append(
                    f"        {name}_current = tf.transpose({source}, self.{name}_permutation)"
                )
                lines.append(
                    f"        {name}_grouped = tf.reshape({name}_current, tf.concat([tf.shape({name}_current)[:-1], [self.{name}_groups, tf.shape({name}_current)[-1] // self.{name}_groups]], axis=0))"
                )
                lines.append(
                    f"        {name}_mean, {name}_variance = tf.nn.moments({name}_grouped, axes=self.{name}_reduction_axes, keepdims=True)"
                )
                lines.append(
                    f"        {name}_current = tf.reshape(({name}_grouped - {name}_mean) / tf.sqrt({name}_variance + self.{name}_epsilon), tf.shape({name}_current))"
                )
                lines.append(
                    f"        if self.{name}_gamma is not None: {name}_current = {name}_current * tf.reshape(self.{name}_gamma, self.{name}_broadcast)"
                )
                lines.append(
                    f"        if self.{name}_beta is not None: {name}_current = {name}_current + tf.reshape(self.{name}_beta, self.{name}_broadcast)"
                )
                lines.append(f"        {name} = tf.transpose({name}_current, self.{name}_inverse)")
            elif definition == "layer.reshape":
                target_shape = [int(value) for value in params.get("target_shape", [-1])]
                lines.append(
                    f"        {name} = tf.reshape({source}, [tf.shape({source})[0]] + {target_shape!r})"
                )
            elif definition == "layer.permute":
                axes = [int(value) for value in params.get("axes", [2, 1])]
                lines.append(f"        {name} = tf.transpose({source}, [0] + {axes!r})")
            elif definition == "layer.repeat":
                repeats = int(params.get("repeats", 2))
                axis = int(params.get("axis", 1))
                if axis == 1:
                    lines.append(
                        f"        {name} = tf.repeat(tf.expand_dims({source}, axis=1), {repeats!r}, axis=1)"
                    )
                else:
                    lines.append(
                        f"        {name} = tf.repeat({source}, {repeats!r}, axis={axis!r})"
                    )
            elif definition == "layer.embedding":
                lines.append(
                    f"        {name} = tf.gather(self.{name}_table, tf.cast({source}, tf.int32))"
                )
            elif definition == "layer.batch_norm":
                rank = summaries[item.input_node_ids[0]].rank
                axis = self._axis(params.get("axis", -1), rank)
                channels = self._static_dimension(summaries[item.input_node_ids[0]], axis)
                assert channels is not None
                broadcast = [1] * rank
                broadcast[axis] = channels
                lines.append(
                    f"        {name} = ({source} - tf.reshape(self.{name}_moving_mean, {broadcast!r})) / tf.sqrt(tf.reshape(self.{name}_moving_variance, {broadcast!r}) + self.{name}_epsilon)"
                )
                lines.append(
                    f"        if self.{name}_gamma is not None: {name} = {name} * tf.reshape(self.{name}_gamma, {broadcast!r})"
                )
                lines.append(
                    f"        if self.{name}_beta is not None: {name} = {name} + tf.reshape(self.{name}_beta, {broadcast!r})"
                )
            elif definition == "layer.layer_norm":
                lines.append(
                    f"        {name}_centered = {source} - tf.reduce_mean({source}, axis=self.{name}_axes, keepdims=True)"
                )
                # tf.nn.moments would let the graph optimizer fuse this into a CPU kernel
                # that only accepts a one-dimensional scale.
                lines.append(
                    f"        {name} = {name}_centered / tf.sqrt(tf.reduce_mean(tf.square({name}_centered), axis=self.{name}_axes, keepdims=True) + self.{name}_epsilon)"
                )
                lines.append(
                    f"        if self.{name}_gamma is not None: {name} = {name} * tf.reshape(self.{name}_gamma, self.{name}_broadcast)"
                )
                lines.append(
                    f"        if self.{name}_beta is not None: {name} = {name} + tf.reshape(self.{name}_beta, self.{name}_broadcast)"
                )
            elif definition == "conv.conv1d":
                kernel_size = int(params.get("kernel_size", [3])[0])
                strides = int(params.get("strides", [1])[0])
                dilation = int(params.get("dilation_rate", [1])[0])
                padding = str(params.get("padding", "same"))
                data_format = str(params.get("data_format", "channels_last"))
                groups = int(params.get("groups", 1))
                lines.append(
                    f"        {name} = _conv1d({source}, self.{name}_kernel, self.{name}_bias, {strides!r}, {dilation!r}, {padding!r}, {data_format!r}, {groups!r})"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition == "conv.conv2d":
                kernel_size = self._spatial_tuple(params, "kernel_size", [3, 3])
                strides = self._spatial_tuple(params, "strides", [1, 1])
                dilation = self._spatial_tuple(params, "dilation_rate", [1, 1])
                padding = str(params.get("padding", "same"))
                data_format = str(params.get("data_format", "channels_last"))
                lines.append(
                    f"        {name} = _conv2d({source}, self.{name}_kernel, self.{name}_bias, {strides!r}, {dilation!r}, {padding!r}, {data_format!r})"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition == "conv.conv3d":
                strides = self._spatial_values(params, "strides", 3, [1, 1, 1])
                dilation = self._spatial_values(params, "dilation_rate", 3, [1, 1, 1])
                padding = str(params.get("padding", "same"))
                data_format = str(params.get("data_format", "channels_last"))
                groups = int(params.get("groups", 1))
                lines.append(
                    f"        {name} = _conv3d({source}, self.{name}_kernel, self.{name}_bias, {strides!r}, {dilation!r}, {padding!r}, {data_format!r}, {groups!r})"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition == "conv.depthwise":
                dimensions = int(params.get("dimensions", 2))
                strides = self._spatial_values(params, "strides", dimensions, [1] * dimensions)
                dilation = self._spatial_values(
                    params, "dilation_rate", dimensions, [1] * dimensions
                )
                padding = str(params.get("padding", "same"))
                data_format = str(params.get("data_format", "channels_last"))
                lines.append(
                    f"        {name} = _depthwise({source}, self.{name}_depthwise_kernel, self.{name}_bias, {strides!r}, {dilation!r}, {padding!r}, {data_format!r}, {dimensions!r})"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition == "conv.separable":
                dimensions = int(params.get("dimensions", 2))
                strides = self._spatial_values(params, "strides", dimensions, [1] * dimensions)
                dilation = self._spatial_values(
                    params, "dilation_rate", dimensions, [1] * dimensions
                )
                padding = str(params.get("padding", "same"))
                data_format = str(params.get("data_format", "channels_last"))
                lines.append(
                    f"        {name} = _separable({source}, self.{name}_depthwise_kernel, self.{name}_pointwise_kernel, self.{name}_bias, {strides!r}, {dilation!r}, {padding!r}, {data_format!r}, {dimensions!r})"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition == "conv.transposed":
                dimensions = int(params.get("dimensions", 2))
                spatial = self._transposed_values(params, dimensions)
                strides = tuple(values["stride"] for values in spatial)
                dilation = tuple(values["dilation"] for values in spatial)
                crops = tuple(transposed_crop(**values) for values in spatial)
                data_format = str(params.get("data_format", "channels_last"))
                filters = int(params.get("filters", 32))
                lines.append(
                    f"        {name} = _transposed({source}, self.{name}_kernel, self.{name}_bias, {filters!r}, {strides!r}, {dilation!r}, {crops!r}, {data_format!r}, {dimensions!r})"
                )
                activation = str(params.get("activation", "linear"))
                if activation != "linear":
                    lines.append(f"        {name} = _activation({name}, {activation!r})")
            elif definition in {
                "conv.max_pool1d",
                "conv.max_pool2d",
                "conv.max_pool3d",
                "conv.average_pool1d",
                "conv.average_pool2d",
                "conv.average_pool3d",
            }:
                dimensions = int(definition[-2])
                pool_size = self._spatial_values(params, "pool_size", dimensions, [2] * dimensions)
                strides_value = params.get("strides")
                strides = (
                    pool_size
                    if strides_value is None
                    else self._spatial_values(params, "strides", dimensions, list(pool_size))
                )
                padding = str(params.get("padding", "valid"))
                data_format = str(params.get("data_format", "channels_last"))
                mode = "max" if definition.startswith("conv.max") else "avg"
                lines.append(
                    f"        {name} = _pool_nd({source}, {pool_size!r}, {strides!r}, {padding!r}, {data_format!r}, {mode!r})"
                )
            elif definition in {
                "conv.global_pool1d",
                "conv.global_pool2d",
                "conv.global_pool3d",
            }:
                dimensions = int(definition[-2])
                mode = str(params.get("mode", "average"))
                data_format = str(params.get("data_format", "channels_last"))
                keepdims = bool(params.get("keepdims", False))
                lines.append(
                    f"        {name} = _global_pool_nd({source}, {dimensions!r}, {data_format!r}, {mode!r}, {keepdims!r})"
                )
            elif definition == "conv.upsampling":
                dimensions = int(params.get("dimensions", 2))
                size = self._spatial_values(params, "size", dimensions, [2] * dimensions)
                data_format = str(params.get("data_format", "channels_last"))
                interpolation = str(params.get("interpolation", "nearest"))
                lines.append(
                    f"        {name} = _upsample_nd({source}, {size!r}, {data_format!r}, {interpolation!r})"
                )
            elif definition == "conv.padding":
                dimensions = int(params.get("dimensions", 2))
                pairs = self._spatial_pairs(params, "padding", dimensions)
                data_format = str(params.get("data_format", "channels_last"))
                lines.append(f"        {name} = _pad_nd({source}, {pairs!r}, {data_format!r})")
            elif definition == "conv.cropping":
                dimensions = int(params.get("dimensions", 2))
                pairs = self._spatial_pairs(params, "cropping", dimensions)
                data_format = str(params.get("data_format", "channels_last"))
                rank = dimensions + 2
                spatial_indices = (
                    list(range(1, dimensions + 1))
                    if data_format == "channels_last"
                    else list(range(2, dimensions + 2))
                )
                slices = ["slice(None)"] * rank
                for index, (before, after) in zip(spatial_indices, pairs, strict=True):
                    slices[index] = f"slice({before}, {-after if after else 'None'})"
                lines.append(f"        {name} = {source}[({', '.join(slices)},)]")
            elif definition == "recurrent.simple_rnn":
                return_sequences = bool(params.get("return_sequences", False))
                return_state = bool(params.get("return_state", False))
                if return_state and return_sequences:
                    sequence_name = f"{name}_sequence"
                    lines.append(
                        f"        {sequence_name} = _simple_rnn({source}, self.{name}_kernel, self.{name}_bias, {int(params.get('units', 64))}, True)"
                    )
                    lines.append(f"        {name} = ({sequence_name}, {sequence_name}[:, -1, :])")
                else:
                    lines.append(
                        f"        {name} = _simple_rnn({source}, self.{name}_kernel, self.{name}_bias, {int(params.get('units', 64))}, {return_sequences!r})"
                    )
                    if return_state:
                        lines.append(f"        {name} = ({name}, {name})")
            elif definition == "recurrent.bidirectional":
                lines.append(
                    f"        {name} = _bidirectional({source}, {str(params.get('cell', 'lstm'))!r}, self.{name}_forward_kernel, self.{name}_forward_bias, self.{name}_backward_kernel, self.{name}_backward_bias, {int(params.get('units', 64))}, {str(params.get('merge_mode', 'concat'))!r}, {bool(params.get('return_sequences', False))!r})"
                )
            elif definition == "recurrent.stack":
                cell = str(params.get("cell", "lstm"))
                layers = int(params.get("layers", 2))
                current = source
                for layer_index in range(layers):
                    layer_name = f"{name}_layer{layer_index}"
                    layer_return_sequences = layer_index < layers - 1 or bool(
                        params.get("return_sequences", False)
                    )
                    lines.append(
                        f"        {layer_name} = _recurrent({current}, {cell!r}, self.{layer_name}_kernel, self.{layer_name}_bias, {int(params.get('units', 64))}, {layer_return_sequences!r})"
                    )
                    current = layer_name
                lines.append(f"        {name} = {current}")
            elif definition in {
                "transformer.encoder_block",
                "transformer.decoder_block",
                "transformer.stack",
            }:
                query = source_by_port.get("query", source)
                context = source_by_port.get("context", query)
                current = query
                layer_count = int(params.get("layers", 1))
                heads = int(params.get("num_heads", 8))
                key_dimension = int(params.get("key_dim", 64))
                activation = str(params.get("activation", "gelu"))
                pre_norm = bool(params.get("pre_norm", True))
                for layer_index in range(layer_count):
                    prefix = f"{name}_layer{layer_index}"
                    if definition in {"transformer.encoder_block", "transformer.stack"}:
                        attention_input = f"{prefix}_attention_input"
                        if pre_norm:
                            lines.append(
                                f"        {attention_input} = _layer_norm({current}, self.{prefix}_attention_norm_gamma, self.{prefix}_attention_norm_beta)"
                            )
                        else:
                            lines.append(f"        {attention_input} = {current}")
                        attention = f"{prefix}_attention"
                        lines.append(
                            f"        {attention} = _multi_head_attention({attention_input}, {attention_input}, self.{prefix}_self_query_kernel, self.{prefix}_self_query_bias, self.{prefix}_self_key_kernel, self.{prefix}_self_key_bias, self.{prefix}_self_value_kernel, self.{prefix}_self_value_bias, self.{prefix}_self_output_kernel, self.{prefix}_self_output_bias, {heads}, {key_dimension}, {key_dimension}, None)"
                        )
                        attention_residual = f"{prefix}_attention_residual"
                        lines.append(f"        {attention_residual} = {current} + {attention}")
                        ffn_input = f"{prefix}_ffn_input"
                        norm_name = "ffn_norm" if pre_norm else "attention_norm"
                        lines.append(
                            f"        {ffn_input} = _layer_norm({attention_residual}, self.{prefix}_{norm_name}_gamma, self.{prefix}_{norm_name}_beta)"
                        )
                        current_cross = attention_residual if pre_norm else ffn_input
                    else:
                        self_input = f"{prefix}_self_input"
                        if pre_norm:
                            lines.append(
                                f"        {self_input} = _layer_norm({current}, self.{prefix}_self_norm_gamma, self.{prefix}_self_norm_beta)"
                            )
                        else:
                            lines.append(f"        {self_input} = {current}")
                        self_attention = f"{prefix}_self_attention"
                        lines.append(
                            f"        {self_attention} = _multi_head_attention({self_input}, {self_input}, self.{prefix}_self_query_kernel, self.{prefix}_self_query_bias, self.{prefix}_self_key_kernel, self.{prefix}_self_key_bias, self.{prefix}_self_value_kernel, self.{prefix}_self_value_bias, self.{prefix}_self_output_kernel, self.{prefix}_self_output_bias, {heads}, {key_dimension}, {key_dimension}, None)"
                        )
                        self_residual = f"{prefix}_self_residual"
                        lines.append(f"        {self_residual} = {current} + {self_attention}")
                        current_self = f"{prefix}_current_self"
                        if pre_norm:
                            lines.append(f"        {current_self} = {self_residual}")
                        else:
                            lines.append(
                                f"        {current_self} = _layer_norm({self_residual}, self.{prefix}_self_norm_gamma, self.{prefix}_self_norm_beta)"
                            )
                        cross_input = f"{prefix}_cross_input"
                        if pre_norm:
                            lines.append(
                                f"        {cross_input} = _layer_norm({current_self}, self.{prefix}_cross_norm_gamma, self.{prefix}_cross_norm_beta)"
                            )
                        else:
                            lines.append(f"        {cross_input} = {current_self}")
                        cross_attention = f"{prefix}_cross_attention"
                        lines.append(
                            f"        {cross_attention} = _multi_head_attention({cross_input}, {context}, self.{prefix}_cross_query_kernel, self.{prefix}_cross_query_bias, self.{prefix}_cross_key_kernel, self.{prefix}_cross_key_bias, self.{prefix}_cross_value_kernel, self.{prefix}_cross_value_bias, self.{prefix}_cross_output_kernel, self.{prefix}_cross_output_bias, {heads}, {key_dimension}, {key_dimension}, None)"
                        )
                        cross_residual = f"{prefix}_cross_residual"
                        lines.append(
                            f"        {cross_residual} = {current_self} + {cross_attention}"
                        )
                        current_cross = f"{prefix}_current_cross"
                        if pre_norm:
                            lines.append(f"        {current_cross} = {cross_residual}")
                        else:
                            lines.append(
                                f"        {current_cross} = _layer_norm({cross_residual}, self.{prefix}_cross_norm_gamma, self.{prefix}_cross_norm_beta)"
                            )
                        ffn_input = f"{prefix}_ffn_input"
                        if pre_norm:
                            lines.append(
                                f"        {ffn_input} = _layer_norm({current_cross}, self.{prefix}_ffn_norm_gamma, self.{prefix}_ffn_norm_beta)"
                            )
                        else:
                            lines.append(f"        {ffn_input} = {current_cross}")
                    lines.append(
                        f"        {prefix}_feed_forward = tf.matmul({ffn_input}, self.{prefix}_expand_kernel) + self.{prefix}_expand_bias"
                    )
                    lines.append(
                        f"        {prefix}_feed_forward = _activation({prefix}_feed_forward, {activation!r})"
                    )
                    lines.append(
                        f"        {prefix}_feed_forward = tf.matmul({prefix}_feed_forward, self.{prefix}_project_kernel) + self.{prefix}_project_bias"
                    )
                    current = f"{prefix}_output"
                    lines.append(f"        {current} = {current_cross} + {prefix}_feed_forward")
                    if not pre_norm:
                        lines.append(
                            f"        {current} = _layer_norm({current}, self.{prefix}_output_norm_gamma, self.{prefix}_output_norm_beta)"
                        )
                lines.append(f"        {name} = {current}")
            elif definition in {"attention.multi_head", "attention.self", "attention.cross"}:
                if int(params.get("layers", 1)) != 1:
                    raise ValueError("Native TensorFlow attention supports layers=1 only")
                raw_output_shape = params.get("output_shape")
                if raw_output_shape is None:
                    output_shape = None
                elif isinstance(raw_output_shape, int) and not isinstance(raw_output_shape, bool):
                    output_shape = (int(raw_output_shape),)
                elif isinstance(raw_output_shape, list) and raw_output_shape:
                    output_shape = tuple(int(value) for value in cast(list[Any], raw_output_shape))
                else:
                    raise ValueError(
                        f"TensorFlow attention node {node.id} has an invalid output_shape"
                    )
                query = source_by_port.get("query", source)
                context = source_by_port.get("context", query)
                value_dimension = int(
                    params.get("value_dim", params.get("key_dim", 64)) or params.get("key_dim", 64)
                )
                lines.append(
                    f"        {name} = _multi_head_attention({query}, {context}, self.{name}_query_kernel, self.{name}_query_bias, self.{name}_key_kernel, self.{name}_key_bias, self.{name}_value_kernel, self.{name}_value_bias, self.{name}_output_kernel, self.{name}_output_bias, {int(params.get('num_heads', 8))}, {int(params.get('key_dim', 64))}, {value_dimension}, {output_shape!r})"
                )
            elif definition == "transformer.attention_mask":
                lines.append(f"        {name} = {source}")
            elif definition == "transformer.residual":
                lines.append(f"        {name} = tf.add_n([{', '.join(source_vars)}])")
            elif definition == "transformer.positional_encoding":
                if str(params.get("mode", "sinusoidal")) == "learned":
                    lines.append(f"        {name} = {source} + self.{name}_embedding[None, :, :]")
                else:
                    lines.append(f"        {name} = _sinusoidal_encoding({source})")
            elif definition == "transformer.feed_forward":
                activation = str(params.get("activation", "gelu"))
                lines.append(
                    f"        {name} = tf.matmul({source}, self.{name}_expand_kernel) + self.{name}_expand_bias"
                )
                lines.append(f"        {name} = _activation({name}, {activation!r})")
                lines.append(
                    f"        {name} = tf.matmul({name}, self.{name}_project_kernel) + self.{name}_project_bias"
                )
            elif definition == "recurrent.lstm":
                lines.append(
                    f"        {name} = _lstm({source}, self.{name}_kernel, self.{name}_bias, {int(params.get('units', 64))}, {bool(params.get('return_sequences', False))!r})"
                )
            elif definition == "recurrent.gru":
                lines.append(
                    f"        {name} = _gru({source}, self.{name}_kernel, self.{name}_bias, {int(params.get('units', 64))}, {bool(params.get('return_sequences', False))!r})"
                )
            elif definition in {"merge.add", "merge.residual", "merge.skip"}:
                lines.append(f"        {name} = tf.add_n([{', '.join(source_vars)}])")
            elif definition == "merge.concatenate":
                lines.append(
                    f"        {name} = tf.concat([{', '.join(source_vars)}], axis={int(params.get('axis', -1))!r})"
                )
            elif manifest.semantic_role == "output_adapter":
                lines.append(f"        {name} = {source}")
            else:
                raise ValueError(f"No native TensorFlow adapter registered for {definition}")
            output_ports = [
                port
                for port in materialized_outputs(manifest, params)
                if self._condition_matches(port.enabled_when, params)
            ]
            if len(output_ports) > 1:
                for index, port in enumerate(output_ports):
                    port_variables[(item.node_id, port.id)] = f"{name}[{index}]"
                variables[item.node_id] = f"{name}[0]"
            else:
                port_variables[(item.node_id, output_ports[0].id)] = name
                variables[item.node_id] = name
        outputs = [
            port_variables[(binding.node_id, binding.port_id)] for binding in ir.output_bindings
        ]
        result = outputs[0] if len(outputs) == 1 else "(" + ", ".join(outputs) + ")"
        trace_entries: list[str] = []
        for trace_item in ir.ordered_nodes:
            trace_manifest = catalog.get(
                trace_item.definition_id,
                nodes[trace_item.node_id].definition_version,
            )
            trace_ports = ", ".join(
                f"{port.id!r}: {port_variables[(trace_item.node_id, port.id)]}"
                for port in materialized_outputs(
                    trace_manifest,
                    nodes[trace_item.node_id].parameters,
                )
                if (trace_item.node_id, port.id) in port_variables
            )
            trace_entries.append(f"{trace_item.node_id!r}: {{'outputs': {{{trace_ports}}}}}")
        trace = "{" + ", ".join(trace_entries) + "}"
        lines.append(f"        if return_intermediates: return {result}, {trace}")
        lines.append(f"        return {result}")
        lines.extend(self._compilation_formula_lines())
        payload = self._compilation_payload(graph, catalog, compilation_catalog)
        native = graph.model_configuration.native.tensorflow
        optimizer_value = native.compilation.optimizer
        optimizer_option = next(
            (
                option
                for option in compilation_catalog.optimizers
                if option.id == optimizer_value.id
            ),
            None,
        )
        if optimizer_option is None:
            raise ValueError(
                f"No TensorFlow optimizer catalog option registered for {optimizer_value.id}"
            )
        optimizer_implementation = optimizer_option.implementations.get("tensorflow")
        if optimizer_implementation is None or not optimizer_implementation.supported:
            raise ValueError(
                f"No TensorFlow optimizer implementation registered for {optimizer_value.id}"
            )
        accepted_parameters = {parameter.id for parameter in optimizer_option.parameters}
        optimizer_parameters = {
            key: value
            for key, value in optimizer_value.parameters.items()
            if key in accepted_parameters
        }
        optimizer_arguments = ", ".join(
            f"{optimizer_implementation.parameter_mapping.get(key, key)}={value!r}"
            for key, value in optimizer_parameters.items()
        )
        lines.extend(
            [
                "",
                "",
                "def build_optimizer():",
                f"    return tf.optimizers.{optimizer_implementation.symbol}({optimizer_arguments})",
                "",
                "",
                "def configured_compilation() -> dict[str, object]:",
                "    return {",
                f"        'optimizer': {{'id': {optimizer_value.id!r}, 'parameters': {dict(optimizer_value.parameters)!r}}},",
                f"        'losses': {payload['losses']!r},",
                f"        'metrics': {payload['metrics']!r},",
                f"        'target_contracts': {payload['target_contracts']!r},",
                f"        'metric_target_contracts': {payload['metric_target_contracts']!r},",
                "    }",
                "",
                "",
                "def configured_losses() -> dict[str, object]:",
                f"    return {{output_id: functools.partial(_LOSS_ADAPTERS[loss_id], **parameters) for output_id, loss_id in {payload['loss_ids']!r}.items() for parameters in [{payload['loss_parameters']!r}.get(output_id, {{}})]}}",
                "",
                "",
                "def configured_metrics() -> dict[str, dict[str, object]]:",
                f"    return {{output_id: {{metric_id: functools.partial(_METRIC_ADAPTERS[metric_id], **parameters) for metric_id, parameters in zip(metric_ids, {payload['metric_parameters']!r}.get(output_id, []), strict=True)}} for output_id, metric_ids in {payload['metric_ids']!r}.items()}}",
                "",
                "",
                "def build_compilation(model: GeneratedModel) -> dict[str, object]:",
                "    del model",
                "    configuration = configured_compilation()",
                "    configuration['optimizer_runtime'] = build_optimizer()",
                "    configuration['loss_functions'] = configured_losses()",
                "    configuration['metric_functions'] = configured_metrics()",
                "    return configuration",
                "",
                "",
                "def build_model() -> GeneratedModel:",
                "    return GeneratedModel()",
                "",
            ]
        )
        return "\n".join(lines)
