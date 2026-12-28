# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.


from __future__ import annotations

import json
import re
from dataclasses import dataclass
from io import BytesIO
from typing import Any, cast
from zipfile import BadZipFile, ZipFile

from domain.enums import ExecutionBackend
from domain.graph import EdgeInstance, ModelGraph, NodeInstance, Position, ProjectCreate
from domain.imports import KerasArchitectureImportResponse
from services.project_service import ProjectService

MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
MAX_CONFIG_BYTES = 5 * 1024 * 1024
_ID_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")

SUPPORTED_LAYERS = {
    "InputLayer",
    "Dense",
    "Activation",
    "Dropout",
    "Flatten",
    "BatchNormalization",
    "LayerNormalization",
    "Embedding",
    "Conv2D",
    "MaxPooling2D",
    "LSTM",
    "GRU",
    "MultiHeadAttention",
    "Add",
    "Concatenate",
}


###############################################################################
class KerasArchitectureImportError(ValueError):
    # -------------------------------------------------------------------------
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


###############################################################################
@dataclass(frozen=True)
class ParsedKerasArchitecture:
    payload: ProjectCreate
    warnings: list[str]


###############################################################################
class KerasImportService:
    """Coordinates safe architecture parsing and canonical project creation."""

    # -------------------------------------------------------------------------
    def __init__(self, projects: ProjectService) -> None:
        self._projects = projects

    # -------------------------------------------------------------------------
    def import_architecture(
        self,
        payload: bytes,
        *,
        execution_backend: ExecutionBackend,
        name_override: str | None,
    ) -> KerasArchitectureImportResponse:
        parsed = parse_keras_architecture(
            payload,
            execution_backend=execution_backend,
            name_override=name_override,
        )
        project = self._projects.create(parsed.payload)
        return KerasArchitectureImportResponse(project=project, warnings=parsed.warnings)


###############################################################################
def parse_keras_architecture(
    payload: bytes,
    *,
    execution_backend: ExecutionBackend,
    name_override: str | None = None,
) -> ParsedKerasArchitecture:
    if not payload:
        raise KerasArchitectureImportError("empty_archive", "The uploaded Keras archive is empty")
    if len(payload) > MAX_ARCHIVE_BYTES:
        raise KerasArchitectureImportError(
            "archive_too_large", "The Keras archive exceeds the 50 MB import limit"
        )
    try:
        with ZipFile(BytesIO(payload)) as archive:
            names = set(archive.namelist())
            if "config.json" not in names:
                raise KerasArchitectureImportError(
                    "missing_config", "The .keras archive does not contain config.json"
                )
            config_info = archive.getinfo("config.json")
            if config_info.file_size > MAX_CONFIG_BYTES:
                raise KerasArchitectureImportError(
                    "config_too_large",
                    "The serialized Keras configuration exceeds the import limit",
                )
            raw_config = archive.read("config.json")
    except BadZipFile as exc:
        raise KerasArchitectureImportError(
            "invalid_archive", "The uploaded file is not a valid .keras ZIP archive"
        ) from exc
    try:
        document = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise KerasArchitectureImportError(
            "invalid_config", "The Keras configuration is not valid JSON"
        ) from exc
    graph, model_name, import_warnings = _graph_from_config(document)
    return ParsedKerasArchitecture(
        payload=ProjectCreate(
            name=name_override or model_name or "Imported Keras architecture",
            description="Architecture imported from a .keras archive. Learned weights are not imported.",
            execution_backend=execution_backend,
            keras_enabled=True,
            graph=graph,
        ),
        warnings=[
            "The editable graph contains architecture only; trained weights from the .keras archive were not imported.",
            f"The imported Keras architecture is associated with the selected {execution_backend.value} computational backend.",
            *import_warnings,
        ],
    )


###############################################################################
def _graph_from_config(document: Any) -> tuple[ModelGraph, str, list[str]]:
    document_object = _json_object(document)
    if document_object is None:
        raise KerasArchitectureImportError(
            "invalid_config", "Keras config.json must contain an object"
        )
    class_name = document_object.get("class_name")
    config = _json_object(document_object.get("config"))
    if class_name not in {"Functional", "Sequential"} or config is None:
        raise KerasArchitectureImportError(
            "unsupported_model_type",
            "Only Functional and Sequential Keras architectures can be imported",
        )
    raw_layers = config.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise KerasArchitectureImportError(
            "missing_layers", "The Keras architecture does not contain a layer list"
        )
    layers: list[Any] = cast(list[Any], raw_layers)
    layer_by_name: dict[str, dict[str, Any]] = {}
    for layer in layers:
        layer_object = _json_object(layer)
        if layer_object is None:
            raise KerasArchitectureImportError(
                "invalid_layer", "A serialized Keras layer is malformed"
            )
        layer_config = _json_object(layer_object.get("config"))
        if layer_config is None:
            raise KerasArchitectureImportError(
                "invalid_layer", "A serialized Keras layer is malformed"
            )
        layer_name = layer_config.get("name") or layer_object.get("name")
        if not isinstance(layer_name, str) or not layer_name:
            raise KerasArchitectureImportError(
                "invalid_layer_name", "Every imported Keras layer must have a name"
            )
        if layer_name in layer_by_name:
            raise KerasArchitectureImportError(
                "duplicate_layer_name", f"Keras layer name '{layer_name}' is duplicated"
            )
        if layer_object.get("class_name") not in SUPPORTED_LAYERS:
            raise KerasArchitectureImportError(
                "unsupported_layer",
                f"Keras layer '{layer_object.get('class_name')}' is not in the safe import allowlist",
            )
        layer_by_name[layer_name] = {**layer_object, "config": layer_config}

    node_ids = _unique_ids(layer_by_name)
    nodes: list[NodeInstance] = []
    edges: list[dict[str, str]] = []
    import_warnings: list[str] = []
    for index, (layer_name, layer) in enumerate(layer_by_name.items()):
        definition_id, parameters, layer_warnings = _map_layer(layer["class_name"], layer["config"])
        import_warnings.extend(f"{layer_name}: {warning}" for warning in layer_warnings)
        node_id = node_ids[layer_name]
        nodes.append(
            NodeInstance(
                id=node_id,
                definition_id=definition_id,
                label=layer_name,
                position=Position(x=float(index * 280), y=80.0),
                parameters=parameters,
            )
        )
        inbound_names = _inbound_names(layer.get("inbound_nodes", []))
        if class_name == "Sequential" and not inbound_names and index > 0:
            inbound_names = [list(layer_by_name)[index - 1]]
        for inbound_name in inbound_names:
            if inbound_name not in node_ids:
                raise KerasArchitectureImportError(
                    "unknown_connection",
                    f"Keras layer '{layer_name}' references unknown layer '{inbound_name}'",
                )
            target_port_id = (
                "inputs" if definition_id in {"math.add", "math.concatenate"} else "input"
            )
            if definition_id == "attention.multi_head":
                target_port_id = (
                    "query"
                    if not any(edge["target_node_id"] == node_id for edge in edges)
                    else "context"
                )
            edges.append(
                {
                    "id": f"edge-{len(edges) + 1}",
                    "source_node_id": node_ids[inbound_name],
                    "source_port_id": "output",
                    "target_node_id": node_id,
                    "target_port_id": target_port_id,
                }
            )

    output_names = _model_output_names(config, class_name, list(layer_by_name))
    for output_index, output_name in enumerate(output_names):
        if output_name not in node_ids:
            raise KerasArchitectureImportError(
                "unknown_output", f"Keras output references unknown layer '{output_name}'"
            )
        source = layer_by_name[output_name]
        output_id = _unique_id(
            f"{node_ids[output_name]}_output", set(node_ids.values()) | {item.id for item in nodes}
        )
        definition_id = (
            "output.classification"
            if source["config"].get("activation") in {"softmax", "sigmoid"}
            else "output.regression"
        )
        nodes.append(
            NodeInstance(
                id=output_id,
                definition_id=definition_id,
                label=f"{output_name} output",
                position=Position(x=float((len(layer_by_name) + output_index) * 280), y=80.0),
                parameters={},
            )
        )
        edges.append(
            {
                "id": f"edge-{len(edges) + 1}",
                "source_node_id": node_ids[output_name],
                "source_port_id": "output",
                "target_node_id": output_id,
                "target_port_id": "input",
            }
        )
    return (
        ModelGraph(nodes=nodes, edges=[EdgeInstance(**edge) for edge in edges]),
        str(config.get("name") or "Imported Keras architecture"),
        import_warnings,
    )


###############################################################################
def _map_layer(class_name: str, config: dict[str, Any]) -> tuple[str, dict[str, Any], list[str]]:
    if class_name == "InputLayer":
        shape_key = next(
            (
                key
                for key in ("batch_shape", "batch_input_shape", "input_shape")
                if config.get(key) is not None
            ),
            None,
        )
        raw_shape = config.get(shape_key) if shape_key is not None else None
        shape = _shape(raw_shape)
        if not shape:
            raise KerasArchitectureImportError(
                "missing_input_shape", "An InputLayer must declare a deterministic feature shape"
            )
        warnings: list[str] = []
        if shape_key in {"batch_shape", "batch_input_shape"}:
            batch_dimension = shape[0]
            shape = shape[1:]
            if batch_dimension is not None:
                warnings.append(
                    f"Fixed batch dimension {batch_dimension} was discarded because batch is runtime-only."
                )
        if not shape:
            raise KerasArchitectureImportError(
                "missing_input_shape",
                "An InputLayer must declare at least one feature dimension in its shape",
            )
        definition_id = (
            "input.image"
            if len(shape) >= 3
            else "input.sequence"
            if len(shape) == 2
            else "input.tensor"
        )
        return (
            definition_id,
            {"shape": shape, "dtype": str(config.get("dtype") or "float32")},
            warnings,
        )
    recurrent_keys = (
        "units",
        "activation",
        "recurrent_activation",
        "use_bias",
        "dropout",
        "recurrent_dropout",
        "return_sequences",
        "return_state",
        "go_backwards",
    )
    mappings: dict[str, tuple[str, tuple[str, ...]]] = {
        "Dense": ("layer.dense", ("units", "activation", "use_bias")),
        "Activation": ("layer.activation", ("activation",)),
        "Dropout": ("layer.dropout", ("rate",)),
        "Flatten": ("layer.flatten", ("data_format",)),
        "BatchNormalization": (
            "layer.batch_norm",
            ("axis", "momentum", "epsilon", "center", "scale"),
        ),
        "LayerNormalization": ("layer.layer_norm", ("axis", "epsilon", "center", "scale")),
        "Embedding": ("layer.embedding", ("input_dim", "output_dim", "mask_zero")),
        "Conv2D": (
            "conv.conv2d",
            (
                "filters",
                "kernel_size",
                "strides",
                "padding",
                "data_format",
                "dilation_rate",
                "groups",
                "activation",
                "use_bias",
            ),
        ),
        "MaxPooling2D": ("conv.max_pool2d", ("pool_size", "strides", "padding", "data_format")),
        "LSTM": ("recurrent.lstm", (*recurrent_keys, "unit_forget_bias")),
        "GRU": ("recurrent.gru", (*recurrent_keys, "reset_after")),
        "MultiHeadAttention": (
            "attention.multi_head",
            ("num_heads", "key_dim", "value_dim", "dropout", "use_bias"),
        ),
        "Add": ("math.add", ()),
        "Concatenate": ("math.concatenate", ("axis",)),
    }
    definition_id, keys = mappings[class_name]
    parameters: dict[str, Any] = {}
    for key in keys:
        if key not in config:
            continue
        value = config[key]
        if isinstance(value, (str, int, float, bool)) or value is None or _is_scalar_list(value):
            target_key = {"input_dim": "vocabulary_size", "output_dim": "embedding_dim"}.get(
                key, key
            )
            parameters[target_key] = value
        else:
            raise KerasArchitectureImportError(
                "unsupported_parameter",
                f"Keras layer parameter '{class_name}.{key}' is not a safe scalar value",
            )
    ignored = sorted(
        key
        for key, value in config.items()
        if key.endswith(("_regularizer", "_constraint")) and value is not None
    )
    warnings = [f"{key} was not imported; set it on the node." for key in ignored]
    return definition_id, parameters, warnings


###############################################################################
def _shape(value: Any) -> list[int | None] | None:
    if not _is_scalar_list(value) or not value:
        return None
    shape: list[int | None] = []
    for item in value:
        if item is None:
            shape.append(None)
        elif isinstance(item, int) and not isinstance(item, bool) and item > 0:
            shape.append(item)
        else:
            raise KerasArchitectureImportError(
                "unsupported_shape", "Keras input shapes must contain positive integers or null"
            )
    return shape


###############################################################################
def _is_scalar_list(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    items: list[Any] = cast(list[Any], value)
    return all(item is None or isinstance(item, (str, int, float, bool)) for item in items)


###############################################################################
def _unique_ids(layers: dict[str, dict[str, Any]]) -> dict[str, str]:
    used: set[str] = set()
    result: dict[str, str] = {}
    for name in layers:
        result[name] = _unique_id(name, used)
        used.add(result[name])
    return result


###############################################################################
def _unique_id(value: str, used: set[str]) -> str:
    candidate = _ID_PATTERN.sub("_", value).strip("_.-") or "node"
    if not candidate[0].isalpha():
        candidate = f"node_{candidate}"
    base = candidate[:116]
    candidate = base
    suffix = 2
    while candidate in used:
        candidate = f"{base[: max(1, 120 - len(str(suffix)) - 1)]}_{suffix}"
        suffix += 1
    return candidate


###############################################################################
def _visit_inbound_names(item: Any, names: list[str]) -> None:
    item_object = _json_object(item)
    if item_object is not None:
        config = _json_object(item_object.get("config"))
        history = config.get("keras_history") if config is not None else None
        if isinstance(history, list) and history and isinstance(history[0], str):
            names.append(history[0])
            return
        for child in item_object.values():
            _visit_inbound_names(child, names)
    elif isinstance(item, list):
        items: list[Any] = cast(list[Any], item)
        if items and isinstance(items[0], str) and len(items) >= 3:
            names.append(items[0])
            return
        for child in items:
            _visit_inbound_names(child, names)


###############################################################################
def _json_object(value: Any) -> dict[str, Any] | None:
    """Validate an untrusted JSON object before accessing its string-keyed fields."""
    if not isinstance(value, dict):
        return None
    return cast(dict[str, Any], value)


###############################################################################
def _inbound_names(value: Any) -> list[str]:
    names: list[str] = []
    _visit_inbound_names(value, names)
    return list(dict.fromkeys(names))


###############################################################################
def _model_output_names(
    config: dict[str, Any], class_name: str, layer_names: list[str]
) -> list[str]:
    raw = config.get("output_layers")
    names = _inbound_names(raw) if raw is not None else []
    if names:
        return names
    if class_name == "Sequential" and layer_names:
        return [layer_names[-1]]
    return [layer_names[-1]]
