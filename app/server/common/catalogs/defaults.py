# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

from common.catalogs.loader import NodeCatalog
from domain.graph import ModelGraph, NodeInstance
from domain.manifests import NodeManifest


###############################################################################
def _missing_defaults(node: NodeInstance, manifest: NodeManifest) -> dict[str, Any]:
    dimensions = node.parameters.get("dimensions")
    missing: dict[str, Any] = {}
    for parameter in manifest.parameters:
        default: Any = deepcopy(parameter.default)
        if default is None or parameter.id in node.parameters:
            continue
        # Catalog defaults of rank-generic spatial nodes are written for two dimensions.
        if isinstance(default, list) and default and isinstance(dimensions, int):
            default = [deepcopy(cast(list[Any], default)[0]) for _ in range(dimensions)]
        missing[parameter.id] = default
    return missing


###############################################################################
def graph_with_default_parameters(graph: ModelGraph, catalog: NodeCatalog) -> ModelGraph:
    """Fill omitted parameters from the catalog so every consumer reads the same values."""

    nodes: list[NodeInstance] = []
    for node in graph.nodes:
        manifest = catalog.get(node.definition_id, node.definition_version)
        missing = _missing_defaults(node, manifest)
        nodes.append(
            node.model_copy(update={"parameters": {**node.parameters, **missing}})
            if missing
            else node
        )
    return graph.model_copy(update={"nodes": nodes})
