# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import logging
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from domain.graph import (
    GRAPH_SCHEMA_VERSION,
    EdgeInstance,
    ExportSettings,
    ModelConfiguration,
    ModelGraph,
    NodeInstance,
    OutputBinding,
    Position,
)
from repositories.models import (
    ProjectEdgeRecord,
    ProjectGraphSettingsRecord,
    ProjectNodeRecord,
)

LOGGER = logging.getLogger(__name__)


###############################################################################
class GraphRepository:
    # -------------------------------------------------------------------------
    def __init__(self, session: Session) -> None:
        self._session = session

    # -------------------------------------------------------------------------
    def load(self, project_id: UUID) -> ModelGraph | None:
        return self.load_many([project_id]).get(project_id)

    # -------------------------------------------------------------------------
    def load_many(self, project_ids: Sequence[UUID]) -> dict[UUID, ModelGraph]:
        """Load the graphs that can be read, leaving out damaged or unsupported records."""

        if not project_ids:
            return {}
        try:
            return self._load_many(project_ids)
        except (TypeError, ValueError):
            if len(project_ids) > 1:
                # Load one by one so a single damaged record does not hide the others.
                return {
                    key: graph
                    for project_id in project_ids
                    for key, graph in self.load_many([project_id]).items()
                }
            LOGGER.warning(
                "Stored graph of project %s cannot be read", project_ids[0], exc_info=True
            )
            return {}

    # -------------------------------------------------------------------------
    def _load_many(self, project_ids: Sequence[UUID]) -> dict[UUID, ModelGraph]:
        keys = [str(project_id) for project_id in project_ids]
        settings_by_project = {
            item.project_id: item
            for item in self._session.scalars(
                select(ProjectGraphSettingsRecord).where(
                    ProjectGraphSettingsRecord.project_id.in_(keys)
                )
            ).all()
        }
        nodes_by_project: dict[str, list[ProjectNodeRecord]] = {}
        for node in self._session.scalars(
            select(ProjectNodeRecord)
            .where(ProjectNodeRecord.project_id.in_(keys))
            .order_by(ProjectNodeRecord.project_id, ProjectNodeRecord.ordinal)
        ).all():
            nodes_by_project.setdefault(node.project_id, []).append(node)
        edges_by_project: dict[str, list[ProjectEdgeRecord]] = {}
        for edge in self._session.scalars(
            select(ProjectEdgeRecord)
            .where(ProjectEdgeRecord.project_id.in_(keys))
            .order_by(ProjectEdgeRecord.project_id, ProjectEdgeRecord.ordinal)
        ).all():
            edges_by_project.setdefault(edge.project_id, []).append(edge)

        graphs: dict[UUID, ModelGraph] = {}
        for project_id in project_ids:
            project_key = str(project_id)
            settings = settings_by_project.get(project_key)
            if settings is None:
                continue
            graphs[project_id] = self._materialize_graph(
                settings,
                nodes_by_project.get(project_key, []),
                edges_by_project.get(project_key, []),
            )
        return graphs

    # -------------------------------------------------------------------------
    @staticmethod
    def _materialize_graph(
        settings: ProjectGraphSettingsRecord,
        nodes: Sequence[ProjectNodeRecord],
        edges: Sequence[ProjectEdgeRecord],
    ) -> ModelGraph:
        return ModelGraph(
            schema_version=GRAPH_SCHEMA_VERSION,
            nodes=[
                NodeInstance(
                    id=node.node_id,
                    definition_id=node.definition_id,
                    definition_version=node.definition_version,
                    label=node.label,
                    position=Position(x=node.position_x, y=node.position_y),
                    parameters=node.parameters_json,
                    locked=node.locked,
                )
                for node in nodes
            ],
            edges=[
                EdgeInstance(
                    id=edge.edge_id,
                    source_node_id=edge.source_node_id,
                    source_port_id=edge.source_port_id,
                    target_node_id=edge.target_node_id,
                    target_port_id=edge.target_port_id,
                )
                for edge in edges
            ],
            output_bindings=[
                OutputBinding.model_validate(item) for item in settings.output_bindings_json
            ],
            model_configuration=ModelConfiguration.model_validate(
                settings.model_configuration_json
            ),
            export_settings=ExportSettings(
                include_comments=settings.include_comments,
                include_shape_assertions=settings.include_shape_assertions,
                preferred_binary_format=settings.preferred_binary_format,
            ),
            future_training_configuration=settings.future_training_configuration_json,
        )

    # -------------------------------------------------------------------------
    def replace(self, project_id: UUID, graph: ModelGraph) -> None:
        project_key = str(project_id)
        self._session.execute(
            delete(ProjectEdgeRecord).where(ProjectEdgeRecord.project_id == project_key)
        )
        self._session.execute(
            delete(ProjectNodeRecord).where(ProjectNodeRecord.project_id == project_key)
        )
        self._session.execute(
            delete(ProjectGraphSettingsRecord).where(
                ProjectGraphSettingsRecord.project_id == project_key
            )
        )
        self._session.add(
            ProjectGraphSettingsRecord(
                project_id=project_key,
                output_bindings_json=[
                    binding.model_dump(mode="json") for binding in graph.output_bindings
                ],
                model_configuration_json=graph.model_configuration.model_dump(mode="json"),
                include_comments=graph.export_settings.include_comments,
                include_shape_assertions=graph.export_settings.include_shape_assertions,
                preferred_binary_format=graph.export_settings.preferred_binary_format,
                future_training_configuration_json=graph.future_training_configuration,
            )
        )
        self._session.add_all(
            [
                ProjectNodeRecord(
                    project_id=project_key,
                    node_id=node.id,
                    ordinal=ordinal,
                    definition_id=node.definition_id,
                    definition_version=node.definition_version,
                    label=node.label,
                    position_x=node.position.x,
                    position_y=node.position.y,
                    parameters_json=dict(node.parameters),
                    locked=node.locked,
                )
                for ordinal, node in enumerate(graph.nodes)
            ]
        )
        self._session.flush()
        self._session.add_all(
            [
                ProjectEdgeRecord(
                    project_id=project_key,
                    edge_id=edge.id,
                    ordinal=ordinal,
                    source_node_id=edge.source_node_id,
                    source_port_id=edge.source_port_id,
                    target_node_id=edge.target_node_id,
                    target_port_id=edge.target_port_id,
                )
                for ordinal, edge in enumerate(graph.edges)
            ]
        )
        self._session.flush()
