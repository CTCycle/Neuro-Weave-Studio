# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import json
from uuid import UUID

from common.catalogs.loader import NodeCatalog, get_node_catalog
from common.timestamps import utc_now
from domain.enums import ValidationStatus
from domain.graph import (
    PROJECT_NAME_MAX_LENGTH,
    ModelGraph,
    ProjectCreate,
    ProjectDocument,
    ProjectDuplicateRequest,
    ProjectExportBundle,
    ProjectListResponse,
    ProjectSummary,
    ProjectUpdate,
)
from repositories.contracts import (
    ProjectMetadata,
    RepositoryIntegrityError,
    RepositoryRevisionConflictError,
    UnitOfWorkFactory,
    UnitOfWorkProtocol,
)
from services.errors import (
    GraphPersistenceError,
    RevisionConflictError,
    StoredGraphError,
    UnknownNodeDefinitionError,
)
from services.validation_service import ValidationService
from validation.output_resolution import input_nodes, is_effective_output, resolved_outputs


###############################################################################
class ProjectService:
    # -------------------------------------------------------------------------
    def __init__(
        self,
        uow_factory: UnitOfWorkFactory,
        validator: ValidationService,
    ) -> None:
        self._uow_factory = uow_factory
        self._validator = validator

    # -------------------------------------------------------------------------
    def list(self) -> ProjectListResponse:
        catalog = get_node_catalog()
        with self._uow_factory() as uow:
            metadata = uow.projects.list_metadata()
            graphs = uow.graphs.load_many([item.id for item in metadata])
            generated_sources = uow.code_snapshots.has_for_revisions(
                {item.id: item.current_revision for item in metadata}
            )
            summaries: list[ProjectSummary] = []
            for item in metadata:
                stored = graphs.get(item.id)
                graph = stored or ModelGraph()
                summaries.append(
                    ProjectSummary(
                        id=item.id,
                        name=item.name,
                        description=item.description,
                        updated_at=item.updated_at,
                        execution_backend=item.execution_backend,
                        keras_enabled=item.keras_enabled,
                        current_revision=item.current_revision,
                        validation_status=(
                            item.validation_status if stored else ValidationStatus.INVALID
                        ),
                        input_count=len(input_nodes(graph, catalog)),
                        output_count=self._output_count(graph, catalog),
                        node_count=len(graph.nodes),
                        edge_count=len(graph.edges),
                        has_generated_source=generated_sources.get(item.id, False),
                        readable=stored is not None,
                    )
                )
        return ProjectListResponse(projects=summaries)

    # -------------------------------------------------------------------------
    @staticmethod
    def _output_count(graph: ModelGraph, catalog: NodeCatalog) -> int:
        try:
            outputs = resolved_outputs(graph, catalog)
        except ValueError:
            # A saved draft may hold settings that do not define usable ports.
            return 0
        return sum(is_effective_output(output) for output in outputs)

    # -------------------------------------------------------------------------
    def get(self, project_id: UUID) -> ProjectDocument | None:
        with self._uow_factory() as uow:
            metadata = uow.projects.get_metadata(project_id)
            if metadata is None:
                return None
            return self._document(uow, metadata)

    # -------------------------------------------------------------------------
    def create(self, payload: ProjectCreate) -> ProjectDocument:
        validation = self._validator.validate(
            payload.graph, payload.execution_backend, payload.keras_enabled
        )
        timestamp = utc_now()
        try:
            with self._uow_factory() as uow:
                metadata = uow.projects.create(
                    name=payload.name,
                    description=payload.description,
                    execution_backend=payload.execution_backend,
                    keras_enabled=payload.keras_enabled,
                    timestamp=timestamp,
                    validation_status=(
                        ValidationStatus.VALID if validation.valid else ValidationStatus.INVALID
                    ),
                )
                uow.graphs.replace(metadata.id, payload.graph)
                uow.revisions.append(
                    metadata.id,
                    revision=1,
                    timestamp=timestamp,
                )
                document = self._document(uow, metadata)
                uow.commit()
                return document
        except RepositoryIntegrityError as exc:
            raise GraphPersistenceError(
                "Project graph conflicts with the relational schema"
            ) from exc

    # -------------------------------------------------------------------------
    def import_project(self, payload: ProjectCreate) -> ProjectDocument:
        available = {(item.id, item.version) for item in get_node_catalog().manifests}
        missing = sorted(
            {
                f"{node.definition_id}@{node.definition_version}"
                for node in payload.graph.nodes
                if (node.definition_id, node.definition_version) not in available
            }
        )
        if missing:
            raise UnknownNodeDefinitionError(missing)
        return self.create(payload)

    # -------------------------------------------------------------------------
    def update(self, project_id: UUID, payload: ProjectUpdate) -> ProjectDocument | None:
        # Read in its own unit of work: SQLite rejects a write that follows a stale read.
        current = self.get(project_id)
        if current is not None and self._is_unchanged(current, payload):
            return current
        validation = self._validator.validate(
            payload.graph, payload.execution_backend, payload.keras_enabled
        )
        timestamp = utc_now()
        try:
            with self._uow_factory() as uow:
                metadata = uow.projects.update(
                    project_id,
                    name=payload.name,
                    description=payload.description,
                    execution_backend=payload.execution_backend,
                    keras_enabled=payload.keras_enabled,
                    timestamp=timestamp,
                    validation_status=(
                        ValidationStatus.VALID if validation.valid else ValidationStatus.INVALID
                    ),
                    expected_revision=payload.expected_revision,
                )
                if metadata is None:
                    return None
                uow.graphs.replace(metadata.id, payload.graph)
                uow.revisions.append(
                    metadata.id,
                    revision=metadata.current_revision,
                    timestamp=timestamp,
                )
                document = self._document(uow, metadata)
                uow.commit()
                return document
        except RepositoryIntegrityError as exc:
            raise GraphPersistenceError(
                "Project graph conflicts with the relational schema"
            ) from exc
        except RepositoryRevisionConflictError as exc:
            raise RevisionConflictError(str(exc)) from exc

    # -------------------------------------------------------------------------
    @staticmethod
    def _is_unchanged(current: ProjectDocument, payload: ProjectUpdate) -> bool:
        content = set(ProjectCreate.model_fields)
        # Compare as JSON because Python treats True and 1 as equal.
        return current.current_revision == payload.expected_revision and json.dumps(
            current.model_dump(mode="json", include=content), sort_keys=True
        ) == json.dumps(payload.model_dump(mode="json", include=content), sort_keys=True)

    # -------------------------------------------------------------------------
    def delete(self, project_id: UUID) -> bool:
        with self._uow_factory() as uow:
            deleted = uow.projects.delete(project_id)
            if deleted:
                uow.commit()
            return deleted

    # -------------------------------------------------------------------------
    def duplicate(
        self, project_id: UUID, payload: ProjectDuplicateRequest
    ) -> ProjectDocument | None:
        source = self.get(project_id)
        if source is None:
            return None
        suffix = " copy"
        base_name = source.name[: PROJECT_NAME_MAX_LENGTH - len(suffix)].rstrip()
        return self.create(
            ProjectCreate(
                name=payload.name or f"{base_name}{suffix}",
                description=source.description,
                execution_backend=source.execution_backend,
                keras_enabled=source.keras_enabled,
                graph=source.graph,
            )
        )

    # -------------------------------------------------------------------------
    def export_bundle(self, project_id: UUID) -> ProjectExportBundle | None:
        project = self.get(project_id)
        if project is None:
            return None
        return ProjectExportBundle(
            project=ProjectCreate(
                name=project.name,
                description=project.description,
                execution_backend=project.execution_backend,
                keras_enabled=project.keras_enabled,
                graph=project.graph,
            )
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _document(uow: UnitOfWorkProtocol, metadata: ProjectMetadata) -> ProjectDocument:
        graph = uow.graphs.load(metadata.id)
        if graph is None:
            raise StoredGraphError(metadata.name)
        return ProjectDocument(
            id=metadata.id,
            name=metadata.name,
            description=metadata.description,
            created_at=metadata.created_at,
            updated_at=metadata.updated_at,
            execution_backend=metadata.execution_backend,
            keras_enabled=metadata.keras_enabled,
            current_revision=metadata.current_revision,
            graph=graph,
            validation_status=metadata.validation_status,
            generated_source=uow.code_snapshots.get_for_revision(
                metadata.id, metadata.current_revision
            ),
        )
