# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from domain.diagnostics import ValidationDiagnostic


###############################################################################
class ProjectNotFoundError(LookupError):
    # -------------------------------------------------------------------------
    def __init__(self, project_id: object) -> None:
        super().__init__(f"Project not found: {project_id}")


###############################################################################
class RevisionConflictError(ValueError):
    pass


###############################################################################
class GraphPersistenceError(RuntimeError):
    pass


###############################################################################
class StoredGraphError(GraphPersistenceError):
    # -------------------------------------------------------------------------
    def __init__(self, name: str) -> None:
        super().__init__(
            f"The saved model '{name}' cannot be opened: its stored graph is damaged or "
            "uses a format this version does not support. Delete it, or import an exported copy."
        )


###############################################################################
class UnknownNodeDefinitionError(ValueError):
    # -------------------------------------------------------------------------
    def __init__(self, definitions: list[str]) -> None:
        super().__init__(
            "The project uses nodes that are not available in this installation: "
            f"{', '.join(definitions)}. Add the missing custom nodes, then import it again."
        )


###############################################################################
class CompilationRejectedError(ValueError):
    # -------------------------------------------------------------------------
    def __init__(self, diagnostics: list[ValidationDiagnostic]) -> None:
        super().__init__("Graph cannot be compiled")
        self.diagnostics = diagnostics


###############################################################################
