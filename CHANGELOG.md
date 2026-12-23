# Changelog

Last updated: 2026-12-23

## [Unreleased]

## [1.0.3] - 2026-12-23

### Improvements

- The Export page has a **Download** button for a finished export and shows its filename and model revision.

### Bug fixes

- The Export page finds a running or finished export again after you leave or reload it.
- Saving a model without changes keeps its revision and compiled source, and an untouched example opens as saved instead of modified.
- Importing a project that uses nodes missing from the installation is rejected and names them. Such a project was imported before but could not be opened in the Builder.
- **Test connection** in the database settings no longer creates or changes the database file.
- **Save model** stays readable while the pointer is over it.

## [1.0.2] - 2026-12-18

### Improvements

- The launcher rebuilds the frontend only when its inputs, dependencies, or built files change. Use `start_on_windows.bat -RebuildFrontend` to force a rebuild at launch.
- Launcher cleanup is much faster and reports the underlying file error when an item cannot be removed.
- The Builder, menus, and workspace pages remain usable in narrow windows and with a keyboard.

### Bug fixes

- Databases created by 1.0.1 or in another installation folder open instead of failing at startup, and the reported application version follows the installed release.
- Custom loss and metric formulas no longer drop part of the expression after a sum, and `y_pred` refers to the predictions. Recompile models that use such a formula to refresh their saved source.
- The `accuracy` metric now works for class-probability outputs in Keras validation and generated Keras source.
- The files in `examples/` can be imported as project bundles.
- Switching the database refreshes every database-owned list without a page reload.
- Job tracking continues after a dropped status request instead of leaving a finished job shown as running.
- The validation panel has its missing padding and separates the device name from the result summary.

## [1.0.1] - 2026-11-10

- Launcher serves the frontend from the backend on one origin, stays attached as the lifecycle owner (Enter/Ctrl+C to stop), and no longer starts the Node preview server.
- Fixed Settings section links leaving `/settings` under the backend-served build (`<base href="/">`), `/openapi.json` and `/docs` failing with HTTP 500 (`typing.Self` in `ParameterValueSchema`), and missing static files returning the SPA shell instead of 404.
- Windows launcher split into `start_on_windows.bat` (launch) and `setup_and_maintenance.ps1` (install, maintenance, uninstall), with hardened cleanup.
- Keras model building refactored; HTTP client moved to httpx2; request and job lifecycle logging improved.
- Dataset navigation paths consolidated and retired structure redirects removed.
- README rewritten with screenshots of the running application.

## [1.0.0] - 2026-10-18

First stable release of NeuroWeave Studio as a locally hosted web application.

### Included

- Angular graph editor and FastAPI backend with a manifest-driven node catalog, typed graph validation, and project persistence.
- Custom node templates, external dataset registration, synthetic Functional Validation, and Tensor Inspection.
- Capability-gated source, project bundle, and model-format exports with isolated worker jobs and revision-safe artifact publication.
- Windows launcher for pinned local runtimes, dependency setup, SQLite initialization and migrations, frontend builds, and service readiness checks.

### Scope

- Functional Validation and Tensor Inspection use synthetic inputs and initialized weights; training and prediction serving are not implemented.
- Dataset definitions and split settings do not download dataset bytes or materialize preprocessing partitions.
- Exports contain untrained model state. Keras architecture import does not import weights or custom code.
