# Changelog

Last updated: 2026-12-28

## [Unreleased]

### Breaking changes

- Removed 15 nodes that duplicated another one; the catalog now has 134. Models and project bundles that use a removed node must be rebuilt with its replacement:

  | Removed | Use instead |
  | --- | --- |
  | `merge.add`, `merge.subtract`, `merge.multiply`, `merge.divide`, `merge.maximum`, `merge.minimum`, `merge.matmul`, `merge.concatenate`, `merge.stack` | the node with the same name under `math.` |
  | `merge.dot`, `math.dot` | `math.matmul` |
  | `math.ravel` | `math.flatten` |
  | `math.index` | `math.slice` |
  | `merge.skip`, `transformer.residual` | `merge.residual` |

### Improvements

- Settings a backend cannot run, impossible reshapes, out-of-range indices, and invalid split counts are reported on the node instead of failing during execution. Convolution settings that TensorFlow runs only on a GPU show a warning.
- Keras import keeps strides, dilation, groups, padding, axis, and recurrent settings, and names the regularizers and constraints it does not import.

### Bug fixes

- Native TensorFlow, PyTorch, and JAX models now compute the same results as Keras for transposed, dilated, and grouped convolutions, `same`-padded average pooling, recurrent and bidirectional layers, post-norm transformer blocks, and normalization. Export affected native models again.
- Native TensorFlow exports initialize their weights as configured instead of with zeros.
- Losses and metrics in native models now match Keras. AUC, precision, recall, hinge, sparse categorical crossentropy with an ignored class, and several others gave wrong values or failed. Export affected native models again; values from earlier runs are not comparable.
- Sparse categorical crossentropy works on Keras profiles when its settings include label smoothing. Keras cannot apply it, so a value other than 0 is reported as an error.
- Parameter counts and inferred shapes match the built model.
- Tensor inspection shows values for native models, and for every output of a Split node.
- One saved draft with invalid settings no longer stops the whole model list from loading.
- An unexpected error while a job is monitored marks the job as failed and frees its device.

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
