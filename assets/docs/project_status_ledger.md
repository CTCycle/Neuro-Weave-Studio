# Project Status and Validation Record

Last updated: 2026-12-18

This ledger records the latest meaningful validation by product area and the boundaries of each claim. Architecture and ontology documents remain the source of behavior contracts; this file does not replace them.

The current 47-gate campaign snapshot is 45 PASS, 0 PARTIAL, and 2 UNTESTED. These are bounded gate results, not an overall product-readiness score.

## Status meanings

- VALIDATED: implemented and confirmed through meaningful testing or manual validation at the stated revision and date.
- WORKING: believed to work from limited or indirect evidence, but the stated scope is not fully validated.
- PARTIAL: some tested behavior passed; material scenarios remain open.
- BROKEN: known not to work correctly.
- BLOCKED: validation depends on unavailable access, hardware, service, or another external condition.
- UNVALIDATED: implementation exists, but evidence is not sufficient for the named scope.
- NOT_IMPLEMENTED: the capability is outside the current implementation.
- DEPRECATED: retained for compatibility or scheduled for removal.

The campaign snapshot line uses a separate gate vocabulary for bounded slices.

- PASS: the bounded gate slice passed at its stated scope.
- PARTIAL: the slice passed only for part of its expected behavior or environment.
- FAIL: a bounded run failed; the failure is historical once a later run revalidates it.
- UNTESTED: no bounded campaign run is recorded for the slice.
- BLOCKED: validation is prevented by an external dependency, missing approval, or unavailable service.

## Current evidence

The latest broad application-behavior evidence is from source revision bcca2e63e05d692cd64031c1318518dbc7cbfa17 on develop, dated 2026-10-18. The receipt revision d90e4bc adds test verification and browser evidence; the report states that application implementation files were unchanged. The focused 2026-10-19 launcher slice validated the working tree based on 48c6cdc51c543011c9def17e281d4463eb21db40; it covered the launcher and its tests only. The 2026-10-19 repository-reference and worker-recovery follow-up validated the working tree based on `cc6c5b345ab18dcea5fbae6bbf579c24b2c70add`; it changed only test assertions and this ledger, with no runtime or API implementation changes.

| Area | Status and evidence | Remaining boundary | Contract |
| --- | --- | --- | --- |
| Builder and node catalog | VALIDATED. The live catalog contained 149 definitions with fingerprint acf538fb04f50552e1577299aa3f0cc09511d4e7d0937f73aa8418125a3a9ef8. The Tier 3 campaign recorded 20 bounded PASS slices on source revision 194c5134f2c9ebbe30d39f92c9e79a7673ff2eb1 (2026-09-30); the 2026-10-18 export run reconfirmed the live catalog on bcca2e63e05d692cd64031c1318518dbc7cbfa17. NW-T4-04 PASS (2026-10-19): the live `openai-community/gpt2@main` reference pinned to commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`; invalid identifiers, malformed commit metadata, missing live references, and injected provider failure were rejected without persistence, and a later resolution recovered. The in-app Nodes detail marked it Reference only and stated repository code is never imported or executed; Builder exposed a disabled, non-executable catalog entry. Deleting a disposable reference through the UI returned 204 and left no catalog match. Five focused backend tests passed; Ruff and Pyright were clean. | Coverage is limited to recorded scenarios and profiles; exhaustive parameter, rank, and edge combinations are not claimed. | [Manifest specification](nodes/manifest_specification.md), [node taxonomy](ontology/node_taxonomy.md), [validation rules](ontology/validation_rules.md), [plugin and custom node model](ontology/plugin_and_custom_node_model.md) |
| Execution profiles and compilers | VALIDATED. The 2026-10-18 export run exercised all six exact profiles on CPU (source revision bcca2e63e05d692cd64031c1318518dbc7cbfa17). Live functional and compiler gates also passed on 2026-10-01 in the working tree based on 68b3a0698935385073b11ccb2052a5199e825f43; unavailable compilers failed closed in ordinary launch. | GPU evidence is limited to one Keras/PyTorch model on 2026-12-18; the 2026-10-18 matrix was CPU-only. Compiler evidence remains toolchain-specific. | [Model execution profile](architecture/model_execution_profile.md), [framework compatibility](ontology/framework_compatibility.md) |
| Export artifacts and downloads | VALIDATED. On 2026-10-18, all 22 currently advertised profile/format pairs passed manifest, archive-member, hash, structural, reload, and inference checks in a 32-test selection with no skips. The in-app browser downloaded and reimported a project bundle that persisted with its graph and profile. | This does not cover every possible node/parameter/rank combination; GPU export was exercised for one Keras/PyTorch model only. | [Export pipeline](architecture/export_pipeline.md) |
| Project and dataset persistence | VALIDATED. Project revision-number workflows passed on source revision d42bda2330581461fff2e52663780d0ea3fa5e53 (2026-09-23). Dataset metadata workflows passed on source revision 0ab274d51ad511cbda3a55c5a4599aade28d5404 (2026-09-25), covering inspection/revalidation, relink, and declarative Processing/Split persistence. | Revision rows retain version numbers and timestamps only; earlier graph and execution-profile state is not restorable. Dataset bytes remain external. Split settings do not create partitions or training data. | [Persistence](architecture/persistence.md), [serialization and versioning](ontology/serialization_and_versioning.md), [dataset management](architecture/dataset_management.md) |
| Settings and deployment configuration | VALIDATED at source revision `bbe7ba3919e318b4076d1f42940177245e89f22` (2026-10-21). The Settings and Environment UI was visually inspected in the in-app Browser; 42 focused backend tests, 104 frontend unit tests, and 11 settings/database/runtime browser tests passed. Evidence covers application settings autosave, reload, debounce and failed-write rollback; runtime preference persistence and fallback/rejection paths; SQLite validation, invalid-target rejection, independent settings across databases, restoration, and active-job switch blocking. The live `/runtime-config.json` used the `/api` default with `no-store`; local `.env` cleanup removed two unused keys and all remaining keys were checked against consumers and `.env.example`. | Runtime browser device metadata was mocked. The configuration contract is SQLite-only, and this does not claim hardware execution or exhaustive runtime coverage. The 47-gate campaign count is unchanged. | [Configuration](runtime/configuration.md), [validation strategy](development/validation_strategy.md) |
| Startup, concurrency, and recovery | PARTIAL because NW-T5-04 and NW-T5-05 remain UNTESTED. NW-T0-02 remains PASS: ordinary launcher readiness and cleanup passed on 2026-10-19 under Windows PowerShell 5.1 and PowerShell 7. NW-T5-01 is PASS at explicitly bounded controlled-failure scope (2026-10-25; source revision `0ea67a1`): injected worker-import failure returned `worker_failed` without fallback, preserved health, cleaned the failed workspace, and was followed by successful same-profile smoke inference; injected repository `URLError` returned 503 without persisting the definition and later resolution succeeded. The two focused recovery tests and the full backend suite passed. Earlier bounded evidence includes the occupied-port approval/rejection matrix, eight-case frontend build-state/recovery matrix, focused launcher contract suite (14 passed), single-server SQLite browser matrix (60 workflows), and export failure injections. NW-T5-03 PASS for the browser-only scope (2026-10-20, tested implementation revision `4c37c19bdd51b36f267e9179396acff177988272`): the Codex in-app Browser inspected all eight core routes; Builder keyboard selection, status announcement, Escape cancellation, and connection completion worked. Existing Playwright accessibility checks passed 2/2 and graph-connection workflow passed 1/1. | Natural runtime import failures/crashes and external outages are explicitly excluded from NW-T5-01 acceptance criteria because no stable, reproducible trigger is available; its pass claim covers controlled injection and recovery only. NW-T5-03 does not establish screen-reader acceptance or WCAG conformance; manual assistive-technology evaluation remains unvalidated. NW-T5-04 remains UNTESTED because comparable timing criteria are undefined; NW-T5-05 remains UNTESTED pending separate gate-closure criteria. | [Startup](runtime/startup.md), [validation strategy](development/validation_strategy.md), [export pipeline](architecture/export_pipeline.md) |
| Repository quality gates | VALIDATED on 2026-12-18 for v1.0.2; see the release validation below. TensorFlow, PyTorch, and JAX parity selections last ran in full at `0ea67a1` (2026-10-25, 39/39 each) and run in CI on every push. | Browser runs used one worker and CPU-only execution. | [Testing strategy](development/testing_strategy.md), [CI workflow](../../.github/workflows/ci.yml) |

## 2026-12-18 v1.0.2 release validation

Source: `develop` at feaf8a1 unless stated. Environment: Windows 11 with PyTorch, TensorFlow, and JAX installed.

- PASSED: the full backend suite (972 passed, 1 opt-in network test skipped), 107 frontend unit tests, ESLint, and Ruff.
- PASSED on Linux CI at d997a14: the full browser suite (175 passed, 2 skipped).
- Local browser suite at e9ee2dd: 170 passed, 1 failed, 1 skipped, 5 not run. The failure was a validation page left at `running` after one dropped status request. It is fixed in 613751a; the affected group and the settings and job workflows then passed 20/20 at feaf8a1.
- PASSED through the launcher on port 9850: clean install, automatic frontend rebuild, Ctrl+C shutdown with port release, and saved data after a restart. All primary routes were inspected at 1440x900; Models, Compilation, Environment, and Builder also at 375x812.
- PASSED for one Keras/PyTorch model: CPU and CUDA (RTX 3060) functional validation, cancellation, and Keras, Keras weights, ONNX, and SafeTensors export on the GPU.
- PASSED: a database created by v1.0.1 opened in a new installation folder with its project, custom metric, and settings.
- NOT TESTED: stopping the launcher with Enter, native-profile GPU execution, and assistive technology.

## Product and validation boundaries

- Training execution, optimizer steps, weight updates, checkpoints, and persistent training jobs are NOT_IMPLEMENTED. The Training page remains a session-only draft.
- Dataset split materialization and preprocessing are NOT_IMPLEMENTED. Dataset definitions and source metadata do not contain external data bytes.
- Custom public repository entries are references, not executable code. Trusted plugins and the live external-reference outage matrix remain outside the validated scope.
- The NW-T5-03 browser-only PASS and responsive checks do not establish WCAG conformance or screen-reader acceptance; manual assistive-technology coverage remains UNVALIDATED. NW-T5-04 timing evidence and NW-T5-05 closure evidence also remain UNTESTED.
- Databases stamped with a removed Alembic revision (for example `20261020_database_application_settings`) are refused by design and must be recreated.

## Open issues

Reported by the functional audits of 2026-11-01, 2026-11-09, and 2026-12-01. Not fixed in 1.0.2 and not re-tested for it.

- Leaving the Export page loses the job status and download link; the export finishes on the server and can be run again.
- A save without changes creates a revision and discards the compiled source; an untouched example can open as modified.
- Dataset inspection does not warn when missing values or mixed content change a column's type.
- Project import accepts unknown node definitions, and the Builder then cannot open the model.
- The custom formula editor does not list the supported LaTeX functions, and some API errors show raw validation text.
- Default losses and metrics are not chosen from the output type; check them before compiling.
- **Test connection** in database settings creates the database file when it does not exist.
- Node backend-support notes can contradict the compatibility badge, and time-series dataset selectors can show no selection.
- At narrow widths, later navigation links are reachable only by scrolling the navigation row.

## Maintenance

- Keep one concise status row per durable product area; record the source revision, evidence date, scope, and material limitation.
- Put behavior rules in their linked architecture or ontology document and regression expectations in executable tests.
- Keep detailed run output under ignored assets/QA. Remove redundant logs, screenshots, manifests, and duplicate ledgers after their durable findings are summarized here.
- Update status only when new evidence changes the named scope; never widen a claim from metadata, static inspection, or one profile to an untested runtime or workflow.
