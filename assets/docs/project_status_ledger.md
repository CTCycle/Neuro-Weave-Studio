# Project Status and Validation Record

Last updated: 2026-12-29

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
| Builder and node catalog | VALIDATED. The catalog contains 137 definitions; see the 2026-12-28 and 2026-12-29 validations below for the latest numeric evidence, and the Model Builder validations of 2026-12-29 and 2026-12-30 for construction, persistence, import, and architecture checks. Before 15 duplicates were removed, the Tier 3 campaign recorded 20 bounded PASS slices on source revision 194c5134f2c9ebbe30d39f92c9e79a7673ff2eb1 (2026-09-30); the 2026-10-18 export run reconfirmed the live catalog on bcca2e63e05d692cd64031c1318518dbc7cbfa17. NW-T4-04 PASS (2026-10-19): the live `openai-community/gpt2@main` reference pinned to commit `607a30d783dfa663caf39e06633721c8d4cfcd7e`; invalid identifiers, malformed commit metadata, missing live references, and injected provider failure were rejected without persistence, and a later resolution recovered. The in-app Nodes detail marked it Reference only and stated repository code is never imported or executed; Builder exposed a disabled, non-executable catalog entry. Deleting a disposable reference through the UI returned 204 and left no catalog match. Five focused backend tests passed; Ruff and Pyright were clean. | Coverage is limited to recorded scenarios and profiles; exhaustive parameter, rank, and edge combinations are not claimed. | [Manifest specification](nodes/manifest_specification.md), [node taxonomy](ontology/node_taxonomy.md), [validation rules](ontology/validation_rules.md), [plugin and custom node model](ontology/plugin_and_custom_node_model.md) |
| Execution profiles and compilers | VALIDATED. The 2026-10-18 export run exercised all six exact profiles on CPU (source revision bcca2e63e05d692cd64031c1318518dbc7cbfa17). Live functional and compiler gates also passed on 2026-10-01 in the working tree based on 68b3a0698935385073b11ccb2052a5199e825f43; unavailable compilers failed closed in ordinary launch. | GPU evidence is limited to one Keras/PyTorch model on 2026-12-18; the 2026-10-18 matrix was CPU-only. Compiler evidence remains toolchain-specific. | [Model execution profile](architecture/model_execution_profile.md), [framework compatibility](ontology/framework_compatibility.md) |
| Export artifacts and downloads | VALIDATED. On 2026-10-18, all 22 currently advertised profile/format pairs passed manifest, archive-member, hash, structural, reload, and inference checks in a 32-test selection with no skips. The in-app browser downloaded and reimported a project bundle that persisted with its graph and profile. | This does not cover every possible node/parameter/rank combination; GPU export was exercised for one Keras/PyTorch model only. | [Export pipeline](architecture/export_pipeline.md) |
| Project and dataset persistence | VALIDATED. Project revision-number workflows passed on source revision d42bda2330581461fff2e52663780d0ea3fa5e53 (2026-09-23); saving, restart, conflicts, and import into an empty database were revalidated on 2026-12-29 (see below). Dataset metadata workflows passed on source revision 0ab274d51ad511cbda3a55c5a4599aade28d5404 (2026-09-25), covering inspection/revalidation, relink, and declarative Processing/Split persistence. | Revision rows retain version numbers and timestamps only; earlier graph and execution-profile state is not restorable. Dataset bytes remain external. Split settings do not create partitions or training data. | [Persistence](architecture/persistence.md), [serialization and versioning](ontology/serialization_and_versioning.md), [dataset management](architecture/dataset_management.md) |
| Settings and deployment configuration | VALIDATED at source revision `bbe7ba3919e318b4076d1f42940177245e89f22` (2026-10-21). The Settings and Environment UI was visually inspected in the in-app Browser; 42 focused backend tests, 104 frontend unit tests, and 11 settings/database/runtime browser tests passed. Evidence covers application settings autosave, reload, debounce and failed-write rollback; runtime preference persistence and fallback/rejection paths; SQLite validation, invalid-target rejection, independent settings across databases, restoration, and active-job switch blocking. The live `/runtime-config.json` used the `/api` default with `no-store`; local `.env` cleanup removed two unused keys and all remaining keys were checked against consumers and `.env.example`. | Runtime browser device metadata was mocked. The configuration contract is SQLite-only, and this does not claim hardware execution or exhaustive runtime coverage. The 47-gate campaign count is unchanged. | [Configuration](runtime/configuration.md), [validation strategy](development/validation_strategy.md) |
| Startup, concurrency, and recovery | PARTIAL because NW-T5-04 and NW-T5-05 remain UNTESTED. NW-T0-02 remains PASS: ordinary launcher readiness and cleanup passed on 2026-10-19 under Windows PowerShell 5.1 and PowerShell 7. NW-T5-01 is PASS at explicitly bounded controlled-failure scope (2026-10-25; source revision `0ea67a1`): injected worker-import failure returned `worker_failed` without fallback, preserved health, cleaned the failed workspace, and was followed by successful same-profile smoke inference; injected repository `URLError` returned 503 without persisting the definition and later resolution succeeded. The two focused recovery tests and the full backend suite passed. Earlier bounded evidence includes the occupied-port approval/rejection matrix, eight-case frontend build-state/recovery matrix, focused launcher contract suite (14 passed), single-server SQLite browser matrix (60 workflows), and export failure injections. NW-T5-03 PASS for the browser-only scope (2026-10-20, tested implementation revision `4c37c19bdd51b36f267e9179396acff177988272`): the Codex in-app Browser inspected all eight core routes; Builder keyboard selection, status announcement, Escape cancellation, and connection completion worked. Existing Playwright accessibility checks passed 2/2 and graph-connection workflow passed 1/1. | Natural runtime import failures/crashes and external outages are explicitly excluded from NW-T5-01 acceptance criteria because no stable, reproducible trigger is available; its pass claim covers controlled injection and recovery only. NW-T5-03 does not establish screen-reader acceptance or WCAG conformance; manual assistive-technology evaluation remains unvalidated. NW-T5-04 remains UNTESTED because comparable timing criteria are undefined; NW-T5-05 remains UNTESTED pending separate gate-closure criteria. | [Startup](runtime/startup.md), [validation strategy](development/validation_strategy.md), [export pipeline](architecture/export_pipeline.md) |
| Repository quality gates | VALIDATED on 2026-12-23 for v1.0.3; see the release validation below. TensorFlow, PyTorch, and JAX parity selections last ran in full at `0ea67a1` (2026-10-25, 39/39 each) and run in CI on every push. | Browser runs used one worker and CPU-only execution. | [Testing strategy](development/testing_strategy.md), [CI workflow](../../.github/workflows/ci.yml) |

## 2026-12-30 Model Builder follow-up

Source: `develop` at 2629e50. Environment and scope: as for the 2026-12-29 Model Builder validation below.

- FIXED: one validation run now reports the errors of every faulty node, and nodes that do not depend on them keep their shapes. Parameter totals stay unknown until every node is valid.
- FIXED: checking a connection no longer fails for scalar inputs to Flatten and Reshape or for unknown source nodes, and is no longer blocked by unrelated errors.
- FIXED: parameters nested more than 32 levels, invalid Unicode text, and oversized node versions are refused on create, update, and import.
- FIXED: a model with a damaged database record stays in the Models list, marked as impossible to open, and can be deleted. The other models are unaffected.
- PASSED: about 33,000 validations with hostile parameters over all 137 node definitions and 3,419 random graphs, with 681 export and import round trips. These scripted runs preceded the fixes; the two failures they found are among those fixed above.
- PASSED: 1,824 backend tests. 14 of the 15 failures are the missing-package export failures below. The other, `test_atomic_publication_failure_preserves_prior_artifact_and_cleans_temp`, passed six times in a row when repeated: a job is reported finished shortly before its folder is removed.
- PASSED: Ruff, ESLint, 114 frontend unit tests, and the production build. Pyright reports only the files that use the missing export packages.
- Browser suite: 178 passed and 1 skipped, over a full run and a rerun of the math file, where two tests had found models left by manual checks.
- NOT TESTED: ONNX and SafeTensors export, GPU execution, and models above 250 nodes.

Known limits: a missing model input is reported for the whole graph; importing keeps the original name, so names can repeat; and the Training page can still select a damaged model.

## 2026-12-29 Model Builder validation

Source: `develop` at c65f54f. Environment: as for the 2026-12-28 validation below. Datasets, training, and inference were outside the scope.

- PASSED: MLP, CNN, autoencoder, and multi-branch models were edited, saved, reopened, validated, exported, and imported in the browser. Four models of these types were unchanged after a backend restart, and importing their exports into an empty database gave equal graphs under new IDs. The cases are kept in `app/client/e2e/model-builder.spec.ts`.
- PASSED: the server reports missing inputs, cycles, invalid ports and parameters, and shape mismatches on the affected node, and refuses to store graphs it could not restore. The cases are kept in `app/tests/test_graph_validation.py` and `app/tests/test_project_api.py`.
- PASSED: edits made during a slow save, save conflicts, server errors, models deleted elsewhere, and malformed imports keep the draft and the library intact.
- PASSED: 1,807 backend tests, with the same 14 missing-package export failures as below; Ruff, Pyright, ESLint, 114 frontend unit tests, and the production build.
- Browser suite: 177 passed and 1 skipped, over a full run and a rerun of two spec files. In the full run one page chunk failed to load with `ERR_NO_BUFFER_SPACE`, a Windows socket limit; one test found models left by earlier interrupted runs; and one measured a page that was still loading, now corrected.
- Editing five parameters in a 250-node model took 0.4 s instead of 5.1 s, and opening it 1.1 s instead of 2.2 s, in single local runs.
- NOT TESTED: ONNX and SafeTensors export, GPU execution, and models above 250 nodes.

Known limits: see the 2026-12-30 follow-up above, which resolved two of the four recorded here.

## 2026-12-29 causal Transformer Decoder Block option

Source: `develop` after 4736460. Environment: as for the 2026-12-28 validation below.

- PASSED: with the option on, changing the last query position leaves every earlier output unchanged, and the context stays fully visible; with it off, earlier outputs change. Checked with random weights for pre-norm and post-norm blocks on native TensorFlow, PyTorch, and JAX, and in the Keras runtime and generated Keras source on each of them.
- PASSED: 1,764 backend tests, with the same 14 missing-package export failures as below, and Ruff.
- PASSED: two decoder workflows in the browser with PyTorch, native with the option on and Keras with it off. The full browser suite was not run.
- NOT TESTED: ONNX, SafeTensors, and Core ML export with the option on, and GPU execution.

## 2026-12-29 Select, Gather Along Axis, and Causal Self-attention

Source: `develop` after 27b1325. Environment: as for the 2026-12-28 validation below.

- PASSED: the three nodes match NumPy references on native TensorFlow, PyTorch, and JAX, and through Keras on each of them. Causal attention was checked with distinct weights, padding, a fully padded sequence, and a Keras save and reload.
- PASSED: 1,738 backend tests. The 14 failures are ONNX and SafeTensors exports, whose packages were not installed.
- PASSED: 107 frontend unit tests, Ruff, and the browser workflows for the new nodes with PyTorch. The full browser suite was not run.
- NOT TESTED: ONNX, SafeTensors, and Core ML export of the new nodes, and GPU execution.

## 2026-12-28 node catalog and backend validation

Source: `develop` at a143278. Environment: Windows 11, CPU only, with TensorFlow 2.21, PyTorch 2.13, JAX 0.11, and Keras 3.15.

- PASSED: configurations of all node families ran on the six execution profiles. Native outputs matched Keras, and inferred shapes and parameter counts matched the built models. The core cases are kept in `app/tests/test_node_correctness.py`.
- PASSED: all 16 losses and 22 metrics match Keras on native TensorFlow, PyTorch, and JAX, including multi-class and sequence outputs. The cases are kept in `app/tests/test_loss_metric_correctness.py`.
- PASSED: 1,578 backend tests. The 14 failures are ONNX and SafeTensors exports, whose packages were not installed; CI covers them.
- PASSED: 107 frontend unit tests, ESLint, Ruff, and the production build. Pyright reports only the missing export packages.
- Browser suite: 153 passed, 2 failed, 1 skipped, 4 not run. One failure was an outdated PyTorch parameter count, now corrected; the five affected recurrent tests pass. In the other, a page was still loading after five seconds; the test then passed nine times in a row. Five new workflow tests (dense, convolutional, recurrent, transformer, and multi-input) pass.
- NOT TESTED: GPU execution, and compiled PyTorch models, because `torch.compile` does not work in this environment.

Known limits of the node catalog:

- Keras can change data types, for example float64 to float32.
- Keras on TensorFlow runs `channels_first` 1-D, 2-D, and transposed convolutions, and dilated transposed convolutions, only on a GPU. Validation shows a warning.
- Strides cannot be combined with dilation, and separable and depthwise convolutions support one or two dimensions. Validation rejects other settings.
- Keras import drops initializers, regularizers, and constraints, and names only the last two.

## 2026-12-23 v1.0.3 release validation

Source: the 1.0.3 working tree based on `develop` at 325d800. Environment: Windows 11 with PyTorch and JAX installed; TensorFlow and the optional export packages were not. The [CI workflow](../../.github/workflows/ci.yml) covers TensorFlow, the PyTorch ONNX and SafeTensors exports, and the full browser suite on Linux.

- PASSED: 107 frontend unit tests, ESLint, Ruff, and the production build. In the backend suite only the nine ONNX and SafeTensors export tests failed, because their packages were missing.
- Local browser suite: 164 passed, 2 failed, 1 skipped, 12 not run. The six-profile runtime test expected a save request for an unchanged model; it now starts from a different profile and passes for the PyTorch and JAX profiles, while its TensorFlow profiles run in CI. In the other failure, the development server did not deliver a page chunk; the test then passed 13 times in a row.
- PASSED: every fixed defect has a regression test that fails on the 1.0.2 code, except the **Save model** hover color, which was checked in the browser.
- PASSED: a database created by v1.0.2 opened with its models, setting, and compiled source, and saving without changes kept revision 1.
- PASSED: the production build served by the backend loaded all primary routes at 1440, 1024, and 390 pixels wide without console errors or page overflow.
- NOT TESTED for 1.0.3: the launcher and GPU execution, which are unchanged since 1.0.2; ONNX and SafeTensors export from JAX profiles; and assistive technology.

The v1.0.2 validation (2026-12-18) remains the latest evidence for a clean launcher install and restart, the v1.0.1 database upgrade, and CUDA (RTX 3060) validation, cancellation, and Keras, ONNX, and SafeTensors export of one Keras/PyTorch model. Stopping the launcher with Enter and native-profile GPU execution have not been tested.

## Product and validation boundaries

- Training execution, optimizer steps, weight updates, checkpoints, and persistent training jobs are NOT_IMPLEMENTED. The Training page remains a session-only draft.
- Dataset split materialization and preprocessing are NOT_IMPLEMENTED. Dataset definitions and source metadata do not contain external data bytes.
- Custom public repository entries are references, not executable code. Trusted plugins and the live external-reference outage matrix remain outside the validated scope.
- The NW-T5-03 browser-only PASS and responsive checks do not establish WCAG conformance or screen-reader acceptance; manual assistive-technology coverage remains UNVALIDATED. NW-T5-04 timing evidence and NW-T5-05 closure evidence also remain UNTESTED.
- Databases stamped with a removed Alembic revision (for example `20261020_database_application_settings`) are refused by design and must be recreated.

## Open issues

Reported by the functional audits of 2026-11-01, 2026-11-09, and 2026-12-01. Not fixed in 1.0.3 and not re-tested for it.

- Dataset inspection does not warn when missing values or mixed content change a column's type.
- The custom formula editor does not list the supported LaTeX functions, and some API errors show raw validation text.
- Default losses and metrics are not chosen from the output type; check them before compiling.
- Node backend-support notes can contradict the compatibility badge, and time-series dataset selectors can show no selection.
- At narrow widths, later navigation links are reachable only by scrolling the navigation row.

## Maintenance

- Keep one concise status row per durable product area; record the source revision, evidence date, scope, and material limitation.
- Put behavior rules in their linked architecture or ontology document and regression expectations in executable tests.
- Keep detailed run output under ignored assets/QA. Remove redundant logs, screenshots, manifests, and duplicate ledgers after their durable findings are summarized here.
- Update status only when new evidence changes the named scope; never widen a claim from metadata, static inspection, or one profile to an untested runtime or workflow.
