# Copyright © 2026 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from pathlib import Path


###############################################################################
def launcher_source() -> str:
    repository_root = Path(__file__).resolve().parents[2]
    return (repository_root / "setup_and_maintenance.ps1").read_text(encoding="utf-8")


###############################################################################
def function_body(source: str, function_name: str, next_function: str) -> str:
    start = source.index(f"function {function_name} {{")
    end = source.index(f"function {next_function} {{", start)
    return source[start:end]


###############################################################################
def test_launcher_serves_frontend_from_backend_and_supervises_until_stopped() -> None:
    launcher = launcher_source()
    launch = function_body(launcher, "Invoke-Launch", "Assert-FrontendServed")

    backend_healthy = launch.index("Write-Ok 'Backend is healthy.'")
    frontend_served = launch.index("Assert-FrontendServed -Url $appUrl")
    browser_open = launch.index("Open-ApplicationBrowser -Uri $appUrl")
    supervise = launch.index("while (-not $backendProcess.HasExited)")
    stop = launch.index("Stop-Application", supervise)

    assert backend_healthy < frontend_served < browser_open < supervise < stop
    assert launch.index("} finally {") < stop
    assert "run', 'preview'" not in launcher
    assert "Detach-ManagedProcesses" not in launcher
    assert "UI_PORT" not in launch


###############################################################################
def test_installation_orders_dependency_sync_database_initialization_and_build() -> None:
    launcher = launcher_source()
    install = function_body(launcher, "Invoke-Install", "Invoke-DatabaseInitialization")
    database = function_body(launcher, "Invoke-DatabaseInitialization", "Invoke-TestSuite")

    assert (
        install.index("Sync-Dependencies")
        < install.index("Invoke-DatabaseInitialization")
        < install.index("Invoke-FrontendBuild")
    )
    assert (
        database.index("Test-DependenciesReady")
        < database.index("initialize_database.py")
        < database.index("& $venvPython $initializer")
    )


###############################################################################
def test_dependency_sync_uses_lockfile_and_propagates_backend_and_frontend_failures() -> None:
    launcher = launcher_source()
    sync = function_body(launcher, "Sync-Dependencies", "Invoke-FrontendBuild")

    assert (
        "if (Test-Path -LiteralPath (Join-Path $script:ServerDir 'uv.lock')) { $uvArguments += '--locked' }"
        in sync
    )
    assert sync.index("& $uv @uvArguments") < sync.index(
        "Backend dependency synchronization failed"
    )
    assert sync.index("& $npm ci") < sync.index("Frontend dependency installation failed")


###############################################################################
def test_managed_process_shutdown_cleans_descendants_before_roots() -> None:
    launcher = launcher_source()
    process = function_body(launcher, "Start-ManagedProcess", "Get-DescendantProcessIds")
    shutdown = function_body(launcher, "Stop-ManagedProcesses", "Stop-Application")

    assert "@('/d', $mode, $command)" in process
    assert "-WindowStyle Hidden" in process
    assert "-NoNewWindow" in process
    descendant_stop = shutdown.index("foreach ($processId in $descendantIds)")
    root_stop = shutdown.index("Stop-Process -Id $rootProcessId", descendant_stop)
    assert descendant_stop < root_stop
    assert "taskkill.exe /PID $rootProcessId /T /F" in shutdown


###############################################################################
def test_launcher_rejects_invalid_ports_and_optional_backend_setup_can_reuse_state() -> None:
    launcher = launcher_source()
    port = function_body(launcher, "Get-ConfiguredInt", "Get-ListenerPids")
    optional_setup = function_body(
        launcher, "Invoke-OptionalBackendSetup", "Test-DevelopmentDependenciesInstalled"
    )

    assert "valid TCP port between 1 and 65535" in port
    assert "Test-Path -LiteralPath $venvPython" in launcher
    assert "Backend setup is already complete; reused the recorded environment" in optional_setup


###############################################################################
def test_launch_checks_ports_before_dependency_and_frontend_work() -> None:
    launcher = launcher_source()
    launch_start = launcher.index("function Invoke-Launch {")
    launch_end = launcher.index("# Installation, database, and validation actions", launch_start)
    launch = launcher[launch_start:launch_end]

    assert launch.index("Invoke-LaunchPortGuardrail") < launch.index("Test-DependenciesReady")
    assert launch.index("Test-DependenciesReady") < launch.index("Ensure-FrontendBuildCurrent")


###############################################################################
def test_batched_port_guardrail_deduplicates_pids_and_rechecks_after_termination() -> None:
    launcher = launcher_source()
    snapshot = function_body(launcher, "Get-PortListenerRecords", "Get-ListenerProcessDetails")
    guardrail = function_body(launcher, "Invoke-LaunchPortGuardrail", "Invoke-HealthCheck")

    assert snapshot.count("Get-NetTCPConnection -State Listen") == 1
    assert "-LocalPort" not in snapshot
    assert "netstat -ano" in snapshot
    assert "Select-Object -ExpandProperty ProcessId -Unique" in guardrail
    assert guardrail.index("Confirm-LauncherAction") < guardrail.index("Stop-Process")
    assert guardrail.index("Stop-Process") < guardrail.rindex(
        "Get-PortListenerRecords -Ports $ports"
    )
    assert "remain occupied after approved termination" in guardrail
    assert "IsInputRedirected" in guardrail
    assert "No process was terminated" in guardrail


###############################################################################
def test_environment_fast_path_and_lightweight_dependency_probe() -> None:
    launcher = launcher_source()
    environment = function_body(launcher, "Ensure-EnvironmentFile", "Import-DotEnv")
    dependencies = function_body(
        launcher, "Test-DependenciesReady", "Get-ConfiguredEnvironmentValue"
    )

    assert environment.index("PSIsContainer") < environment.index(
        "& $python $script:EnvironmentBootstrap"
    )
    assert "import importlib.metadata as metadata" in dependencies
    assert "import fastapi" not in dependencies
    assert "import uvicorn" not in dependencies
    assert "import sqlalchemy" not in dependencies
    assert "import alembic" not in dependencies
    assert "import keras" not in dependencies
    assert "metadata.version(name)" in dependencies
    assert "ToBase64String([Text.Encoding]::UTF8.GetBytes($metadataProbe))" in dependencies
    assert "exec(base64.b64decode('$encodedProbe'))" in dependencies
    assert "& $venvPython -c $metadataProbe" not in dependencies
    assert "Test-FrontendDependenciesReady" in dependencies


###############################################################################
def test_backend_selection_rejects_noninteractive_input_without_null_method_error() -> None:
    launcher = launcher_source()
    selection = function_body(launcher, "Read-BackendSelection", "Invoke-OptionalBackendSetup")

    assert "[Console]::IsInputRedirected -or [Console]::IsOutputRedirected" in selection
    assert "Backend configuration is required for non-interactive launch." in selection
    assert "$null -eq $rawSelection" in selection
    assert "$selection = (Read-Host" not in selection


###############################################################################
def test_backend_probes_are_safe_for_windows_powershell_native_arguments() -> None:
    launcher = launcher_source()
    backend_probe = function_body(
        launcher,
        "Get-InstalledExecutionBackendDetails",
        "Get-InstalledExecutionBackends",
    )
    capability_probe = function_body(
        launcher,
        "Get-BackendCapabilityReport",
        "Get-BackendStatusSnapshot",
    )
    management = function_body(launcher, "Invoke-BackendManagement", "Invoke-OptionalBackendSetup")

    assert "[Text.Encoding]::UTF8.GetBytes($probe)" in backend_probe
    assert "exec(base64.b64decode('$encodedProbe'))" in backend_probe
    assert "foreach ($item in $parsed) { Write-Output $item }" in backend_probe
    assert "$ErrorActionPreference = 'Continue'" in capability_probe
    assert "$ErrorActionPreference = $previousErrorActionPreference" in capability_probe
    assert "-IncludeExportTools:$includeExportTools -SkipFrontend" in management


###############################################################################
def test_frontend_dependency_and_build_state_contracts_are_deterministic() -> None:
    launcher = launcher_source()
    inputs = function_body(launcher, "Get-FrontendBuildInputFiles", "Get-Sha256Text")
    sync = function_body(launcher, "Sync-Dependencies", "Invoke-FrontendBuild")
    build = function_body(launcher, "Invoke-FrontendBuild", "Invoke-FrontendRebuild")
    ensure = function_body(launcher, "Ensure-FrontendBuildCurrent", "Sync-Dependencies")
    atomic_writer = function_body(launcher, "Write-JsonFileAtomically", "Read-FrontendBuildState")
    build_state_check = function_body(
        launcher, "Test-FrontendBuildCurrent", "Ensure-FrontendBuildCurrent"
    )
    relative_path = function_body(launcher, "Get-RepositoryRelativePath", "Get-Sha256Text")
    sha256_file = function_body(launcher, "Get-Sha256File", "Get-FrontendFingerprintForFiles")
    fingerprint = function_body(
        launcher, "Get-FrontendFingerprintForFiles", "Get-FrontendBuildFingerprint"
    )

    for required_input in (
        "angular.json",
        "tsconfig.json",
        "tsconfig.app.json",
        "package.json",
        "package-lock.json",
    ):
        assert required_input in inputs
    assert "Join-Path $script:ClientDir 'src'" in inputs
    assert "*.test.*" in inputs and "*.spec.*" in inputs
    assert "e2e" not in inputs
    assert "playwright.config.ts" not in inputs
    assert "configurations" not in inputs
    assert "Get-FrontendDependencyFingerprint" in sync
    assert sync.index("& $npm ci") < sync.index("Write-FrontendDependencyState")
    assert build.index("FrontendDistIndex") < build.index("Write-FrontendBuildState")
    assert ensure.index("Test-FrontendBuildCurrent") < ensure.index("Invoke-FrontendBuild")
    assert "missing, incomplete, or stale" in ensure
    assert "Ensure-FrontendBuildCurrent -Force:$RebuildFrontend" in launcher
    assert "$state.artifacts" in build_state_check
    assert "::Replace" in atomic_writer and ".bak" in atomic_writer
    assert "TryParse" in build_state_check
    assert "MakeRelativeUri" in relative_path
    assert "[System.IO.Path]::GetRelativePath" not in launcher
    assert "[System.IO.File]::OpenRead($Path)" in sha256_file
    assert "$sha256.ComputeHash($stream)" in sha256_file
    assert "$stream.Dispose()" in sha256_file and "$sha256.Dispose()" in sha256_file
    assert "Get-FileHash" not in fingerprint


###############################################################################
def test_launcher_keeps_explicit_build_ownership_and_never_reintroduces_always_rebuild() -> None:
    launcher = launcher_source()
    install = function_body(launcher, "Invoke-Install", "Invoke-DatabaseInitialization")
    rebuild = function_body(launcher, "Invoke-FrontendRebuild", "Ensure-PlaywrightBrowser")

    assert "Invoke-FrontendBuild" in install
    assert "Invoke-FrontendBuild" in rebuild
    assert rebuild.index("Test-FrontendDependenciesReady") < rebuild.index("Invoke-FrontendBuild")
    assert "ALWAYS_REBUILD" not in launcher


###############################################################################
def test_launcher_routes_generated_data_to_the_canonical_cache_root() -> None:
    launcher = launcher_source()
    environment = function_body(launcher, "Set-LauncherEnvironment", "Invoke-DownloadAndExtract")
    clear_cache = function_body(launcher, "Invoke-ClearApplicationCache", "Confirm-LauncherAction")
    test_suite = function_body(launcher, "Invoke-TestSuite", "Get-GitCommand")

    assert "$script:CacheDir = Join-Path $script:RuntimeDir 'cache'" in launcher
    assert "RuntimeCacheDir" not in launcher
    assert "app\\tests\\cache" not in launcher
    assert "$env:PYTHONPYCACHEPREFIX = $script:PythonBytecodeCacheDir" in environment
    assert "$env:RUFF_CACHE_DIR = $script:RuffCacheDir" in environment
    assert "$env:PLAYWRIGHT_BROWSERS_PATH = $script:PlaywrightBrowsersDir" in environment
    assert "Invoke-LauncherCleanupAction -Operation 'ClearCache'" in clear_cache
    assert "[switch]$DryRun" in launcher
    assert "launcher_cleanup.psm1" in launcher
    assert "Set-LauncherEnvironment" not in clear_cache
    assert "Ensure-PlaywrightBrowser" in test_suite
    assert "playwright install chromium" in launcher


###############################################################################
def test_launcher_uses_configurable_repository_resource_root() -> None:
    launcher = launcher_source()
    initialization = function_body(
        launcher, "Initialize-ResourcePaths", "Get-ConfiguredDatabasePath"
    )
    database_configuration = function_body(
        launcher, "Get-ConfiguredDatabasePath", "Get-UserDataTargets"
    )

    assert "$script:ResourceDir = Join-Path $script:RepoRoot 'data'" in launcher
    assert "[string]$ResourcesDir = ''" in launcher
    assert "$env:NEURO_WEAVE_RESOURCES_DIR = $ResourcesDir" in launcher
    assert (
        "Resolve-ConfiguredPath -Name 'NEURO_WEAVE_RESOURCES_DIR' -Default 'data'" in initialization
    )
    assert (
        "$script:BackendInstallState = Join-Path $script:UserDataRuntimeDir 'backend-installation.json'"
        in initialization
    )
    assert (
        "$script:DatabaseConfigPath = Join-Path $script:ResourceDir 'database-config.json'"
        in initialization
    )
    assert "ConvertFrom-Json" in database_configuration
    assert "database*.db" not in launcher
    assert "EnvironmentFile" in launcher
    assert "DATABASE_SQLITE_PATH" not in launcher
    assert "NEURO_WEAVE_EXPORT_ROOT" not in launcher
    assert "NEURO_WEAVE_LOG_FILE" not in launcher
    assert "NEURO_WEAVE_ML_JOB_ROOT" not in launcher
    assert "app" + "/resources" not in launcher


###############################################################################
def test_launcher_cleanup_plans_exact_paths_and_preserves_standard_uninstall_data() -> None:
    launcher = launcher_source()
    repository_root = Path(__file__).resolve().parents[2]
    cleanup_module = (repository_root / "app" / "scripts" / "launcher_cleanup.psm1").read_text(
        encoding="utf-8"
    )
    paths = function_body(launcher, "Get-LauncherCleanupPaths", "Invoke-LauncherCleanupAction")
    cleanup_action = function_body(
        launcher, "Invoke-LauncherCleanupAction", "Invoke-RemoveApplicationLogs"
    )
    uninstall_start = launcher.index("function Invoke-UninstallApplication {")
    uninstall = launcher[
        uninstall_start : launcher.index("# Non-interactive action dispatch", uninstall_start)
    ]

    assert "PlaywrightResults" in paths
    assert "ConfiguredLogFile" in paths
    assert "Invoke-NwCleanupPlan -Plan $plan -DryRun" in cleanup_action
    assert "Permanently remove the listed application data and settings?" in launcher
    assert "application log file" in cleanup_module
    assert "symbolic link or junction" in cleanup_module
    assert "settings/.env" not in uninstall
    assert "Remove-NwTargetSafely" in cleanup_module


###############################################################################
def test_start_batch_uses_supported_host_and_menu_is_maintenance_only() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    launcher = launcher_source()
    menu = function_body(launcher, "Get-LauncherMenuEntries", "Write-MenuOption")

    assert "[switch]$Launch" in launcher
    assert "if ($Launch)" in launcher
    assert "Label = 'Launch application'" not in menu
    assert "Key = 'Install'" in menu
    dispatch_start = launcher.index("# Non-interactive action dispatch")
    menu_start = launcher.index("function Wait-ForMenuReturn")
    assert "'Launch' { Invoke-Launch }" in launcher[dispatch_start:menu_start]
    menu_loop_start = launcher.index(
        "while ($true) {", launcher.index("function Show-LauncherMenu")
    )
    assert "'Launch' { Invoke-Launch }" not in launcher[menu_loop_start:]

    wrapper = (repository_root / "start_on_windows.bat").read_text(encoding="utf-8")
    assert "pwsh.exe" in wrapper
    assert "setup_and_maintenance.ps1" in wrapper
    assert "-Launch" in wrapper
