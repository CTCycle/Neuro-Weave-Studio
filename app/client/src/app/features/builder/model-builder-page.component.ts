// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, HostListener, computed, effect, inject, input, signal, untracked, viewChild, type ElementRef } from '@angular/core'
import { Router } from '@angular/router'
import { LucideFileText, LucideHammer, LucideLayoutGrid, LucidePlay, LucidePlus, LucideRedo2, LucideSave, LucideUndo2, LucideX } from '@lucide/angular'
import { ApiError } from '../../core/api/api-error'
import { ApiService } from '../../core/api/api.service'
import { AppResourcesService } from '../../core/state/app-resources.service'
import { preferredBackend, preferredBackendForApi } from '../../core/state/runtime-selection'
import type { ExecutionBackend, ExecutionBackendStatus, ModelGraph, ProjectDocument, ValidationResult, ValidationState } from '../../domain/types'
import { executionBackendShortLabels } from '../../domain/types'
import { sessionToGraph, type GraphEditorSession } from '../../domain/graph-mapper'
import { GraphEditorStore } from './state/graph-editor.store'
import { BuilderTabsStore, shouldReuseProjectTab, type BuilderTab, type NewBuilderTab } from './state/builder-tabs.store'
import { GraphCanvasComponent } from './components/graph-canvas.component'
import { NodeCatalogComponent } from './components/node-catalog.component'
import { PropertiesInspectorComponent } from './components/properties-inspector.component'
import { ResizableValidationRegionComponent, COLLAPSED_VALIDATION_HEIGHT, DEFAULT_VALIDATION_HEIGHT } from './components/resizable-validation-region.component'
import { ValidationPanelComponent } from './components/validation-panel.component'
import { ThemedSelectComponent, type ThemedSelectOption } from '../../shared/components/themed-select.component'
import { ModalGuardDirective } from '../../shared/components/modal-guard.directive'
import { draftSnapshot } from './state/builder-draft-snapshot'

function preferredBuilderRuntime(statuses: ExecutionBackendStatus[]): { backend: ExecutionBackend | null; kerasEnabled: boolean } {
  const kerasBackend = preferredBackendForApi(statuses, 'keras')
  if (kerasBackend) return { backend: kerasBackend, kerasEnabled: true }
  const nativeBackend = preferredBackendForApi(statuses, 'native')
  if (nativeBackend) return { backend: nativeBackend, kerasEnabled: false }
  return { backend: preferredBackend(statuses), kerasEnabled: false }
}

function projectTabInput(project: ProjectDocument, graph: GraphEditorSession): NewBuilderTab {
  return {
    projectId: project.id,
    name: project.name,
    description: project.description,
    executionBackend: project.execution_backend,
    kerasEnabled: project.keras_enabled,
    revision: project.current_revision,
    graph,
    validation: null,
    validationExpanded: false,
    validationHeight: DEFAULT_VALIDATION_HEIGHT,
    savedBaseline: draftSnapshot(project.name, project.description, project.execution_backend, project.keras_enabled, sessionToGraph(graph)),
  }
}

function untitledTabInput(executionBackend: ExecutionBackend, kerasEnabled: boolean, graph: GraphEditorSession, modelGraph: unknown): NewBuilderTab {
  return {
    projectId: null,
    name: 'Untitled model',
    description: '',
    executionBackend,
    kerasEnabled,
    revision: 1,
    graph,
    validation: null,
    validationExpanded: false,
    validationHeight: DEFAULT_VALIDATION_HEIGHT,
    savedBaseline: draftSnapshot('Untitled model', '', executionBackend, kerasEnabled, modelGraph),
  }
}

interface SaveConflict {
  tabId: string
  projectId: string
  deleted: boolean
}

const MODEL_NAME_MAX_LENGTH = 160

function copyName(name: string): string {
  const suffix = ' copy'
  return `${name.slice(0, MODEL_NAME_MAX_LENGTH - suffix.length).trimEnd()}${suffix}`
}

type DraftMetadataPatch = Partial<Pick<BuilderTab, 'name' | 'description' | 'executionBackend' | 'kerasEnabled'>>

@Component({
  selector: 'nw-model-builder-page',
  standalone: true,
  imports: [LucideFileText, LucideHammer, LucideLayoutGrid, LucidePlay, LucidePlus, LucideRedo2, LucideSave, LucideUndo2, LucideX, ThemedSelectComponent, GraphCanvasComponent, NodeCatalogComponent, PropertiesInspectorComponent, ResizableValidationRegionComponent, ValidationPanelComponent, ModalGuardDirective],
  template: `
    @if (openError(); as message) {
      <section class="page-state panel" role="alert"><span class="eyebrow">MODEL BUILDER</span><h1>This model could not be opened</h1><p>{{ message }}</p><div class="dialog-actions"><button type="button" class="secondary" (click)="retryOpen()">Try again</button>@if (activeTab()) { <button type="button" class="secondary" (click)="returnToOpenTabs()">Return to open models</button> }<button type="button" class="primary" (click)="openModels()">Back to models</button></div></section>
    } @else if (!initialized() || !activeTab()) {
      <section class="page-state panel"><span class="eyebrow">MODEL BUILDER</span><h1>{{ notice() || 'Loading authoring workspace…' }}</h1><p>Preparing the catalog, runtime profile, and isolated editor session.</p></section>
    } @else {
      <div class="builder-page" [class.is-full-canvas]="fullCanvas()">
        <section class="builder-toolbar panel">
          <div class="builder-toolbar-heading" [class.is-dirty]="dirty()"><span class="eyebrow">MODEL BUILDER</span><span class="builder-badge" aria-live="polite"><svg lucideHammer [size]="11"></svg><span>{{ busy() ? 'Saving…' : dirty() ? 'Drafting' : 'Saved' }}</span></span></div>
          <div class="builder-identity"><input class="project-title" aria-label="Model name" maxlength="160" [value]="name()" (input)="updateDraftMetadata({ name: $any($event.target).value })" placeholder="Untitled model" /><div class="description-control" #descriptionControl><button type="button" class="toolbar-description" [class.has-description]="description()" [attr.aria-expanded]="descriptionOpen()" aria-haspopup="dialog" (click)="toggleDescription()"><svg lucideFileText [size]="14"></svg><span>Description</span>@if (description()) { <i aria-hidden="true"></i> }</button>@if (descriptionOpen()) { <div class="description-popover" role="dialog" aria-label="Model description editor"><div class="description-popover-heading"><div><span class="eyebrow">MODEL METADATA</span><strong>Description</strong></div><button type="button" class="popover-close" (click)="cancelDescription()" aria-label="Close description editor"><svg lucideX [size]="14"></svg></button></div><textarea #descriptionInput [value]="descriptionDraft()" (input)="descriptionDraft.set($any($event.target).value)" maxlength="2000" placeholder="Describe the model purpose, inputs, or expected outputs." aria-label="Model description"></textarea><div class="description-popover-footer"><small>{{ descriptionDraft().length }}/2000</small><div><button type="button" class="secondary" (click)="cancelDescription()">Cancel</button>@if (description() || descriptionDraft()) { <button type="button" class="secondary danger-text" (click)="clearDescription()">Clear</button> }<button type="button" class="primary" (click)="saveDescription()">Save</button></div></div></div> }</div></div>
          <div class="builder-target"><span>Backend</span><nw-themed-select ariaLabel="Execution backend" [options]="backendSelectOptions" [value]="backend()" (valueChange)="selectBackend($event)"></nw-themed-select></div><label class="toolbar-toggle" title="Optional Keras API layer over the selected native backend."><span>Enable Keras</span><input type="checkbox" aria-label="Enable Keras" [checked]="kerasEnabled()" (change)="updateDraftMetadata({ kerasEnabled: $any($event.target).checked })" /><strong>{{ kerasEnabled() ? 'On' : 'Off' }}</strong></label>
          <div class="builder-history"><button type="button" title="Undo" aria-label="Undo" (click)="store.undo()" [disabled]="!store.canUndo()"><svg lucideUndo2 [size]="14"></svg></button><button type="button" title="Redo" aria-label="Redo" (click)="store.redo()" [disabled]="!store.canRedo()"><svg lucideRedo2 [size]="14"></svg></button></div><div class="builder-actions"><button class="secondary" type="button" aria-label="Validate" (click)="validate()" [disabled]="busy() || validationBusy() || hasInvalidParameters()"><svg lucideLayoutGrid [size]="14"></svg><span class="action-label">{{ validationBusy() ? 'Checking…' : 'Validate' }}</span></button><button class="primary" type="button" aria-label="Save model" (click)="save()" [disabled]="busy() || hasInvalidParameters()"><svg lucideSave [size]="14"></svg><span class="action-label">{{ busy() ? 'Saving…' : 'Save model' }}</span></button>@if (activeTab()?.projectId) { <button class="secondary" type="button" aria-label="Open workspace" (click)="openWorkspace()" [disabled]="busy()"><svg lucidePlay [size]="14"></svg><span class="action-label">Open workspace</span></button> }</div>
        </section>
        <div class="builder-mobile-actions" aria-label="Builder panels"><button #catalogToggle type="button" [class.active]="mobilePanel() === 'catalog'" [attr.aria-expanded]="mobilePanel() === 'catalog'" aria-controls="builder-catalog-drawer" (click)="togglePanel('catalog')">Catalog</button><button #inspectorToggle type="button" [class.active]="mobilePanel() === 'inspector'" [attr.aria-expanded]="mobilePanel() === 'inspector'" aria-controls="builder-inspector-drawer" (click)="togglePanel('inspector')">Inspector</button></div>
        <div class="builder-workspace-grid"><div id="builder-catalog-drawer" class="drawer-slot builder-catalog" [nwModalGuard]="mobilePanel() === 'catalog'" [class.is-open]="mobilePanel() === 'catalog'" (click)="closeMobilePanel()"><nw-node-catalog [executionBackend]="backend()" [kerasEnabled]="kerasEnabled()" [mobileOpen]="mobilePanel() === 'catalog'" (close)="closeMobilePanel()"></nw-node-catalog></div><section id="builder-editor-workspace" class="builder-center-workspace"><nav class="model-tab-bar panel" aria-label="Open models"><div class="model-tab-list" role="tablist" aria-label="Model editor tabs">@for (tab of tabs(); track tab.id) { <div class="model-tab" [class.active]="tab.id === activeTabId()"><button type="button" role="tab" class="model-tab-select" [attr.aria-selected]="tab.id === activeTabId()" title="Open {{ tab.name || 'Untitled model' }}" (click)="switchTab(tab.id)"><span class="model-tab-status" [class.dirty]="tab.dirty">{{ tab.dirty ? '●' : '○' }}</span><span class="model-tab-name">{{ tab.name || 'Untitled model' }}</span><small>{{ tab.projectId ? 'r' + tab.revision : 'draft' }}</small></button><button type="button" class="model-tab-close" [attr.aria-label]="'Close ' + (tab.name || 'Untitled model')" (click)="requestCloseTab(tab.id)"><svg lucideX [size]="14"></svg></button></div> }</div><button type="button" class="model-tab-new" [disabled]="!canOpenTab()" [attr.aria-label]="canOpenTab() ? 'New model' : 'Maximum of eight model tabs open'" (click)="openNewTab()"><svg lucidePlus [size]="15"></svg><span class="action-label">New model</span></button></nav><nw-graph-canvas [modelName]="name()" [dirty]="dirty()" [busy]="busy()" [executionBackend]="backend()" [kerasEnabled]="kerasEnabled()" [validation]="validation()" [fullCanvas]="fullCanvas()" [inspectionProjectId]="activeTab()?.projectId ?? null" [inspectionRevision]="projectRevision()" [inspectionEnabled]="inspectionEnabled()" [inspectionDisabledReason]="inspectionDisabledReason()" (enterFocus)="fullCanvas.set(true)" (exitFocus)="fullCanvas.set(false)" (save)="save()" (resetRequested)="requestResetCanvas()"></nw-graph-canvas><nw-resizable-validation-region [expanded]="validationExpanded()" [height]="validationHeight()" (heightChange)="updateActiveTab({ validationHeight: $event })"><nw-validation-panel [result]="validation()" [state]="validationState()" [expanded]="validationExpanded()" (expandedChange)="updateActiveTab({ validationExpanded: $event })"></nw-validation-panel></nw-resizable-validation-region></section><div id="builder-inspector-drawer" class="drawer-slot builder-inspector" [nwModalGuard]="mobilePanel() === 'inspector'" [class.is-open]="mobilePanel() === 'inspector'" (click)="closeMobilePanel()"><nw-properties-inspector [executionBackend]="backend()" [kerasEnabled]="kerasEnabled()" [mobileOpen]="mobilePanel() === 'inspector'" (close)="closeMobilePanel()"></nw-properties-inspector></div></div>
        @if (leaveNavigation()) { <div class="dialog-backdrop" nwModalGuard><section class="confirm-dialog panel" role="dialog" aria-modal="true" aria-labelledby="leave-builder-title"><span class="eyebrow">UNSAVED CHANGES</span><h2 id="leave-builder-title">Leave the Model Builder?</h2><p>{{ dirtyTabCount() === 1 ? 'One model tab has unsaved changes.' : dirtyTabCount() + ' model tabs have unsaved changes.' }} Leave and discard them?</p><div class="dialog-actions"><button type="button" class="secondary" (click)="stayOnBuilder()">Stay</button><button type="button" class="primary" (click)="discardAndLeave()">Discard changes</button></div></section></div> } @if (pendingCloseTabId()) { <div class="dialog-backdrop" nwModalGuard><section class="confirm-dialog panel" role="dialog" aria-modal="true" aria-labelledby="close-tab-title"><span class="eyebrow">UNSAVED TAB</span><h2 id="close-tab-title">Close this model tab?</h2><p>Its architecture edits have not been saved. Close and discard them?</p><div class="dialog-actions"><button type="button" class="secondary" (click)="pendingCloseTabId.set(null)">Keep tab</button><button type="button" class="primary" (click)="confirmCloseTab()">Close tab</button></div></section></div> } @if (saveConflict(); as conflict) { <div class="dialog-backdrop" nwModalGuard><section class="confirm-dialog panel" role="dialog" aria-modal="true" aria-labelledby="save-conflict-title" [attr.aria-busy]="busy()"><span class="eyebrow">SAVE BLOCKED</span><h2 id="save-conflict-title">{{ conflict.deleted ? 'This model was deleted' : 'A newer version was saved elsewhere' }}</h2><p>{{ conflict.deleted ? 'The saved model no longer exists. Your draft is still here. Save it as a new model to keep it.' : 'Saving now would overwrite changes made in another window. Your draft is still here. Save it as a new model, or discard it and load the saved version.' }}</p><div class="dialog-actions"><button type="button" class="secondary" (click)="saveConflict.set(null)" [disabled]="busy()">Keep editing</button>@if (!conflict.deleted) { <button type="button" class="secondary" (click)="reloadSavedVersion()" [disabled]="busy()">Discard draft and reload</button> }<button type="button" class="primary" (click)="saveConflictAsNewModel()" [disabled]="busy()">Save as new model</button></div></section></div> } @if (resetCanvasOpen()) { <div class="dialog-backdrop" nwModalGuard><section class="confirm-dialog panel" role="dialog" aria-modal="true" aria-labelledby="reset-canvas-title"><span class="eyebrow">DESTRUCTIVE ACTION</span><h2 id="reset-canvas-title">Reset this canvas?</h2><p>All nodes and connections will be removed from this draft. You can undo this until the tab is closed.</p><div class="dialog-actions"><button type="button" class="secondary" (click)="resetCanvasOpen.set(false)">Cancel</button><button type="button" class="primary danger-action" (click)="confirmResetCanvas()">Reset canvas</button></div></section></div> } @if (notice()) { <button class="notice builder-notice" type="button" [style.bottom.px]="noticeBottom()" (click)="notice.set(null)">{{ notice() }}</button> }
      </div>
    }
  `,
})
export class ModelBuilderPageComponent {
  readonly modelId = input<string | undefined>()
  readonly resources = inject(AppResourcesService)
  readonly store = inject(GraphEditorStore)
  private readonly tabsStore = inject(BuilderTabsStore)
  private readonly api = inject(ApiService)
  private readonly router = inject(Router)
  readonly tabs = this.tabsStore.tabs
  readonly activeTabId = this.tabsStore.activeTabId
  readonly canOpenTab = this.tabsStore.canOpenTab
  readonly activeTab = computed(() => this.tabs().find((tab) => tab.id === this.activeTabId()) ?? null)
  readonly dirtyTabCount = computed(() => this.tabs().filter((tab) => tab.dirty).length)
  readonly name = signal('Untitled model')
  readonly description = signal('')
  readonly descriptionDraft = signal('')
  readonly descriptionOpen = signal(false)
  readonly backend = signal<ExecutionBackend>('pytorch')
  readonly kerasEnabled = signal(true)
  readonly projectRevision = signal<number | null>(null)
  readonly validation = signal<ValidationResult | null>(null)
  readonly validationState = signal<ValidationState>('not-run')
  readonly validationExpanded = signal(false)
  readonly validationHeight = signal(DEFAULT_VALIDATION_HEIGHT)
  readonly busy = signal(false)
  readonly validationBusy = signal(false)
  readonly notice = signal<string | null>(null)
  readonly mobilePanel = signal<'catalog' | 'inspector' | null>(null)
  readonly fullCanvas = signal(false)
  /** Keeps notices above the validation panel, so they never cover its toggle or findings. */
  readonly noticeBottom = computed(() => this.fullCanvas() ? 18 : (this.validationExpanded() ? this.validationHeight() : COLLAPSED_VALIDATION_HEIGHT) + 28)
  readonly initialized = signal(false)
  readonly openError = signal<string | null>(null)
  readonly saveConflict = signal<SaveConflict | null>(null)
  readonly leaveNavigation = signal<string | null>(null)
  readonly pendingCloseTabId = signal<string | null>(null)
  readonly resetCanvasOpen = signal(false)
  readonly backendOptions = Object.entries(executionBackendShortLabels) as [ExecutionBackend, string][]
  readonly backendSelectOptions: ThemedSelectOption[] = this.backendOptions.map(([value, label]) => ({ value, label }))
  inspectionEnabled(): boolean {
    const tab = this.activeTab()
    return Boolean(tab?.projectId && !tab.dirty && this.validation()?.valid && this.validationState() === 'ready' && this.projectRevision() === tab.revision)
  }
  inspectionDisabledReason(): string {
    const tab = this.activeTab()
    if (!tab?.projectId || tab.dirty) return 'Save and validate this revision before inspecting.'
    if (this.projectRevision() !== tab.revision) return 'The saved revision changed. Reload and validate before inspecting.'
    if (!this.validation()?.valid || this.validationState() !== 'ready') return 'Save and validate this revision before inspecting.'
    return 'Tensor inspection is unavailable for this model.'
  }
  private initializedKey: string | null = null
  private allowNextNavigation = false
  private loadSequence = 0
  private lastGraphRevision: number | null = null
  private validationRequest = 0
  private validationTimer: ReturnType<typeof setTimeout> | null = null
  private restoringTab = false
  private destroyed = false
  private readonly descriptionControl = viewChild<ElementRef<HTMLElement>>('descriptionControl')
  private readonly catalogToggle = viewChild<ElementRef<HTMLButtonElement>>('catalogToggle')
  private readonly inspectorToggle = viewChild<ElementRef<HTMLButtonElement>>('inspectorToggle')
  private readonly propertiesInspector = viewChild(PropertiesInspectorComponent)

  constructor() {
    inject(DestroyRef).onDestroy(() => { this.destroyed = true; this.clearValidationTimer() })
    void this.resources.loadCatalog()
    void this.resources.loadRuntimeMetadata()
    effect(() => {
      this.store.setManifests(this.resources.manifests())
      const id = this.modelId()
      const routeKey = id ? `project:${id}` : 'new'
      if (!this.resources.catalogReady() || routeKey === this.initializedKey) return
      this.initializedKey = routeKey
      void this.initialize(id, ++this.loadSequence)
    })
    effect(() => {
      const revision = this.store.graphRevision()
      if (this.restoringTab || !this.initialized() || !this.activeTabId()) {
        this.lastGraphRevision = revision
        return
      }
      if (this.lastGraphRevision === null) {
        this.lastGraphRevision = revision
        return
      }
      if (revision === this.lastGraphRevision) return
      this.lastGraphRevision = revision
      this.invalidateValidation('Graph changed. Checking the updated architecture…')
      this.scheduleValidation()
    })
    effect(() => {
      const activeId = this.activeTabId()
      this.store.draftRevision()
      this.store.modelConfiguration()
      this.store.exportSettings()
      this.store.futureTrainingConfiguration()
      const metadata = { name: this.name(), description: this.description(), executionBackend: this.backend(), kerasEnabled: this.kerasEnabled() }
      if (!this.initialized() || !activeId) return
      const current = untracked(() => this.tabsStore.tabs().find((tab) => tab.id === activeId))
      if (!current) return
      const graph = untracked(() => this.store.captureEditorSession())
      const dirty = current.savedBaseline !== draftSnapshot(metadata.name, metadata.description, metadata.executionBackend, metadata.kerasEnabled, untracked(() => this.store.toGraph()))
      this.tabsStore.updateTab(activeId, { ...metadata, graph, dirty })
    })
  }

  dirty(): boolean { return this.activeTab()?.dirty ?? false }
  hasInvalidParameters(): boolean { return this.propertiesInspector()?.hasInvalidParameters() ?? false }

  private async initialize(modelId: string | undefined, sequence: number): Promise<void> {
    this.initialized.set(false)
    this.openError.set(null)
    this.saveConflict.set(null)
    this.notice.set(null)
    const existing = modelId
      ? this.tabsStore.tabs().find((tab) => tab.projectId === modelId)
      : this.tabsStore.tabs().find((tab) => tab.id === this.tabsStore.activeTabId() && tab.projectId === null)
    if (existing && !modelId) { this.restoreTab(existing); this.tabsStore.focusTab(existing.id); this.initialized.set(true); return }
    if (existing?.dirty) { this.restoreTab(existing); this.tabsStore.focusTab(existing.id); this.initialized.set(true); return }
    if (!existing && !this.canOpenTab()) {
      const active = this.tabsStore.tabs().find((tab) => tab.id === this.tabsStore.activeTabId())
      if (active) this.restoreTab(active)
      this.notice.set('Eight model tabs are already open. Close a tab before opening another model.')
      this.initialized.set(true)
      return
    }
    if (!modelId) {
      const runtime = preferredBuilderRuntime(this.resources.backendStatuses())
      if (!runtime.backend) {
        this.openError.set('No operational execution backend is available for a new model.')
        return
      }
      this.store.reset()
      const graph = this.store.captureEditorSession()
      const tabId = this.tabsStore.openTab(untitledTabInput(runtime.backend, runtime.kerasEnabled, graph, this.store.toGraph()))
      this.restoreTab(this.tabsStore.tabs().find((tab) => tab.id === tabId) as BuilderTab)
      this.initialized.set(true)
      return
    }
    try {
      const project = await this.api.getProject(modelId)
      if (sequence !== this.loadSequence) return
      if (existing && shouldReuseProjectTab(existing, project.current_revision)) {
        this.restoreTab(existing)
        this.tabsStore.focusTab(existing.id)
        this.initialized.set(true)
        return
      }
      this.store.replaceGraph(project)
      const graph = this.store.captureEditorSession()
      const nextTab = projectTabInput(project, graph)
      const tabId = existing
        ? (this.tabsStore.updateTab(existing.id, nextTab), existing.id)
        : this.tabsStore.openTab(nextTab)
      this.restoreTab(this.tabsStore.tabs().find((tab) => tab.id === tabId) as BuilderTab)
      this.initialized.set(true)
    } catch (reason) {
      if (sequence !== this.loadSequence) return
      // Leave the page uninitialized so another open tab is neither shown nor overwritten in its place.
      if (existing && reason instanceof ApiError && reason.status === 404) this.tabsStore.closeTab(existing.id)
      this.openError.set(reason instanceof Error ? reason.message : String(reason))
    }
  }

  retryOpen(): void { void this.initialize(this.modelId(), ++this.loadSequence) }
  openModels(): void { void this.router.navigateByUrl('/models') }
  returnToOpenTabs(): void {
    const tab = this.activeTab()
    if (!tab) return
    this.openError.set(null)
    this.showTab(tab)
    this.initialized.set(true)
  }

  private restoreTab(tab: BuilderTab): void {
    this.restoringTab = true
    this.clearValidationTimer()
    this.validationRequest += 1
    this.validationBusy.set(false)
    try {
      this.store.restoreEditorSession(tab.graph)
      this.store.setExecutionProfile(tab.executionBackend, tab.kerasEnabled)
      this.name.set(tab.name)
      this.description.set(tab.description)
      this.descriptionDraft.set(tab.description)
      this.backend.set(tab.executionBackend)
      this.kerasEnabled.set(tab.kerasEnabled)
      this.projectRevision.set(tab.projectId ? tab.revision : null)
      this.validation.set(tab.validation)
      this.store.applyShapeSummaries(tab.validation?.shape_summaries ?? [])
      this.validationState.set(tab.validation ? (tab.validation.valid ? 'ready' : 'blocked') : 'not-run')
      this.validationExpanded.set(tab.validationExpanded)
      this.validationHeight.set(tab.validationHeight)
      this.lastGraphRevision = this.store.graphRevision()
    } finally {
      this.restoringTab = false
    }
  }

  updateDraftMetadata(patch: DraftMetadataPatch): void {
    if (patch.name !== undefined) this.name.set(patch.name)
    if (patch.description !== undefined) this.description.set(patch.description)
    if (patch.executionBackend !== undefined) this.backend.set(patch.executionBackend)
    if (patch.kerasEnabled !== undefined) this.kerasEnabled.set(patch.kerasEnabled)
    if (patch.executionBackend !== undefined || patch.kerasEnabled !== undefined) {
      this.store.setExecutionProfile(patch.executionBackend ?? this.backend(), patch.kerasEnabled ?? this.kerasEnabled())
      this.invalidateValidation('Execution profile changed. Checking the updated architecture…')
      this.scheduleValidation()
    }
  }

  selectBackend(value: string): void {
    if (this.backendOptions.some(([option]) => option === value)) this.updateDraftMetadata({ executionBackend: value as ExecutionBackend })
  }

  updateActiveTab(patch: Partial<Pick<BuilderTab, 'validation' | 'validationExpanded' | 'validationHeight'>>): void {
    const id = this.activeTabId()
    if (id) {
      if (patch.validation !== undefined) this.validation.set(patch.validation)
      if (patch.validationExpanded !== undefined) this.validationExpanded.set(patch.validationExpanded)
      if (patch.validationHeight !== undefined) this.validationHeight.set(patch.validationHeight)
      this.tabsStore.updateTab(id, patch)
    }
  }

  toggleDescription(): void { if (this.descriptionOpen()) this.cancelDescription(); else { this.descriptionDraft.set(this.description()); this.descriptionOpen.set(true) } }
  saveDescription(): void { this.updateDraftMetadata({ description: this.descriptionDraft().trim() }); this.descriptionOpen.set(false) }
  clearDescription(): void { this.descriptionDraft.set(''); this.updateDraftMetadata({ description: '' }); this.descriptionOpen.set(false) }
  cancelDescription(): void { this.descriptionDraft.set(this.description()); this.descriptionOpen.set(false) }
  togglePanel(panel: 'catalog' | 'inspector'): void {
    const next = this.mobilePanel() === panel ? null : panel
    this.mobilePanel.set(next)
    if (!next) this.focusMobileToggle(panel)
  }

  closeMobilePanel(): void {
    const panel = this.mobilePanel()
    if (!panel) return
    this.mobilePanel.set(null)
    this.focusMobileToggle(panel)
  }

  private focusMobileToggle(panel: 'catalog' | 'inspector'): void {
    queueMicrotask(() => (panel === 'catalog' ? this.catalogToggle() : this.inspectorToggle())?.nativeElement.focus())
  }

  switchTab(tabId: string): void {
    if (tabId === this.activeTabId()) return
    this.syncActiveTab()
    const target = this.tabsStore.tabs().find((tab) => tab.id === tabId)
    if (target) this.showTab(target)
  }

  private showTab(tab: BuilderTab): void {
    this.restoreTab(tab)
    this.tabsStore.focusTab(tab.id)
    this.initializedKey = tab.projectId ? `project:${tab.projectId}` : 'new'
    const nextPath = tab.projectId ? `/builder/${tab.projectId}` : '/builder'
    if (this.router.url !== nextPath) void this.router.navigateByUrl(nextPath, { replaceUrl: true })
  }

  openNewTab(): void {
    if (!this.canOpenTab()) {
      this.notice.set('Eight model tabs are already open. Close a tab before opening another model.')
      return
    }
    const runtime = preferredBuilderRuntime(this.resources.backendStatuses())
    if (!runtime.backend) {
      this.notice.set('No operational execution backend is available for a new model.')
      return
    }
    this.syncActiveTab()
    this.store.reset()
    const graph = this.store.captureEditorSession()
    const tabId = this.tabsStore.openTab(untitledTabInput(runtime.backend, runtime.kerasEnabled, graph, this.store.toGraph()))
    const tab = this.tabsStore.tabs().find((item) => item.id === tabId)
    if (tab) this.restoreTab(tab)
    this.initializedKey = 'new'
    this.initialized.set(true)
    if (this.router.url !== '/builder') void this.router.navigateByUrl('/builder', { replaceUrl: true })
  }

  requestCloseTab(tabId: string): void { const tab = this.tabsStore.tabs().find((item) => item.id === tabId); if (!tab) return; if (tab.dirty) this.pendingCloseTabId.set(tabId); else this.closeTabAndNavigate(tabId) }
  confirmCloseTab(): void { const id = this.pendingCloseTabId(); this.pendingCloseTabId.set(null); if (id) this.closeTabAndNavigate(id) }

  requestResetCanvas(): void { this.resetCanvasOpen.set(true) }
  confirmResetCanvas(): void {
    this.resetCanvasOpen.set(false)
    this.store.clearCanvas()
    this.invalidateValidation('Canvas reset. Add nodes, then validate the new graph.')
  }

  private syncActiveTab(): void {
    const id = this.activeTabId();
    if (!id) return
    const current = this.tabsStore.tabs().find((tab) => tab.id === id)
    if (!current) return
    const graph = this.store.captureEditorSession()
    this.tabsStore.updateTab(id, { graph, name: this.name(), description: this.description(), executionBackend: this.backend(), kerasEnabled: this.kerasEnabled(), dirty: current.savedBaseline !== draftSnapshot(this.name(), this.description(), this.backend(), this.kerasEnabled(), this.store.toGraph()) })
  }

  private closeTabAndNavigate(tabId: string): void {
    const wasActive = this.activeTabId() === tabId
    if (wasActive) this.syncActiveTab()
    this.tabsStore.closeTab(tabId)
    if (!wasActive) return
    const next = this.tabsStore.tabs().find((tab) => tab.id === this.activeTabId())
    if (next) this.showTab(next)
    else this.openNewTab()
  }

  private clearValidationTimer(): void {
    if (this.validationTimer !== null) {
      clearTimeout(this.validationTimer)
      this.validationTimer = null
    }
  }

  private invalidateValidation(message?: string): void {
    this.validationRequest += 1
    this.validationBusy.set(false)
    this.validation.set(null)
    this.store.applyShapeSummaries([])
    this.validationState.set(this.initialized() ? 'stale' : 'not-run')
    this.updateActiveTab({ validation: null })
    if (message) this.notice.set(message)
  }

  private scheduleValidation(): void {
    if (!this.initialized() || !this.activeTabId()) return
    this.clearValidationTimer()
    this.validationState.set('stale')
    this.validationTimer = setTimeout(() => {
      this.validationTimer = null
      void this.validate()
    }, 350)
  }

  async validate(): Promise<void> {
    if (!this.initialized() || !this.activeTabId()) return
    if (this.hasInvalidParameters()) { this.notice.set('Fix invalid parameter values before validating the model graph.'); return }
    this.clearValidationTimer()
    const requestId = ++this.validationRequest
    const graphRevision = this.store.graphRevision()
    const tabId = this.activeTabId()
    const backend = this.backend()
    const kerasEnabled = this.kerasEnabled()
    this.validationBusy.set(true)
    this.validationState.set('checking')
    this.validation.set(null)
    this.store.applyShapeSummaries([])
    this.updateActiveTab({ validation: null })
    this.notice.set('Checking graph topology, parameters, and tensor shapes…')
    try {
      const result = await this.api.validate(this.store.toGraph(), backend, kerasEnabled)
      const current = requestId === this.validationRequest
        && graphRevision === this.store.graphRevision()
        && tabId === this.activeTabId()
        && backend === this.backend()
        && kerasEnabled === this.kerasEnabled()
      if (!current) return
      this.validation.set(result)
      this.store.applyShapeSummaries(result.shape_summaries, graphRevision)
      this.validationState.set(result.valid ? 'ready' : 'blocked')
      this.updateActiveTab({ validation: result })
      this.notice.set(result.valid ? 'Model graph is valid.' : 'Model graph has blocking findings.')
    } catch (reason) {
      const current = requestId === this.validationRequest && tabId === this.activeTabId()
      if (!current) return
      this.validationState.set('error')
      this.notice.set(`Validation failed: ${reason instanceof Error ? reason.message : String(reason)}`)
    } finally {
      if (requestId === this.validationRequest) this.validationBusy.set(false)
    }
  }

  async save(options: { asNew?: string } = {}): Promise<void> {
    if (this.busy()) return
    this.syncActiveTab()
    const tab = this.activeTab()
    if (!tab) return
    if (this.hasInvalidParameters()) { this.notice.set('Fix invalid parameter values before saving the model.'); return }
    const projectId = options.asNew === undefined ? tab.projectId : null
    if (projectId && !tab.dirty) { this.notice.set('No changes to save.'); return }
    const graph = sessionToGraph(tab.graph)
    const payload = { name: (options.asNew ?? tab.name).trim() || 'Untitled model', description: tab.description, execution_backend: tab.executionBackend, keras_enabled: tab.kerasEnabled, graph }
    this.busy.set(true)
    try {
      const project = projectId ? await this.api.updateProject(projectId, { ...payload, expected_revision: tab.revision }) : await this.api.createProject(payload)
      this.saveConflict.set(null)
      const { active, dirty } = this.recordSaved(tab, project, graph)
      await this.resources.refreshProjects()
      const saved = `Saved revision ${project.current_revision}.`
      if (!active) this.notice.set(`${project.name}: ${saved}`)
      else this.notice.set(dirty ? `${saved} Changes made while saving are not saved yet.` : `${saved} Open the model workspace to compile or run functional validation.`)
      if (!projectId && this.isShowing(tab.id)) {
        this.initializedKey = `project:${project.id}`
        await this.router.navigate(['/builder', project.id], { replaceUrl: true })
      }
    } catch (reason) {
      if (projectId && reason instanceof ApiError && (reason.status === 409 || reason.status === 404)) {
        if (this.isShowing(tab.id)) this.saveConflict.set({ tabId: tab.id, projectId, deleted: reason.status === 404 })
        this.notice.set(`${tab.name} was not saved: ${reason.message}`)
      } else {
        this.notice.set(`Save failed: ${reason instanceof Error ? reason.message : String(reason)}`)
      }
    } finally { this.busy.set(false) }
  }

  /** Apply a completed save to the tab it was started from, keeping any edits made while the request was running. */
  private recordSaved(sent: BuilderTab, project: ProjectDocument, graph: ModelGraph): { active: boolean; dirty: boolean } {
    const active = this.isShowing(sent.id)
    if (active) this.syncActiveTab()
    const latest = this.tabsStore.tabs().find((tab) => tab.id === sent.id)
    if (!latest) return { active, dirty: false }
    const name = latest.name === sent.name ? project.name : latest.name
    const savedBaseline = draftSnapshot(project.name, project.description, project.execution_backend, project.keras_enabled, graph)
    const dirty = savedBaseline !== draftSnapshot(name, latest.description, latest.executionBackend, latest.kerasEnabled, sessionToGraph(latest.graph))
    this.tabsStore.updateTab(sent.id, { projectId: project.id, revision: project.current_revision, name, savedBaseline, dirty })
    if (active) {
      this.name.set(name)
      this.projectRevision.set(project.current_revision)
    }
    return { active, dirty }
  }

  private isShowing(tabId: string): boolean { return !this.destroyed && this.activeTabId() === tabId }

  saveConflictAsNewModel(): void {
    const conflict = this.saveConflict()
    if (!conflict || !this.isShowing(conflict.tabId)) return
    const name = this.name().trim() || 'Untitled model'
    void this.save({ asNew: conflict.deleted ? name : copyName(name) })
  }

  async reloadSavedVersion(): Promise<void> {
    const conflict = this.saveConflict()
    if (!conflict || this.busy()) return
    this.busy.set(true)
    try {
      const project = await this.api.getProject(conflict.projectId)
      if (!this.isShowing(conflict.tabId)) return
      this.store.replaceGraph(project)
      this.tabsStore.updateTab(conflict.tabId, { ...projectTabInput(project, this.store.captureEditorSession()), dirty: false })
      this.restoreTab(this.tabsStore.tabs().find((tab) => tab.id === conflict.tabId) as BuilderTab)
      this.saveConflict.set(null)
      this.notice.set(`Loaded saved revision ${project.current_revision}.`)
    } catch (reason) {
      this.notice.set(`Reload failed: ${reason instanceof Error ? reason.message : String(reason)}`)
    } finally { this.busy.set(false) }
  }

  openWorkspace(): void { const id = this.activeTab()?.projectId; if (id) void this.router.navigate(['/models', id]) }

  canDeactivate(nextUrl = ''): boolean {
    if (this.allowNextNavigation) { this.allowNextNavigation = false; return true }
    if (nextUrl.startsWith('/builder') || this.dirtyTabCount() === 0) return true
    this.leaveNavigation.set(nextUrl)
    return false
  }

  stayOnBuilder(): void { this.leaveNavigation.set(null) }
  discardAndLeave(): void {
    const target = this.leaveNavigation()
    if (!target) return
    for (const tab of this.tabsStore.tabs().filter((item) => item.dirty)) this.tabsStore.closeTab(tab.id)
    this.leaveNavigation.set(null)
    this.allowNextNavigation = true
    void this.router.navigateByUrl(target)
  }

  @HostListener('window:beforeunload', ['$event'])
  protectBeforeUnload(event: BeforeUnloadEvent): void { if (!this.dirtyTabCount()) return; event.preventDefault(); event.returnValue = '' }

  @HostListener('document:pointerdown', ['$event'])
  closeDescriptionOnOutsideClick(event: PointerEvent): void { const control = this.descriptionControl()?.nativeElement; if (this.descriptionOpen() && control && event.target instanceof Node && !control.contains(event.target)) this.cancelDescription() }

  @HostListener('document:keydown', ['$event'])
  closeOnEscape(event: KeyboardEvent): void { if (event.key !== 'Escape') return; if (this.saveConflict()) { event.preventDefault(); if (!this.busy()) this.saveConflict.set(null); return } if (this.leaveNavigation()) { event.preventDefault(); this.stayOnBuilder(); return } if (this.pendingCloseTabId()) { event.preventDefault(); this.pendingCloseTabId.set(null); return } if (this.resetCanvasOpen()) { event.preventDefault(); this.resetCanvasOpen.set(false); return } if (this.descriptionOpen()) { event.preventDefault(); this.cancelDescription(); return } if (this.mobilePanel()) { event.preventDefault(); this.closeMobilePanel(); return } if (this.fullCanvas()) { event.preventDefault(); this.fullCanvas.set(false) } }
}
