// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

import { mkdir, readFile } from 'node:fs/promises'
import path from 'node:path'
import { expect, test, type APIRequestContext, type Locator, type Page } from '@playwright/test'

test.use({ actionTimeout: 10_000 })

const evidenceDir = path.resolve(process.env['NW_VALIDATION_EVIDENCE_DIR'] ?? path.resolve(process.cwd(), '..', '..', 'assets', 'QA', 'playwright', 'model-builder'))

interface ArchitectureNode { definition: string; parameters?: Record<string, unknown>; from?: string[]; port?: string }
type Architecture = Record<string, ArchitectureNode>
interface GraphNode { id: string; definition_id: string; label: string; position: { x: number; y: number }; parameters: Record<string, unknown> }
interface GraphEdge { id: string; source_node_id: string; source_port_id: string; target_node_id: string; target_port_id: string }
interface Project { id: string; name: string; description: string; current_revision: number; execution_backend: string; keras_enabled: boolean; graph: { nodes: GraphNode[]; edges: GraphEdge[] } }

const mlp: Architecture = {
  features: { definition: 'input.tabular', parameters: { shape: [8] } },
  hidden: { definition: 'layer.dense', parameters: { units: 16, activation: 'relu' }, from: ['features'] },
  classes: { definition: 'layer.dense', parameters: { units: 3, activation: 'softmax' }, from: ['hidden'] },
  prediction: { definition: 'output.classification', from: ['classes'] },
}

const roundTripArchitectures: Array<{ name: string; nodes: Architecture; edit: { node: string; label: string; value: string; parameter: string }; shapes: Record<string, Array<number | null>> }> = [
  {
    name: 'CNN',
    nodes: {
      image: { definition: 'input.image', parameters: { shape: [16, 16, 3] } },
      convolution: { definition: 'conv.conv2d', parameters: { filters: 4, kernel_size: [3, 3], strides: [2, 2], padding: 'same' }, from: ['image'] },
      pooling: { definition: 'conv.max_pool2d', from: ['convolution'] },
      flat: { definition: 'layer.flatten', from: ['pooling'] },
      classes: { definition: 'layer.dense', parameters: { units: 3, activation: 'softmax' }, from: ['flat'] },
      prediction: { definition: 'output.classification', from: ['classes'] },
    },
    edit: { node: 'convolution', label: 'Filters', parameter: 'filters', value: '6' },
    shapes: { convolution: [null, 8, 8, 6], flat: [null, 96], prediction: [null, 3] },
  },
  {
    name: 'autoencoder',
    nodes: {
      image: { definition: 'input.image', parameters: { shape: [16, 16, 1] } },
      encoder: { definition: 'conv.conv2d', parameters: { filters: 8, kernel_size: [3, 3], strides: [2, 2], padding: 'same', activation: 'relu' }, from: ['image'] },
      latent: { definition: 'conv.conv2d', parameters: { filters: 2, kernel_size: [3, 3], strides: [2, 2], padding: 'same' }, from: ['encoder'] },
      decoder: { definition: 'conv.transposed', parameters: { filters: 8, kernel_size: [3, 3], strides: [2, 2], padding: 'same' }, from: ['latent'] },
      restored: { definition: 'conv.transposed', parameters: { filters: 1, kernel_size: [3, 3], strides: [2, 2], padding: 'same' }, from: ['decoder'] },
      reconstruction: { definition: 'output.regression', from: ['restored'] },
    },
    edit: { node: 'latent', label: 'Filters', parameter: 'filters', value: '4' },
    shapes: { latent: [null, 4, 4, 4], reconstruction: [null, 16, 16, 1] },
  },
  {
    name: 'multi-branch network',
    nodes: {
      left: { definition: 'input.tabular', parameters: { shape: [8] } },
      right: { definition: 'input.tabular', parameters: { shape: [4] } },
      narrow: { definition: 'layer.dense', parameters: { units: 4 }, from: ['left'] },
      wide: { definition: 'layer.dense', parameters: { units: 8 }, from: ['left'] },
      side: { definition: 'layer.dense', parameters: { units: 4 }, from: ['right'] },
      joined: { definition: 'math.concatenate', from: ['narrow', 'wide', 'side'], port: 'inputs' },
      score: { definition: 'output.regression', from: ['joined'] },
      classes: { definition: 'layer.dense', parameters: { units: 3, activation: 'softmax' }, from: ['wide'] },
      category: { definition: 'output.classification', from: ['classes'] },
    },
    edit: { node: 'narrow', label: 'Units', parameter: 'units', value: '6' },
    shapes: { joined: [null, 18], score: [null, 18], category: [null, 3] },
  },
]

function modelGraph(architecture: Architecture) {
  const entries = Object.entries(architecture)
  return {
    schema_version: 6,
    nodes: entries.map(([id, node], index) => ({
      id, definition_id: node.definition, definition_version: 1, label: id,
      position: { x: 48 + index * 280, y: 144 + (index % 2) * 176 }, parameters: node.parameters ?? {},
    })),
    edges: entries.flatMap(([id, node]) => (node.from ?? []).map((source, index) => ({
      id: `${id}-${index}`, source_node_id: source, source_port_id: 'output', target_node_id: id, target_port_id: node.port ?? 'input',
    }))),
  }
}

async function createProject(request: APIRequestContext, name: string, architecture: Architecture): Promise<Project> {
  const response = await request.post('/api/projects', { data: { name, description: 'Model Builder fixture', execution_backend: 'pytorch', keras_enabled: true, graph: modelGraph(architecture) } })
  expect(response.ok()).toBeTruthy()
  return response.json() as Promise<Project>
}

async function readProject(request: APIRequestContext, id: string): Promise<Project> {
  const response = await request.get(`/api/projects/${id}`)
  expect(response.ok()).toBeTruthy()
  return response.json() as Promise<Project>
}

async function deleteProjects(request: APIRequestContext, ids: Iterable<string>): Promise<void> {
  for (const id of ids) expect([204, 404]).toContain((await request.delete(`/api/projects/${id}`)).status())
}

const nodes = (page: Page): Locator => page.locator('.nw-flow-node')
const connections = (page: Page): Locator => page.locator('f-connection path.f-connection-selection')
const node = (page: Page, label: string): Locator => page.getByRole('group', { name: `Node ${label}`, exact: true })
const badge = (page: Page): Locator => page.locator('.builder-badge')
const validationState = (page: Page): Locator => page.locator('.validation-panel')

/** The Inspector control of a parameter. Its accessible name also carries the editor state, so match the visible name. */
const parameter = (page: Page, name: string): Locator => page.locator('.inspector-field').filter({ has: page.locator('span', { hasText: new RegExp(`^${name}`) }) }).locator('input, select, textarea').first()

async function openBuilder(page: Page, project: Project): Promise<void> {
  await page.goto(`/builder/${project.id}`)
  await expect(nodes(page)).toHaveCount(project.graph.nodes.length)
  await expect(connections(page)).toHaveCount(project.graph.edges.length)
  await expect(badge(page)).toContainText('Saved')
  await expect.poll(async () => page.locator('f-canvas').getAttribute('style')).not.toContain('matrix(1, 0, 0, 1, 0, 0)')
}

async function addNode(page: Page, definitionId: string, displayName: string, label: string): Promise<void> {
  const count = await nodes(page).count()
  await page.getByRole('textbox', { name: 'Search nodes' }).fill(definitionId)
  await page.locator('.catalog-item').filter({ has: page.getByText(displayName, { exact: true }) }).click()
  await expect(nodes(page)).toHaveCount(count + 1)
  await page.getByLabel('Label', { exact: true }).fill(label)
  await expect(node(page, label)).toBeVisible()
}

async function connect(page: Page, source: string, target: string, port = 'Input'): Promise<void> {
  await node(page, source).getByRole('button', { name: /^Port Output \(output\)/ }).press('Enter')
  await node(page, target).getByRole('button', { name: new RegExp(`^Port ${port} \\(input\\)`) }).press('Enter')
}

async function save(page: Page, method: 'POST' | 'PUT' = 'PUT'): Promise<Project> {
  const response = page.waitForResponse((item) => /\/api\/projects(\/[^/]+)?$/.test(new URL(item.url()).pathname) && item.request().method() === method)
  await page.getByRole('button', { name: 'Save model', exact: true }).click()
  const saved = await response
  expect(saved.ok()).toBeTruthy()
  await expect(badge(page)).toContainText('Saved')
  return saved.json() as Promise<Project>
}

test('builds a multilayer perceptron entirely through the interface', async ({ page, request }) => {
  test.setTimeout(60_000)
  const created = new Set<string>()
  const name = `Builder MLP ${Date.now()}`
  try {
    await page.goto('/builder')
    await page.getByLabel('Model name').fill(name)
    await page.getByRole('button', { name: 'Description' }).click()
    await page.getByLabel('Model description', { exact: true }).fill('Three-class classifier')
    await page.getByRole('dialog', { name: 'Model description editor' }).getByRole('button', { name: 'Save' }).click()

    await addNode(page, 'input.tabular', 'Tabular Input', 'features')
    await parameter(page, 'Shape').fill('[8]')
    await addNode(page, 'layer.dense', 'Dense / Linear', 'hidden')
    await parameter(page, 'Units').fill('16')
    await parameter(page, 'Activation').selectOption('relu')
    await addNode(page, 'layer.dense', 'Dense / Linear', 'classes')
    await parameter(page, 'Units').fill('3')
    await parameter(page, 'Activation').selectOption('softmax')
    await addNode(page, 'output.classification', 'Classification Output', 'prediction')
    await page.locator('.canvas-shell').click({ button: 'right', position: { x: 20, y: 120 } })
    await page.getByRole('menuitem', { name: 'Auto layout' }).click()

    for (const [index, [source, target]] of [['features', 'hidden'], ['hidden', 'classes'], ['classes', 'prediction']].entries()) {
      await connect(page, source!, target!)
      await expect(connections(page)).toHaveCount(index + 1)
    }
    await expect(validationState(page)).toHaveAttribute('data-validation-state', 'ready')
    await expect(node(page, 'prediction')).toContainText('? × 3')

    // Duplicate, delete and history must return to exactly the drawn network.
    await node(page, 'hidden').locator('.nw-flow-node').click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Duplicate exact' }).click()
    await expect(nodes(page)).toHaveCount(5)
    await page.getByRole('button', { name: 'Undo', exact: true }).click()
    await node(page, 'classes').locator('.nw-flow-node').click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Delete node' }).click()
    await expect(nodes(page)).toHaveCount(3)
    await expect(connections(page)).toHaveCount(1)
    await page.getByRole('button', { name: 'Undo', exact: true }).click()
    await expect(nodes(page)).toHaveCount(4)
    await expect(connections(page)).toHaveCount(3)
    await page.locator('.canvas-shell').click({ button: 'right', position: { x: 20, y: 120 } })
    await page.getByRole('menuitem', { name: 'Reset canvas' }).click()
    await page.getByRole('dialog', { name: 'Reset this canvas?' }).getByRole('button', { name: 'Reset canvas' }).click()
    await expect(nodes(page)).toHaveCount(0)
    await page.getByRole('button', { name: 'Undo', exact: true }).click()
    await expect(nodes(page)).toHaveCount(4)
    await expect(connections(page)).toHaveCount(3)

    // Escape answers the unsaved-changes prompts with the safe choice.
    await page.getByRole('link', { name: 'Models', exact: true }).click()
    await expect(page.getByRole('dialog', { name: 'Leave the Model Builder?' })).toBeVisible()
    await page.keyboard.press('Escape')
    await page.getByRole('button', { name: `Close ${name}` }).click()
    await expect(page.getByRole('dialog', { name: 'Close this model tab?' })).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('dialog')).toHaveCount(0)
    await expect(nodes(page)).toHaveCount(4)

    const saved = await save(page, 'POST')
    created.add(saved.id)
    await expect(page).toHaveURL(new RegExp(`/builder/${saved.id}$`))
    expect(saved).toMatchObject({ name, description: 'Three-class classifier' })
    expect(Object.fromEntries(saved.graph.nodes.map((item) => [item.label, item.definition_id]))).toEqual(Object.fromEntries(Object.entries(mlp).map(([label, item]) => [label, item.definition])))
    expect(saved.graph.nodes.find((item) => item.label === 'features')?.parameters['shape']).toEqual([8])
    expect(saved.graph.nodes.find((item) => item.label === 'hidden')?.parameters).toMatchObject({ units: 16, activation: 'relu' })

    // Move a node with the mouse; its position must survive a reload.
    const box = (await node(page, 'hidden').locator('.nw-flow-node').boundingBox())!
    await page.mouse.move(box.x + box.width / 2, box.y + 12)
    await page.mouse.down()
    await page.mouse.move(box.x + box.width / 2 + 40, box.y + 100, { steps: 8 })
    await page.mouse.up()
    await expect(badge(page)).toContainText('Drafting')
    const moved = await save(page)
    const position = (project: Project) => project.graph.nodes.find((item) => item.label === 'hidden')!.position
    expect(position(moved)).not.toEqual(position(saved))

    await page.reload()
    await expect(nodes(page)).toHaveCount(4)
    await expect(connections(page)).toHaveCount(3)
    await expect(page.getByLabel('Model name')).toHaveValue(name)
    await expect(badge(page)).toContainText('Saved')
    expect(await readProject(request, saved.id)).toMatchObject({ current_revision: 2, graph: moved.graph })
    await mkdir(evidenceDir, { recursive: true })
    await page.screenshot({ path: path.join(evidenceDir, 'mlp-reopened.png') })
  } finally {
    await deleteProjects(request, created)
  }
})

for (const architecture of roundTripArchitectures) {
  test(`edits, reopens and round-trips the ${architecture.name}`, async ({ page, request }) => {
    test.setTimeout(60_000)
    const source = await createProject(request, `Builder ${architecture.name} ${Date.now()}`, architecture.nodes)
    const created = new Set([source.id])
    try {
      await openBuilder(page, source)
      await node(page, architecture.edit.node).locator('.nw-flow-node').click()
      await parameter(page, architecture.edit.label).fill(architecture.edit.value)
      const validated = page.waitForResponse((response) => response.url().endsWith('/api/validation'))
      await page.getByRole('button', { name: 'Validate', exact: true }).click()
      const { shape_summaries } = await (await validated).json() as { shape_summaries: Array<{ node_id: string; outputs: Record<string, { shape: Array<number | null> }> }> }
      for (const [id, shape] of Object.entries(architecture.shapes)) {
        expect(Object.values(shape_summaries.find((item) => item.node_id === id)!.outputs)[0]!.shape, id).toEqual(shape)
      }
      await expect(validationState(page)).toHaveAttribute('data-validation-state', 'ready')
      await save(page)
      const saved = await readProject(request, source.id)
      expect(saved.graph.nodes.find((item) => item.id === architecture.edit.node)?.parameters[architecture.edit.parameter]).toBe(Number(architecture.edit.value))
      expect(saved.graph.edges).toEqual(source.graph.edges)
      expect(saved.graph.nodes.map(({ id, position }) => ({ id, position }))).toEqual(source.graph.nodes.map(({ id, position }) => ({ id, position })))

      await page.goto(`/models/${source.id}/export`)
      await page.getByRole('button', { name: /Project bundle/ }).click()
      const download = page.waitForEvent('download')
      await page.getByRole('button', { name: 'Export artifact', exact: true }).click()
      const bundle = await readFile(await (await download).path())

      await page.goto('/models')
      const importing = page.waitForResponse((response) => response.url().endsWith('/api/projects/import'))
      await page.locator('input[type="file"]').setInputFiles({ name: 'model.json', mimeType: 'application/json', buffer: bundle })
      const imported = await (await importing).json() as Project
      created.add(imported.id)
      expect(imported.id).not.toBe(source.id)
      for (const field of ['name', 'description', 'execution_backend', 'keras_enabled', 'graph'] as const) expect(imported[field], field).toEqual(saved[field])

      await openBuilder(page, imported)
      await page.getByRole('button', { name: 'Validate', exact: true }).click()
      await expect(validationState(page)).toHaveAttribute('data-validation-state', 'ready')
      await mkdir(evidenceDir, { recursive: true })
      await page.screenshot({ path: path.join(evidenceDir, `${architecture.name.replaceAll(' ', '-')}-imported.png`) })
    } finally {
      await deleteProjects(request, created)
    }
  })
}

test('explains invalid architectures on the affected node and accepts the repair', async ({ page, request }) => {
  const project = await createProject(request, `Builder invalid ${Date.now()}`, {
    features: { definition: 'input.tabular', parameters: { shape: [8] } },
    first: { definition: 'layer.dense', parameters: { units: 8 }, from: ['features'] },
    second: { definition: 'layer.dense', parameters: { units: 4 }, from: ['features'] },
    sum: { definition: 'math.add', from: ['first', 'second'], port: 'inputs' },
    after: { definition: 'layer.dense', parameters: { units: 2 } },
    result: { definition: 'output.regression', from: ['after'] },
    loop: { definition: 'layer.dense', parameters: { units: 8 }, from: ['sum'] },
  })
  const selected = (label: string) => page.getByRole('complementary', { name: 'Properties inspector' }).getByRole('heading', { name: label, level: 2, exact: true })
  const finding = (text: RegExp) => page.locator('.diagnostic.error').filter({ hasText: text }).first()
  try {
    await openBuilder(page, project)
    await page.getByRole('button', { name: 'Validate', exact: true }).click()
    await expect(validationState(page)).toHaveAttribute('data-validation-state', 'blocked')
    await page.locator('.validation-summary').getByText('Validation', { exact: true }).click()

    // The notice of the check stays in the panel header: over neither the findings nor the canvas.
    const [notice, canvas, findings] = await Promise.all(['.builder-notice', '.canvas-shell', '.validation-body']
      .map(async (selector) => (await page.locator(selector).boundingBox())!))
    expect(notice.y).toBeGreaterThanOrEqual(canvas.y + canvas.height)
    expect(notice.y + notice.height).toBeLessThanOrEqual(findings.y)

    await finding(/Node after/).click()
    await expect(selected('after')).toBeVisible()
    await mkdir(evidenceDir, { recursive: true })
    await page.screenshot({ path: path.join(evidenceDir, 'invalid-architecture.png') })

    // Shapes are checked once the wiring is complete, so the mismatch follows the missing input.
    await connect(page, 'features', 'after')
    await expect(connections(page)).toHaveCount(project.graph.edges.length + 1)
    await finding(/Shape inference failed for 'sum'/).click()
    await expect(selected('sum')).toBeVisible()
    await node(page, 'second').locator('.nw-flow-node').click()
    await parameter(page, 'Units').fill('8')
    await expect(validationState(page)).toHaveAttribute('data-validation-state', 'ready')

    await connect(page, 'loop', 'sum', 'Inputs')
    await expect(page.locator('.connection-feedback').first()).toContainText('cycle')
    // A finished check of the unchanged graph must not erase the reason the connection was refused.
    await page.getByRole('button', { name: 'Validate', exact: true }).click()
    await expect(page.locator('.builder-notice')).toContainText('Model graph is valid.')
    await expect(page.locator('.connection-feedback').first()).toContainText('cycle')
    await expect(connections(page)).toHaveCount(project.graph.edges.length + 1)
    await page.keyboard.press('Escape')
    await save(page)
  } finally {
    await deleteProjects(request, [project.id])
  }
})

test('keeps each tab and later edits intact while a slow save finishes', async ({ page, request }) => {
  const first = await createProject(request, `Slow save A ${Date.now()}`, mlp)
  const second = await createProject(request, `Slow save B ${Date.now()}`, roundTripArchitectures[2]!.nodes)
  let release = () => {}
  const hold = async () => {
    const gate = new Promise<void>((resolve) => { release = resolve })
    await page.route(`**/api/projects/${first.id}`, async (route) => {
      if (route.request().method() !== 'PUT') return route.fallback()
      await gate
      await route.continue()
    }, { times: 1 })
  }
  const units = parameter(page, 'Units')
  const tab = (project: Project) => page.getByRole('tab', { name: new RegExp(project.name) })
  try {
    await openBuilder(page, second)
    await page.getByRole('link', { name: 'Models', exact: true }).first().click()
    await page.getByRole('link', { name: new RegExp(first.name) }).click()
    await page.getByRole('link', { name: 'Edit architecture' }).click()
    await expect(tab(first)).toHaveAttribute('aria-selected', 'true')

    await node(page, 'hidden').locator('.nw-flow-node').click()
    await units.fill('20')
    await hold()
    await page.getByRole('button', { name: 'Save model', exact: true }).click()
    await units.fill('24')
    release()
    await expect(page.locator('.builder-notice')).toContainText('Changes made while saving are not saved yet')
    await expect(badge(page)).toContainText('Drafting')
    await expect(units).toHaveValue('24')

    await hold()
    await page.getByRole('button', { name: 'Save model', exact: true }).click()
    await tab(second).click()
    release()
    await expect(page.locator('.builder-notice')).toContainText(`${first.name}: Saved revision 3.`)
    await expect(page.getByLabel('Model name')).toHaveValue(second.name)
    await expect(nodes(page)).toHaveCount(second.graph.nodes.length)

    const stored = await readProject(request, first.id)
    expect(stored).toMatchObject({ name: first.name, current_revision: 3 })
    expect(stored.graph.nodes.find((item) => item.id === 'hidden')?.parameters['units']).toBe(24)
    expect(await readProject(request, second.id)).toEqual(second)
  } finally {
    release()
    await deleteProjects(request, [first.id, second.id])
  }
})

test('offers a way forward when a save conflicts, fails or its model was deleted', async ({ page, request }) => {
  const project = await createProject(request, `Save failures ${Date.now()}`, mlp)
  const created = new Set([project.id])
  const units = parameter(page, 'Units')
  const saveButton = page.getByRole('button', { name: 'Save model', exact: true })
  const updateElsewhere = async (value: number) => {
    const latest = await readProject(request, project.id)
    const graph = structuredClone(latest.graph)
    graph.nodes.find((item) => item.id === 'hidden')!.parameters['units'] = value
    const { name, description, execution_backend, keras_enabled } = latest
    expect((await request.put(`/api/projects/${project.id}`, { data: { name, description, execution_backend, keras_enabled, graph, expected_revision: latest.current_revision } })).ok()).toBeTruthy()
  }
  try {
    await openBuilder(page, project)
    await node(page, 'hidden').locator('.nw-flow-node').click()
    await units.fill('20')
    await page.route(`**/api/projects/${project.id}`, (route) => route.fulfill({ status: 500, contentType: 'application/json', body: '{"detail":"Storage is unavailable"}' }), { times: 1 })
    await saveButton.click()
    await expect(page.locator('.builder-notice')).toContainText('Save failed')
    await expect(badge(page)).toContainText('Drafting')
    await expect(units).toHaveValue('20')

    await updateElsewhere(40)
    await saveButton.click()
    const conflict = page.getByRole('dialog', { name: 'A newer version was saved elsewhere' })
    await expect(conflict).toBeVisible()
    await page.screenshot({ path: path.join(evidenceDir, 'save-conflict.png') })
    await conflict.getByRole('button', { name: 'Discard draft and reload' }).click()
    await expect(conflict).toBeHidden()
    await expect(badge(page)).toContainText('Saved')
    await node(page, 'hidden').locator('.nw-flow-node').click()
    await expect(units).toHaveValue('40')

    await units.fill('50')
    await deleteProjects(request, [project.id])
    await saveButton.click()
    const response = page.waitForResponse((item) => item.url().endsWith('/api/projects') && item.request().method() === 'POST')
    await page.getByRole('dialog', { name: 'This model was deleted' }).getByRole('button', { name: 'Save as new model' }).click()
    const recreated = await (await response).json() as Project
    created.add(recreated.id)
    await expect(page).toHaveURL(new RegExp(`/builder/${recreated.id}$`))
    await expect(badge(page)).toContainText('Saved')
    const stored = await readProject(request, recreated.id)
    expect(stored.name).toBe(project.name)
    expect(stored.graph.nodes.find((item) => item.id === 'hidden')?.parameters['units']).toBe(50)
  } finally {
    await deleteProjects(request, created)
  }
})

test('rejects damaged model files without changing the library', async ({ page, request }) => {
  const project = await createProject(request, `Import source ${Date.now()}`, mlp)
  const bundle = await (await request.get(`/api/projects/${project.id}/export`)).json() as { format_version: number; project: { graph?: { nodes: GraphNode[]; edges: GraphEdge[] } } }
  const changed = (change: (copy: typeof bundle) => void) => { const copy = structuredClone(bundle); change(copy); return JSON.stringify(copy) }
  const files: Array<[string, string, RegExp]> = [
    ['truncated', JSON.stringify(bundle).slice(0, 400), /not valid JSON/],
    ['no graph', changed((copy) => { delete copy.project.graph }), /graph/i],
    ['no connections', changed((copy) => { delete (copy.project.graph as { edges?: unknown }).edges }), /missing edges/],
    ['future version', changed((copy) => { copy.format_version = 99 }), /version/i],
    ['dangling connection', changed((copy) => { copy.project.graph!.edges[0]!.target_node_id = 'ghost' }), /missing node 'ghost'/],
    ['unknown node', changed((copy) => { copy.project.graph!.nodes[1]!.definition_id = 'layer.imaginary' }), /layer\.imaginary/],
  ]
  const library = async () => ((await (await request.get('/api/projects')).json()) as { projects: unknown[] }).projects.length
  try {
    await page.goto('/models')
    const before = await library()
    for (const [name, content, message] of files) {
      await page.locator('input[type="file"]').setInputFiles({ name: `${name}.json`, mimeType: 'application/json', buffer: Buffer.from(content) })
      const notice = page.getByRole('button', { name: 'Dismiss catalog notice' })
      await expect(notice, name).toContainText(message)
      await notice.click()
      await expect(notice).toBeHidden()
      await expect(page).toHaveURL(/\/models$/)
    }
    expect(await library()).toBe(before)
  } finally {
    await deleteProjects(request, [project.id])
  }
})
