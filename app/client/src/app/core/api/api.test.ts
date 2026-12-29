// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.
import '@angular/compiler'
import { describe, expect, it, vi, afterEach } from 'vitest'
import { apiErrorMessage } from './api-error'
import { HttpClient } from '@angular/common/http'
import { Injector, runInInjectionContext } from '@angular/core'
import { of } from 'rxjs'
import { CustomNodeApiService } from './custom-node-api.service'
import { ApiService } from './api.service'
import { RuntimeApiConfigService } from './runtime-api-config.service'

describe('api-error behavior', () => {


describe('apiErrorMessage', () => {
  it('preserves nested server diagnostics alongside the top-level message', () => {
    expect(apiErrorMessage({ message: 'Graph cannot be compiled', diagnostics: [{ code: 'invalid_filename', message: 'Filename stems cannot contain path separators' }] }, 'fallback'))
      .toBe('Graph cannot be compiled (Filename stems cannot contain path separators)')
  })

  it('falls back when a server payload has no usable message', () => {
    expect(apiErrorMessage({ diagnostics: [{ code: 'unknown' }, null] }, 'fallback')).toBe('fallback')
  })

  it('names the rejected fields of a request validation error and caps a long list', () => {
    const missing = (field: string) => ({ type: 'missing', loc: ['body', 'graph', 'nodes', 0, field], msg: 'Field required' })
    expect(apiErrorMessage([{ type: 'value_error', loc: ['body'], msg: "Value error, Connection 'e1' references missing node 'ghost'" }], 'fallback'))
      .toBe("Connection 'e1' references missing node 'ghost'")
    expect(apiErrorMessage(['a', 'b', 'c', 'd'].map(missing), 'fallback'))
      .toBe('graph.nodes.0.a: Field required; graph.nodes.0.b: Field required; graph.nodes.0.c: Field required; and 1 more')
    expect(apiErrorMessage([null], 'fallback')).toBe('fallback')
  })
})
})

describe('api.service behavior', () => {


const defaultRuntimeConfig = { provide: RuntimeApiConfigService, useValue: { apiBaseUrl: '/api' } }

describe('ApiService dataset request timeouts', () => {
  it('keeps the 10 second default and opts dataset operations into the longer timeout', async () => {
    const request = vi.fn(() => of({}))
    const injector = Injector.create({
      providers: [{ provide: HttpClient, useValue: { request } }, defaultRuntimeConfig],
    })
    const service = runInInjectionContext(injector, () => new ApiService())

    await service.listProjects()
    await service.inspectDataset({} as never)
    await service.validateDataset({} as never)
    await service.createDataset({} as never)
    await service.updateDataset('dataset-1', {} as never)
    await service.revalidateDataset('dataset-1')

    expect(request.mock.calls[0][2]).toEqual(expect.objectContaining({ timeout: 10_000 }))
    for (const call of request.mock.calls.slice(1)) {
      expect(call[2]).toEqual(expect.objectContaining({ timeout: 60_000 }))
    }
  })

  it('gives whole-graph validation time to infer shapes and keeps connector checks responsive', async () => {
    const request = vi.fn(() => of({}))
    const injector = Injector.create({
      providers: [{ provide: HttpClient, useValue: { request } }, defaultRuntimeConfig],
    })
    const service = runInInjectionContext(injector, () => new ApiService())

    await service.validate({} as never, 'pytorch', true)
    await service.validateConnection({} as never, {} as never, 'pytorch', true)

    expect(request.mock.calls[0][2]).toEqual(expect.objectContaining({ timeout: 60_000 }))
    expect(request.mock.calls[1][2]).toEqual(expect.objectContaining({ timeout: 10_000 }))
  })

  it('extends timeouts for architecture imports and artifact downloads', async () => {
    const post = vi.fn(() => of({}))
    const get = vi.fn(() => of(new Blob()))
    const injector = Injector.create({
      providers: [{ provide: HttpClient, useValue: { post, get } }, defaultRuntimeConfig],
    })
    const service = runInInjectionContext(injector, () => new ApiService())

    await service.importKerasArchitecture(new Blob(['keras']), 'pytorch')
    await service.jobArtifact('job-1')

    expect(post.mock.calls[0][2]).toEqual(expect.objectContaining({ timeout: 60_000 }))
    expect(get.mock.calls[0][1]).toEqual(expect.objectContaining({ timeout: 60_000 }))
  })

  it('uses the runtime API base URL for general and custom-node API clients', async () => {
    const request = vi.fn(() => of({ definitions: [] }))
    const injector = Injector.create({
      providers: [
        { provide: HttpClient, useValue: { request } },
        { provide: RuntimeApiConfigService, useValue: { apiBaseUrl: 'https://api.example.test/v2' } },
      ],
    })
    const api = runInInjectionContext(injector, () => new ApiService())
    const customNodes = runInInjectionContext(injector, () => new CustomNodeApiService())

    await api.listProjects()
    await customNodes.list()

    expect(request.mock.calls[0][1]).toBe('https://api.example.test/v2/projects')
    expect(request.mock.calls[1][1]).toBe('https://api.example.test/v2/nodes/custom')
  })
})
})

describe('runtime-api-config.service behavior', () => {


describe('RuntimeApiConfigService', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('loads the API base URL from the uncached runtime document', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ api_base_url: 'https://api.example.test/v2/' }),
    }))
    const service = new RuntimeApiConfigService()

    await service.load()

    expect(fetch).toHaveBeenCalledWith('/runtime-config.json', { cache: 'no-store' })
    expect(service.apiBaseUrl).toBe('https://api.example.test/v2')
  })

  it('keeps same-origin /api when the runtime document is unavailable', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('runtime config unavailable')))
    const service = new RuntimeApiConfigService()

    await service.load()

    expect(service.apiBaseUrl).toBe('/api')
  })
})
})
