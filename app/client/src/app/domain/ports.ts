// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

import type { NodeManifest, PortDefinition } from './types'

/**
 * Expand a manifest's declarative parameter-cardinality ports for one node
 * instance. Graph-facing callers must use this instead of raw manifest port
 * arrays so dynamic ports have one identity everywhere in the editor.
 */
export function materializePorts(
  definitions: readonly PortDefinition[],
  parameters: Record<string, unknown> = {},
): PortDefinition[] {
  const materialized: PortDefinition[] = []
  for (const definition of definitions) {
    const cardinality = definition.cardinality
    if (!cardinality || cardinality.kind === 'single') {
      materialized.push(definition)
      continue
    }
    const parameterId = cardinality.parameter_id
    const value = parameterId ? parameters[parameterId] : undefined
    if (typeof value !== 'number' || !Number.isInteger(value) || value < cardinality.minimum || value > cardinality.maximum) {
      throw new Error(
        `Port cardinality parameter '${parameterId ?? 'unknown'}' must be an integer between ${cardinality.minimum} and ${cardinality.maximum}`,
      )
    }
    for (let index = 0; index < value; index += 1) {
      materialized.push({
        ...definition,
        id: formatPattern(cardinality.id_pattern, definition, index),
        display_name: formatPattern(cardinality.display_name_pattern, definition, index),
        cardinality: { ...cardinality, kind: 'single' },
      })
    }
  }
  return materialized
}

/** Parameters as the node behaves with them: values omitted from a sparse graph fall back to the declared defaults. */
export function effectiveParameters(
  manifest: NodeManifest,
  parameters: Record<string, unknown>,
): Record<string, unknown> {
  const defaults = manifest.parameters.flatMap((definition) => (
    definition.default === undefined || definition.default === null ? [] : [[definition.id, definition.default]]
  ))
  return { ...Object.fromEntries(defaults), ...parameters }
}

export function materializedInputs(
  manifest: NodeManifest,
  parameters: Record<string, unknown> = {},
): PortDefinition[] {
  return materializePorts(manifest.inputs, effectiveParameters(manifest, parameters))
}

export function materializedOutputs(
  manifest: NodeManifest,
  parameters: Record<string, unknown> = {},
): PortDefinition[] {
  return materializePorts(manifest.outputs, effectiveParameters(manifest, parameters))
}

function formatPattern(
  pattern: string,
  definition: PortDefinition,
  index: number,
): string {
  return pattern
    .replaceAll('{id}', definition.id)
    .replaceAll('{display_name}', definition.display_name)
    .replaceAll('{index}', String(index))
}
