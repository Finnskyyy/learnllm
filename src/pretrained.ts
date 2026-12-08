import artifact from './pretrained-model.json';
import type { TransformerModel } from './model.js';

const floatArrayFields = new Set(['bias', 'data', 'scale']);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function restoreFloatArrays(value: unknown, field = ''): unknown {
  if (Array.isArray(value)) {
    if (floatArrayFields.has(field)) {
      if (!value.every((entry) => typeof entry === 'number' && Number.isFinite(entry))) {
        throw new TypeError(`Invalid numeric array in pretrained model field "${field}".`);
      }
      return Float64Array.from(value);
    }
    return value.map((entry) => restoreFloatArrays(entry));
  }

  if (isRecord(value)) {
    return Object.fromEntries(
      Object.entries(value).map(([key, entry]) => [key, restoreFloatArrays(entry, key)]),
    );
  }
  return value;
}

export function loadModelArtifact(source: unknown): TransformerModel {
  const parsed = typeof source === 'string' ? JSON.parse(source) as unknown : source;
  const restored = restoreFloatArrays(parsed);
  if (
    !isRecord(restored)
    || typeof restored.seed !== 'number'
    || !isRecord(restored.parameters)
    || !isRecord(restored.parameters.tokenEmbedding)
    || !(restored.parameters.tokenEmbedding.data instanceof Float64Array)
  ) {
    throw new TypeError('Expected a JSON-exported transformer model.');
  }
  return restored as unknown as TransformerModel;
}

export function loadPretrainedModel(): TransformerModel {
  return loadModelArtifact(artifact);
}
