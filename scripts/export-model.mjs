import { writeFile } from 'node:fs/promises';
import { createServer } from 'vite';

const server = await createServer({
  appType: 'custom',
  configFile: false,
  logLevel: 'error',
  server: { middlewareMode: true },
});

try {
  const { TRAINING_EXCHANGES, trainModel } = await server.ssrLoadModule('/src/training.ts');
  const result = trainModel();
  const expectedReplies = TRAINING_EXCHANGES.map(({ bot }) => `${bot}\n`);
  const exactReplies = result.decodedReplies.length === expectedReplies.length
    && result.decodedReplies.every((reply, index) => reply === expectedReplies[index]);
  if (result.loss >= 0.1 || !exactReplies) {
    throw new Error('Pretraining did not meet the recorded Gate 1 results.');
  }

  const toJsonValue = (value) => {
    if (value instanceof Float64Array) return Array.from(value);
    if (Array.isArray(value)) return value.map(toJsonValue);
    if (typeof value === 'object' && value !== null) {
      return Object.fromEntries(Object.entries(value).map(([key, entry]) => [key, toJsonValue(entry)]));
    }
    return value;
  };
  const path = new URL('../src/pretrained-model.json', import.meta.url);
  await writeFile(path, `${JSON.stringify(toJsonValue(result.model), null, 2)}\n`);
  process.stdout.write(`Wrote ${path.pathname} (${result.model.parameters.blocks.length} blocks, loss ${result.loss}).\n`);
} finally {
  await server.close();
}
