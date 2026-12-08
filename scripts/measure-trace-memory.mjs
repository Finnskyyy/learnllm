import { readdir, stat } from 'node:fs/promises';
import { createServer } from 'vite';

const server = await createServer({
  appType: 'custom',
  configFile: false,
  logLevel: 'error',
  server: { middlewareMode: true },
});

function uniqueFloat64Buffers(value) {
  const seenValues = new Set();
  const buffers = new Set();

  function visit(current) {
    if (current instanceof Float64Array) {
      buffers.add(current.buffer);
      return;
    }
    if (typeof current !== 'object' || current === null || seenValues.has(current)) return;
    seenValues.add(current);
    for (const child of Object.values(current)) visit(child);
  }

  visit(value);
  return {
    uniqueBufferCount: buffers.size,
    bytes: [...buffers].reduce((total, buffer) => total + buffer.byteLength, 0),
  };
}

try {
  const [{ loadPretrainedModel }, { countParameters, forward, generate, softmaxTrace }, { tokenize }, { TRAINING_EXCHANGES }] = await Promise.all([
    server.ssrLoadModule('/src/pretrained.ts'),
    server.ssrLoadModule('/src/model.ts'),
    server.ssrLoadModule('/src/tokenizer.ts'),
    server.ssrLoadModule('/src/training.ts'),
  ]);
  const model = loadPretrainedModel();
  const routinePrompt = tokenize(`user: ${TRAINING_EXCHANGES[0].user}\nbot: `).tokenIds;
  const routineGeneration = generate(model, routinePrompt, {
    strategy: 'greedy',
    temperature: 1,
    seed: 1,
    maxNewTokens: 64,
  });
  const routineContext = routineGeneration.steps[0]?.contextTokenIds;
  if (!routineContext) throw new Error('The routine greeting did not produce a selected prediction.');

  function measureSelectedTrace(label, contextTokenIds) {
    const trace = forward(model, contextTokenIds);
    const lastOffset = (trace.logits.rows - 1) * trace.logits.columns;
    const nextLogits = trace.logits.data.subarray(lastOffset, lastOffset + trace.logits.columns);
    const temperatureTrace = softmaxTrace(nextLogits, 1);
    const memory = uniqueFloat64Buffers({ trace, temperatureTrace });
    return {
      label,
      contextTokenCount: trace.contextTokenIds.length,
      uniqueFloat64Buffers: memory.uniqueBufferCount,
      bytes: memory.bytes,
    };
  }

  const maxContext = tokenize('a'.repeat(64)).tokenIds;
  if (maxContext.length !== 64) throw new Error(`Expected a 64-token max context, received ${maxContext.length}.`);

  const artifact = new URL('../src/pretrained-model.json', import.meta.url);
  const artifactBytes = (await stat(artifact)).size;
  const assets = await readdir(new URL('../dist/assets/', import.meta.url));
  const javascriptBundles = await Promise.all(assets
    .filter((name) => name.endsWith('.js'))
    .map(async (name) => ({ name, bytes: (await stat(new URL(`../dist/assets/${name}`, import.meta.url))).size })));

  const report = {
    sourceArtifactBytes: artifactBytes,
    rawFloat64Parameters: countParameters(model),
    rawFloat64ParameterBytes: countParameters(model) * Float64Array.BYTES_PER_ELEMENT,
    shippedJavaScriptBundles: javascriptBundles,
    selectedTraceMemory: [
      measureSelectedTrace('startup selected prediction for the trained hello prompt', routineContext),
      measureSelectedTrace('maximum 64-token context', maxContext),
    ],
  };
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
} finally {
  await server.close();
}
