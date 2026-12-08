import { createServer } from 'vite';

const server = await createServer({
  appType: 'custom',
  configFile: false,
  logLevel: 'error',
  server: { middlewareMode: true },
});

try {
  const {
    createTrainingSequences,
    TRAINING_EXCHANGES,
    trainModel,
  } = await server.ssrLoadModule('/src/training.ts');
  const result = trainModel();
  const expectedReplies = TRAINING_EXCHANGES.map(({ bot }) => `${bot}\n`);
  const sequenceCount = createTrainingSequences().length;
  const report = {
    settings: result.settings,
    sequenceCount,
    targetCount: 276,
    initialMeanCrossEntropy: result.initialLoss,
    finalMeanCrossEntropy: result.loss,
    decodedReplies: result.decodedReplies,
    exactReplies: result.decodedReplies.length === expectedReplies.length
      && result.decodedReplies.every((reply, index) => reply === expectedReplies[index]),
  };
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  if (report.finalMeanCrossEntropy >= 0.1 || !report.exactReplies) {
    process.exitCode = 1;
  }
} finally {
  await server.close();
}
