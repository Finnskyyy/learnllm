import { describe, expect, it } from 'vitest';
import {
  computeLossAndGradients,
  createAdamTrainingSession,
  createModel,
  createTrainingSequences,
  trainModel,
  trainingLoss,
  tokenize,
} from '../src/index.js';

describe('training core', () => {
  it('steps Adam from a supplied model while preserving earlier model snapshots', () => {
    const startingModel = createModel(1337);
    const startingOutputWeights = startingModel.parameters.output.weight.data.slice();
    const session = createAdamTrainingSession(startingModel, { steps: 1 });
    const before = session.snapshot();

    expect(before.model).not.toBe(startingModel);
    expect(before.loss).toBeCloseTo(trainingLoss(startingModel, createTrainingSequences()), 14);
    session.step();

    const after = session.snapshot();
    const oneStep = trainModel({ seed: 1337, steps: 1 });
    expect(Array.from(after.model.parameters.output.weight.data)).toEqual(
      Array.from(oneStep.model.parameters.output.weight.data),
    );
    expect(Array.from(startingModel.parameters.output.weight.data)).toEqual(
      Array.from(startingOutputWeights),
    );
    expect(Array.from(before.model.parameters.output.weight.data)).toEqual(
      Array.from(startingOutputWeights),
    );
    expect(after.loss).toBeCloseTo(trainingLoss(after.model, createTrainingSequences()), 14);
  });

  it('matches central differences across embeddings, both blocks, final norm and output', () => {
    const model = createModel(1337);
    const sequence = tokenize('user: hi\nbot: hi!\n').tokenIds;
    const examples = [sequence];
    const result = computeLossAndGradients(model, examples);
    const parameterGroups: Array<[string, Float64Array, Float64Array]> = [
      ['token embedding', model.parameters.tokenEmbedding.data, result.gradients.tokenEmbedding.data],
      ['position embedding', model.parameters.positionEmbedding.data, result.gradients.positionEmbedding.data],
    ];
    for (const [layerIndex, block] of model.parameters.blocks.entries()) {
      const gradient = result.gradients.blocks[layerIndex]!;
      parameterGroups.push(
        [`block ${layerIndex + 1} attention norm scale`, block.attentionNorm.scale, gradient.attentionNorm.scale],
        [`block ${layerIndex + 1} attention norm bias`, block.attentionNorm.bias, gradient.attentionNorm.bias],
        [`block ${layerIndex + 1} query weight`, block.query.weight.data, gradient.query.weight.data],
        [`block ${layerIndex + 1} query bias`, block.query.bias, gradient.query.bias],
        [`block ${layerIndex + 1} key weight`, block.key.weight.data, gradient.key.weight.data],
        [`block ${layerIndex + 1} key bias`, block.key.bias, gradient.key.bias],
        [`block ${layerIndex + 1} value weight`, block.value.weight.data, gradient.value.weight.data],
        [`block ${layerIndex + 1} value bias`, block.value.bias, gradient.value.bias],
        [`block ${layerIndex + 1} attention output weight`, block.attentionOutput.weight.data, gradient.attentionOutput.weight.data],
        [`block ${layerIndex + 1} attention output bias`, block.attentionOutput.bias, gradient.attentionOutput.bias],
        [`block ${layerIndex + 1} MLP norm scale`, block.mlpNorm.scale, gradient.mlpNorm.scale],
        [`block ${layerIndex + 1} MLP norm bias`, block.mlpNorm.bias, gradient.mlpNorm.bias],
        [`block ${layerIndex + 1} MLP input weight`, block.mlpIn.weight.data, gradient.mlpIn.weight.data],
        [`block ${layerIndex + 1} MLP input bias`, block.mlpIn.bias, gradient.mlpIn.bias],
        [`block ${layerIndex + 1} MLP output weight`, block.mlpOut.weight.data, gradient.mlpOut.weight.data],
        [`block ${layerIndex + 1} MLP output bias`, block.mlpOut.bias, gradient.mlpOut.bias],
      );
    }
    parameterGroups.push(
      ['final norm scale', model.parameters.finalNorm.scale, result.gradients.finalNorm.scale],
      ['final norm bias', model.parameters.finalNorm.bias, result.gradients.finalNorm.bias],
      ['output weight', model.parameters.output.weight.data, result.gradients.output.weight.data],
      ['output bias', model.parameters.output.bias, result.gradients.output.bias],
    );

    expect(result.loss).toBeCloseTo(trainingLoss(model, examples), 14);
    const gradientErrors: string[] = [];
    for (const [name, values, gradients] of parameterGroups) {
      let index = 0;
      let foundNonzeroValue = false;
      for (let candidate = 1; candidate < gradients.length; candidate += 1) {
        const candidateHasNonzeroValue = values[candidate] !== 0;
        if (candidateHasNonzeroValue && !foundNonzeroValue) {
          index = candidate;
          foundNonzeroValue = true;
        } else if (candidateHasNonzeroValue === foundNonzeroValue
          && Math.abs(gradients[candidate]!) > Math.abs(gradients[index]!)) {
          index = candidate;
        }
      }
      foundNonzeroValue ||= values[index] !== 0;
      if (!name.endsWith('bias')) {
        expect(foundNonzeroValue, `${name} finite difference uses a nonzero parameter`).toBe(true);
      }
      const analytical = gradients[index]!;
      if (!name.endsWith('bias')) {
        expect(Math.abs(analytical), `${name} finite difference uses a nonzero gradient`)
          .toBeGreaterThan(1e-8);
      }
      const original = values[index]!;
      const step = 1e-5 * Math.max(1, Math.abs(original));
      values[index] = original + step;
      const plus = trainingLoss(model, examples);
      values[index] = original - step;
      const minus = trainingLoss(model, examples);
      values[index] = original;
      const numeric = (plus - minus) / (2 * step);
      expect(Number.isFinite(analytical) && Number.isFinite(numeric), `${name} finite gradients`)
        .toBe(true);
      if (Math.abs(analytical) < 1e-8) {
        expect(Math.abs(analytical - numeric), `${name} absolute error near zero`)
          .toBeLessThan(1e-10);
        continue;
      }
      const relativeError = Math.abs(analytical - numeric)
        / Math.max(Math.abs(analytical), Math.abs(numeric));
      if (relativeError >= 1e-6) {
        gradientErrors.push(`${name}: relative=${relativeError}, analytic=${analytical}, numeric=${numeric}`);
      }
    }
    expect(gradientErrors).toEqual([]);
  });

  it('learns every ordered exchange with deterministic Adam and exact greedy replies', () => {
    const result = trainModel({
      seed: 1337,
      steps: 80,
      learningRate: 0.01,
      beta1: 0.9,
      beta2: 0.999,
      epsilon: 1e-8,
    });

    expect(result.settings).toEqual({
      seed: 1337,
      steps: 80,
      learningRate: 0.01,
      beta1: 0.9,
      beta2: 0.999,
      epsilon: 1e-8,
    });
    expect(result.initialLoss).toBeGreaterThan(result.loss);
    expect(result.loss).toBeCloseTo(0.06902892472178103, 12);
    expect(result.loss).toBeLessThan(0.1);
    expect(result.decodedReplies).toEqual([
      'hi!\n',
      'i am tiny.\n',
      'i am fine.\n',
      'i can talk a bit.\n',
      'a curious human.\n',
      'no, i am tiny.\n',
      'see you!\n',
      "you're welcome!\n",
    ]);
  }, 30_000);
});
