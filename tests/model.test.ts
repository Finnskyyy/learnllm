import { describe, expect, it } from 'vitest';
import {
  countParameters,
  createModel,
  forward,
  generate,
  MODEL_DIMENSIONS,
  replayGenerationStep,
  tokenize,
  VOCABULARY,
} from '../src/index.js';

describe('transformer model', () => {
  it('derives the specified parameter shapes and counts all 8,738 values', () => {
    const model = createModel(17);
    const { parameters } = model;

    expect(parameters.tokenEmbedding).toMatchObject({ rows: 34, columns: 16 });
    expect(parameters.positionEmbedding).toMatchObject({ rows: 64, columns: 16 });
    expect(parameters.tokenEmbedding.data.length).toBe(544);
    expect(parameters.positionEmbedding.data.length).toBe(1_024);
    expect(parameters.blocks).toHaveLength(2);
    for (const block of parameters.blocks) {
      expect(block.query.weight).toMatchObject({ rows: 16, columns: 16 });
      expect(block.key.weight).toMatchObject({ rows: 16, columns: 16 });
      expect(block.value.weight).toMatchObject({ rows: 16, columns: 16 });
      expect(block.attentionOutput.weight).toMatchObject({ rows: 16, columns: 16 });
      expect(block.mlpIn.weight).toMatchObject({ rows: 64, columns: 16 });
      expect(block.mlpOut.weight).toMatchObject({ rows: 16, columns: 64 });
    }
    expect(parameters.output.weight).toMatchObject({ rows: 34, columns: 16 });
    const blockParameterCount = parameters.blocks.reduce((total, block) => total
      + block.attentionNorm.scale.length + block.attentionNorm.bias.length
      + block.query.weight.data.length + block.query.bias.length
      + block.key.weight.data.length + block.key.bias.length
      + block.value.weight.data.length + block.value.bias.length
      + block.attentionOutput.weight.data.length + block.attentionOutput.bias.length
      + block.mlpNorm.scale.length + block.mlpNorm.bias.length
      + block.mlpIn.weight.data.length + block.mlpIn.bias.length
      + block.mlpOut.weight.data.length + block.mlpOut.bias.length, 0);
    expect(blockParameterCount).toBe(6_560);
    expect(parameters.finalNorm.scale.length + parameters.finalNorm.bias.length).toBe(32);
    expect(parameters.output.weight.data.length + parameters.output.bias.length).toBe(578);
    expect(countParameters(model)).toBe(8_738);
  });

  it('returns normalized next-character probabilities with causal attention traces', () => {
    const model = createModel(17);
    const prompt = tokenize('user: hi\nbot:').tokenIds;
    const result = forward(model, prompt);

    expect(result.contextTokenIds).toEqual(prompt);
    expect(result.logits.columns).toBe(34);
    expect(result.probabilities.columns).toBe(34);
    expect(result.nextCharacterDistribution).toHaveLength(34);
    expect(result.nextCharacterDistribution.map((prediction) => prediction.character))
      .toEqual(VOCABULARY);
    expect(result.nextCharacterSoftmax.temperature).toBe(1);
    expect(Array.from(result.nextCharacterSoftmax.scaledLogits))
      .toEqual(result.nextCharacterDistribution.map((prediction) => prediction.logit));
    expect(result.nextCharacterSoftmax.exponentials.reduce((sum, value) => sum + value, 0))
      .toBeCloseTo(result.nextCharacterSoftmax.normalizationSum, 12);
    expect(result.nextCharacterSoftmax.probabilities).toEqual(
      Float64Array.from(result.nextCharacterDistribution, (prediction) => prediction.probability),
    );
    expect(result.nextCharacterDistribution.reduce(
      (sum, prediction) => sum + prediction.probability,
      0,
    )).toBeCloseTo(1, 12);
    for (let position = 0; position < result.probabilities.rows; position += 1) {
      const offset = position * result.probabilities.columns;
      const total = result.probabilities.data
        .slice(offset, offset + result.probabilities.columns)
        .reduce((sum, probability) => sum + probability, 0);
      expect(total).toBeCloseTo(1, 12);
    }

    for (const layer of result.layers) {
      for (let head = 0; head < layer.attentionWeights.heads; head += 1) {
        for (let query = 0; query < layer.attentionWeights.queries; query += 1) {
          let visibleWeight = 0;
          for (let key = 0; key < layer.attentionWeights.keys; key += 1) {
            const index = (head * layer.attentionWeights.queries + query)
              * layer.attentionWeights.keys + key;
            let productsTotal = 0;
            for (let component = 0; component < MODEL_DIMENSIONS.headWidth; component += 1) {
              const productIndex = index * MODEL_DIMENSIONS.headWidth + component;
              productsTotal += layer.attentionProducts.data[productIndex]!;
            }
            expect(productsTotal).toBeCloseTo(layer.attentionRawScores.data[index]!, 12);
            expect(layer.attentionScaledScores.data[index]).toBeCloseTo(
              layer.attentionRawScores.data[index]! / Math.sqrt(MODEL_DIMENSIONS.headWidth),
              12,
            );
            if (key > query) {
              expect(layer.attentionScores.data[index]).toBe(Number.NEGATIVE_INFINITY);
              expect(layer.attentionWeights.data[index]).toBe(0);
            } else {
              visibleWeight += layer.attentionWeights.data[index] ?? 0;
            }
          }
          expect(visibleWeight).toBeCloseTo(1, 12);
        }
      }
    }
  });

  it('uses only the latest 64 tokens as model context', () => {
    const model = createModel(17);
    const allTokens = tokenize('a'.repeat(80)).tokenIds;
    const result = forward(model, allTokens);
    const truncated = forward(model, allTokens.slice(-64));

    expect(result.contextTokenIds).toEqual(allTokens.slice(-64));
    expect(result.discardedContextTokenIds).toEqual(allTokens.slice(0, 16));
    expect(result.nextCharacterDistribution).toEqual(truncated.nextCharacterDistribution);
  });

  it('selects the most probable character in greedy mode', () => {
    const model = createModel(17);
    const prompt = tokenize('user: hi\nbot:').tokenIds;
    const distribution = forward(model, prompt).nextCharacterDistribution;
    const expectedTokenId = distribution
      .slice()
      .sort((left, right) => right.probability - left.probability || left.tokenId - right.tokenId)[0]!
      .tokenId;
    const generation = generate(model, prompt, {
      strategy: 'greedy',
      maxNewTokens: 1,
    });

    expect(generation.generatedTokenIds).toEqual([expectedTokenId]);
  });

  it('replays a seeded generation step and keeps a fixed sample fixture', () => {
    const model = createModel(17);
    const prompt = tokenize('user: hi\nbot:').tokenIds;
    const generation = generate(model, prompt, {
      strategy: 'sample',
      seed: 2026,
      temperature: 1,
      maxNewTokens: 16,
    });
    const firstReplay = replayGenerationStep(model, generation, 0);
    const expectedTopPredictions = firstReplay.forwardTrace.nextCharacterDistribution
      .map((prediction, tokenId) => ({
        ...prediction,
        probability: firstReplay.temperatureTrace.probabilities[tokenId]!,
      }))
      .slice()
      .sort((left, right) => right.probability - left.probability || left.tokenId - right.tokenId)
      .slice(0, 5);
    const lastReplay = replayGenerationStep(model, generation, generation.steps.length - 1);

    expect(generation.generatedText).toBe('exo.!n\n');
    expect(generation.stoppedOnNewline).toBe(true);
    expect(generation.finalTemperatureTrace?.temperature).toBe(1);
    expect(generation.steps[0]?.topPredictions).toEqual(expectedTopPredictions);
    expect(generation.steps[0]?.attentionRows).toHaveLength(MODEL_DIMENSIONS.layerCount);
    for (const [layerIndex, row] of generation.steps[0]!.attentionRows.entries()) {
      const layer = firstReplay.forwardTrace.layers[layerIndex]!;
      const lastQuery = layer.attentionWeights.queries - 1;
      expect(row.heads).toBe(MODEL_DIMENSIONS.headCount);
      expect(row.keys).toBe(firstReplay.forwardTrace.contextTokenIds.length);
      for (let head = 0; head < row.heads; head += 1) {
        const sourceOffset = (head * layer.attentionWeights.queries + lastQuery)
          * layer.attentionWeights.keys;
        const compactOffset = head * row.keys;
        expect(Array.from(row.data.slice(compactOffset, compactOffset + row.keys)))
          .toEqual(Array.from(layer.attentionWeights.data.slice(sourceOffset, sourceOffset + row.keys)));
      }
    }
    expect(lastReplay.forwardTrace).toEqual(generation.finalTrace);
    expect(lastReplay.temperatureTrace).toEqual(generation.finalTemperatureTrace);
  });

  it('continues the seeded sampling sequence one token at a time', () => {
    const model = createModel(17);
    const prompt = tokenize('user: hi\nbot:').tokenIds;
    const options = { strategy: 'sample' as const, seed: 2026, temperature: 1 };
    const complete = generate(model, prompt, { ...options, maxNewTokens: 16 });
    const generatedTokenIds: number[] = [];

    while (generatedTokenIds.length < complete.generatedTokenIds.length) {
      const step = generate(
        model,
        [...prompt, ...generatedTokenIds],
        { ...options, maxNewTokens: 1, randomOffset: generatedTokenIds.length },
      ).generatedTokenIds[0]!;
      generatedTokenIds.push(step);
    }

    expect(generatedTokenIds).toEqual(complete.generatedTokenIds);
  });

  it('records temperature scaling and softmax normalization for generation', () => {
    const model = createModel(17);
    const prompt = tokenize('user: hi\nbot:').tokenIds;
    const generation = generate(model, prompt, {
      strategy: 'sample',
      seed: 2026,
      temperature: 0.5,
      maxNewTokens: 2,
    });
    const forwardTrace = generation.finalTrace!;
    const temperatureTrace = generation.finalTemperatureTrace!;

    expect(temperatureTrace.temperature).toBe(0.5);
    for (let tokenId = 0; tokenId < MODEL_DIMENSIONS.vocabularySize; tokenId += 1) {
      const prediction = forwardTrace.nextCharacterDistribution[tokenId]!;
      expect(temperatureTrace.scaledLogits[tokenId]).toBeCloseTo(
        prediction.logit / 0.5,
        12,
      );
      expect(temperatureTrace.probabilities[tokenId]).toBeCloseTo(
        temperatureTrace.exponentials[tokenId]! / temperatureTrace.normalizationSum,
        12,
      );
    }
    expect(temperatureTrace.exponentials.reduce((sum, value) => sum + value, 0))
      .toBeCloseTo(temperatureTrace.normalizationSum, 12);
  });
});
