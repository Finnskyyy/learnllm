import { decode, VOCABULARY } from './tokenizer.js';

export const MODEL_DIMENSIONS = Object.freeze({
  vocabularySize: 34,
  contextLength: 64,
  width: 16,
  layerCount: 2,
  headCount: 4,
  headWidth: 4,
  mlpWidth: 64,
});

export interface Matrix {
  rows: number;
  columns: number;
  data: Float64Array;
}

export interface LinearParameters {
  weight: Matrix;
  bias: Float64Array;
}

export interface LayerNormParameters {
  scale: Float64Array;
  bias: Float64Array;
}

export interface TransformerBlockParameters {
  attentionNorm: LayerNormParameters;
  query: LinearParameters;
  key: LinearParameters;
  value: LinearParameters;
  attentionOutput: LinearParameters;
  mlpNorm: LayerNormParameters;
  mlpIn: LinearParameters;
  mlpOut: LinearParameters;
}

export interface ModelParameters {
  tokenEmbedding: Matrix;
  positionEmbedding: Matrix;
  blocks: TransformerBlockParameters[];
  finalNorm: LayerNormParameters;
  output: LinearParameters;
}

export interface TransformerModel {
  seed: number;
  parameters: ModelParameters;
}

function seededRandom(seed: number): () => number {
  let state = seed >>> 0 || 0x6d2b79f5;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x1_0000_0000;
  };
}

function randomMatrix(
  rows: number,
  columns: number,
  random: () => number,
  scale: number,
): Matrix {
  const data = new Float64Array(rows * columns);
  for (let index = 0; index < data.length; index += 1) {
    data[index] = (random() * 2 - 1) * scale;
  }
  return { rows, columns, data };
}

function zeros(length: number): Float64Array {
  return new Float64Array(length);
}

function layerNorm(width: number): LayerNormParameters {
  const scale = new Float64Array(width);
  scale.fill(1);
  return { scale, bias: zeros(width) };
}

function linear(
  inputWidth: number,
  outputWidth: number,
  random: () => number,
): LinearParameters {
  return {
    weight: randomMatrix(
      outputWidth,
      inputWidth,
      random,
      Math.sqrt(6 / (inputWidth + outputWidth)),
    ),
    bias: zeros(outputWidth),
  };
}

function transformerBlock(random: () => number): TransformerBlockParameters {
  const { width, headCount, mlpWidth } = MODEL_DIMENSIONS;
  if (width !== headCount * MODEL_DIMENSIONS.headWidth) {
    throw new Error('Model width must divide evenly across attention heads.');
  }
  return {
    attentionNorm: layerNorm(width),
    query: linear(width, width, random),
    key: linear(width, width, random),
    value: linear(width, width, random),
    attentionOutput: linear(width, width, random),
    mlpNorm: layerNorm(width),
    mlpIn: linear(width, mlpWidth, random),
    mlpOut: linear(mlpWidth, width, random),
  };
}

export function createModel(seed: number): TransformerModel {
  const random = seededRandom(seed);
  const { vocabularySize, contextLength, width, layerCount } = MODEL_DIMENSIONS;
  const parameters: ModelParameters = {
    tokenEmbedding: randomMatrix(vocabularySize, width, random, 0.02),
    positionEmbedding: randomMatrix(contextLength, width, random, 0.02),
    blocks: Array.from({ length: layerCount }, () => transformerBlock(random)),
    finalNorm: layerNorm(width),
    output: linear(width, vocabularySize, random),
  };
  return { seed: seed >>> 0, parameters };
}

function parameterArrays(parameters: ModelParameters): Float64Array[] {
  const arrays = [
    parameters.tokenEmbedding.data,
    parameters.positionEmbedding.data,
  ];
  for (const block of parameters.blocks) {
    arrays.push(block.attentionNorm.scale, block.attentionNorm.bias);
    arrays.push(
      block.query.weight.data,
      block.query.bias,
      block.key.weight.data,
      block.key.bias,
      block.value.weight.data,
      block.value.bias,
      block.attentionOutput.weight.data,
      block.attentionOutput.bias,
    );
    arrays.push(block.mlpNorm.scale, block.mlpNorm.bias);
    arrays.push(
      block.mlpIn.weight.data,
      block.mlpIn.bias,
      block.mlpOut.weight.data,
      block.mlpOut.bias,
    );
  }
  arrays.push(parameters.finalNorm.scale, parameters.finalNorm.bias);
  arrays.push(parameters.output.weight.data, parameters.output.bias);
  return arrays;
}

export function countParameters(model: TransformerModel): number {
  return parameterArrays(model.parameters).reduce(
    (total, values) => total + values.length,
    0,
  );
}

export interface Tensor3D {
  heads: number;
  queries: number;
  keys: number;
  data: Float64Array;
}

export interface Tensor4D {
  heads: number;
  queries: number;
  keys: number;
  components: number;
  data: Float64Array;
}

export interface CharacterPrediction {
  tokenId: number;
  character: string;
  logit: number;
  probability: number;
}

export interface SoftmaxTrace {
  temperature: number;
  scaledLogits: Float64Array;
  maximumScaledLogit: number;
  exponentials: Float64Array;
  normalizationSum: number;
  probabilities: Float64Array;
}

export interface TransformerLayerTrace {
  normalizedAttention: Matrix;
  query: Matrix;
  key: Matrix;
  value: Matrix;
  attentionProducts: Tensor4D;
  attentionRawScores: Tensor3D;
  attentionScaledScores: Tensor3D;
  attentionScores: Tensor3D;
  attentionWeights: Tensor3D;
  attendedHeads: Matrix;
  attentionProjection: Matrix;
  afterAttentionResidual: Matrix;
  normalizedMlp: Matrix;
  mlpPreActivation: Matrix;
  mlpActivation: Matrix;
  mlpProjection: Matrix;
  output: Matrix;
}

export interface ForwardTrace {
  inputTokenIds: number[];
  discardedContextTokenIds: number[];
  contextTokenIds: number[];
  tokenEmbeddings: Matrix;
  positionEmbeddings: Matrix;
  embeddings: Matrix;
  layers: TransformerLayerTrace[];
  finalNormalized: Matrix;
  logits: Matrix;
  probabilities: Matrix;
  nextCharacterSoftmax: SoftmaxTrace;
  nextCharacterDistribution: CharacterPrediction[];
}

function zeroMatrix(rows: number, columns: number): Matrix {
  return { rows, columns, data: new Float64Array(rows * columns) };
}

function addMatrices(left: Matrix, right: Matrix): Matrix {
  const result = zeroMatrix(left.rows, left.columns);
  for (let index = 0; index < result.data.length; index += 1) {
    result.data[index] = left.data[index]! + right.data[index]!;
  }
  return result;
}

function applyLinear(input: Matrix, parameters: LinearParameters): Matrix {
  const outputWidth = parameters.weight.rows;
  const inputWidth = parameters.weight.columns;
  const output = zeroMatrix(input.rows, outputWidth);
  for (let row = 0; row < input.rows; row += 1) {
    const inputOffset = row * inputWidth;
    const outputOffset = row * outputWidth;
    for (let outputIndex = 0; outputIndex < outputWidth; outputIndex += 1) {
      let value = parameters.bias[outputIndex]!;
      const weightOffset = outputIndex * inputWidth;
      for (let inputIndex = 0; inputIndex < inputWidth; inputIndex += 1) {
        value += input.data[inputOffset + inputIndex]!
          * parameters.weight.data[weightOffset + inputIndex]!;
      }
      output.data[outputOffset + outputIndex] = value;
    }
  }
  return output;
}

function normalizeRows(input: Matrix, parameters: LayerNormParameters): Matrix {
  const output = zeroMatrix(input.rows, input.columns);
  for (let row = 0; row < input.rows; row += 1) {
    const offset = row * input.columns;
    let mean = 0;
    for (let column = 0; column < input.columns; column += 1) {
      mean += input.data[offset + column]!;
    }
    mean /= input.columns;

    let variance = 0;
    for (let column = 0; column < input.columns; column += 1) {
      const difference = input.data[offset + column]! - mean;
      variance += difference * difference;
    }
    variance /= input.columns;
    const inverseStandardDeviation = 1 / Math.sqrt(variance + 1e-5);

    for (let column = 0; column < input.columns; column += 1) {
      output.data[offset + column] =
        (input.data[offset + column]! - mean)
          * inverseStandardDeviation
          * parameters.scale[column]!
        + parameters.bias[column]!;
    }
  }
  return output;
}

function attention(
  input: Matrix,
  block: TransformerBlockParameters,
): Pick<
  TransformerLayerTrace,
  | 'query'
  | 'key'
  | 'value'
  | 'attentionProducts'
  | 'attentionRawScores'
  | 'attentionScaledScores'
  | 'attentionScores'
  | 'attentionWeights'
  | 'attendedHeads'
> {
  const { headCount, headWidth } = MODEL_DIMENSIONS;
  const query = applyLinear(input, block.query);
  const key = applyLinear(input, block.key);
  const value = applyLinear(input, block.value);
  const sequenceLength = input.rows;
  const attentionProducts: Tensor4D = {
    heads: headCount,
    queries: sequenceLength,
    keys: sequenceLength,
    components: headWidth,
    data: new Float64Array(headCount * sequenceLength * sequenceLength * headWidth),
  };
  const attentionRawScores: Tensor3D = {
    heads: headCount,
    queries: sequenceLength,
    keys: sequenceLength,
    data: new Float64Array(headCount * sequenceLength * sequenceLength),
  };
  const attentionScaledScores: Tensor3D = {
    ...attentionRawScores,
    data: new Float64Array(attentionRawScores.data.length),
  };
  const attentionScores: Tensor3D = {
    ...attentionRawScores,
    data: new Float64Array(attentionRawScores.data.length),
  };
  attentionScores.data.fill(Number.NEGATIVE_INFINITY);
  const attentionWeights: Tensor3D = {
    ...attentionScores,
    data: new Float64Array(attentionScores.data.length),
  };
  const attendedHeads = zeroMatrix(sequenceLength, MODEL_DIMENSIONS.width);
  const scoreScale = 1 / Math.sqrt(headWidth);

  for (let head = 0; head < headCount; head += 1) {
    const headOffset = head * headWidth;
    for (let queryPosition = 0; queryPosition < sequenceLength; queryPosition += 1) {
      const rowOffset = (head * sequenceLength + queryPosition) * sequenceLength;
      let maximumScore = Number.NEGATIVE_INFINITY;
      for (let keyPosition = 0; keyPosition < sequenceLength; keyPosition += 1) {
        let score = 0;
        for (let component = 0; component < headWidth; component += 1) {
          const product = query.data[queryPosition * query.columns + headOffset + component]!
            * key.data[keyPosition * key.columns + headOffset + component]!;
          const productIndex = ((head * sequenceLength + queryPosition) * sequenceLength + keyPosition)
            * headWidth + component;
          attentionProducts.data[productIndex] = product;
          score += product;
        }
        attentionRawScores.data[rowOffset + keyPosition] = score;
        attentionScaledScores.data[rowOffset + keyPosition] = score * scoreScale;
        if (keyPosition <= queryPosition) {
          attentionScores.data[rowOffset + keyPosition] = score * scoreScale;
          maximumScore = Math.max(maximumScore, score * scoreScale);
        }
      }

      let denominator = 0;
      for (let keyPosition = 0; keyPosition <= queryPosition; keyPosition += 1) {
        const weight = Math.exp(
          attentionScores.data[rowOffset + keyPosition]! - maximumScore,
        );
        attentionWeights.data[rowOffset + keyPosition] = weight;
        denominator += weight;
      }
      for (let keyPosition = 0; keyPosition <= queryPosition; keyPosition += 1) {
        const weightIndex = rowOffset + keyPosition;
        attentionWeights.data[weightIndex] = attentionWeights.data[weightIndex]! / denominator;
      }

      for (let component = 0; component < headWidth; component += 1) {
        let attended = 0;
        for (let keyPosition = 0; keyPosition <= queryPosition; keyPosition += 1) {
          const weightIndex = rowOffset + keyPosition;
          attended += attentionWeights.data[weightIndex]!
            * value.data[keyPosition * value.columns + headOffset + component]!;
        }
        attendedHeads.data[queryPosition * attendedHeads.columns + headOffset + component] = attended;
      }
    }
  }

  return {
    query,
    key,
    value,
    attentionProducts,
    attentionRawScores,
    attentionScaledScores,
    attentionScores,
    attentionWeights,
    attendedHeads,
  };
}

export function softmaxTrace(logits: Float64Array, temperature = 1): SoftmaxTrace {
  const scaledLogits = new Float64Array(logits.length);
  const exponentials = new Float64Array(logits.length);
  const probabilities = new Float64Array(logits.length);
  if (temperature === 0) {
    let maximumScaledLogit = Number.NEGATIVE_INFINITY;
    for (const logit of logits) maximumScaledLogit = Math.max(maximumScaledLogit, logit);
    let normalizationSum = 0;
    for (let index = 0; index < logits.length; index += 1) {
      if (logits[index] === maximumScaledLogit) {
        scaledLogits[index] = 0;
        exponentials[index] = 1;
        normalizationSum += 1;
      } else {
        scaledLogits[index] = Number.NEGATIVE_INFINITY;
      }
    }
    for (let index = 0; index < probabilities.length; index += 1) {
      probabilities[index] = exponentials[index]! / normalizationSum;
    }
    return {
      temperature,
      scaledLogits,
      maximumScaledLogit: 0,
      exponentials,
      normalizationSum,
      probabilities,
    };
  }

  let maximumScaledLogit = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < logits.length; index += 1) {
    scaledLogits[index] = logits[index]! / temperature;
    maximumScaledLogit = Math.max(maximumScaledLogit, scaledLogits[index]!);
  }
  let denominator = 0;
  for (let index = 0; index < logits.length; index += 1) {
    const exponential = Math.exp(scaledLogits[index]! - maximumScaledLogit);
    exponentials[index] = exponential;
    denominator += exponential;
  }
  for (let index = 0; index < probabilities.length; index += 1) {
    probabilities[index] = exponentials[index]! / denominator;
  }
  return {
    temperature,
    scaledLogits,
    maximumScaledLogit,
    exponentials,
    normalizationSum: denominator,
    probabilities,
  };
}

function softmax(logits: Float64Array, temperature = 1): Float64Array {
  return softmaxTrace(logits, temperature).probabilities;
}

function probabilityMatrix(logits: Matrix): Matrix {
  const probabilities = zeroMatrix(logits.rows, logits.columns);
  for (let row = 0; row < logits.rows; row += 1) {
    const offset = row * logits.columns;
    const distribution = softmax(logits.data.slice(offset, offset + logits.columns));
    probabilities.data.set(distribution, offset);
  }
  return probabilities;
}

function characterPredictions(
  logits: Float64Array,
  probabilities: Float64Array,
): CharacterPrediction[] {
  return Array.from(probabilities, (probability, tokenId) => ({
    tokenId,
    character: VOCABULARY[tokenId]!,
    logit: logits[tokenId]!,
    probability,
  }));
}

export function forward(
  model: TransformerModel,
  inputTokenIds: readonly number[],
): ForwardTrace {
  if (inputTokenIds.length === 0) {
    throw new RangeError('Forward inference needs at least one token.');
  }
  for (const tokenId of inputTokenIds) {
    if (!Number.isInteger(tokenId) || tokenId < 0 || tokenId >= MODEL_DIMENSIONS.vocabularySize) {
      throw new RangeError(`Token ID ${tokenId} is outside the vocabulary.`);
    }
  }

  const { contextLength, width } = MODEL_DIMENSIONS;
  const discardedContextTokenIds = inputTokenIds.slice(
    0,
    Math.max(0, inputTokenIds.length - contextLength),
  );
  const contextTokenIds = inputTokenIds.slice(-contextLength);
  const tokenEmbeddings = zeroMatrix(contextTokenIds.length, width);
  const positionEmbeddings = zeroMatrix(contextTokenIds.length, width);
  for (let position = 0; position < contextTokenIds.length; position += 1) {
    const tokenId = contextTokenIds[position]!;
    for (let column = 0; column < width; column += 1) {
      tokenEmbeddings.data[position * width + column] =
        model.parameters.tokenEmbedding.data[tokenId * width + column]!;
      positionEmbeddings.data[position * width + column] =
        model.parameters.positionEmbedding.data[position * width + column]!;
    }
  }
  const embeddings = addMatrices(tokenEmbeddings, positionEmbeddings);

  let hidden = embeddings;
  const layers: TransformerLayerTrace[] = [];
  for (const block of model.parameters.blocks) {
    const normalizedAttention = normalizeRows(hidden, block.attentionNorm);
    const attentionTrace = attention(normalizedAttention, block);
    const attentionProjection = applyLinear(attentionTrace.attendedHeads, block.attentionOutput);
    const afterAttentionResidual = addMatrices(hidden, attentionProjection);
    const normalizedMlp = normalizeRows(afterAttentionResidual, block.mlpNorm);
    const mlpPreActivation = applyLinear(normalizedMlp, block.mlpIn);
    const mlpActivation = zeroMatrix(mlpPreActivation.rows, mlpPreActivation.columns);
    for (let index = 0; index < mlpPreActivation.data.length; index += 1) {
      mlpActivation.data[index] = Math.max(0, mlpPreActivation.data[index]!);
    }
    const mlpProjection = applyLinear(mlpActivation, block.mlpOut);
    hidden = addMatrices(afterAttentionResidual, mlpProjection);
    layers.push({
      normalizedAttention,
      ...attentionTrace,
      attentionProjection,
      afterAttentionResidual,
      normalizedMlp,
      mlpPreActivation,
      mlpActivation,
      mlpProjection,
      output: hidden,
    });
  }

  const finalNormalized = normalizeRows(hidden, model.parameters.finalNorm);
  const logits = applyLinear(finalNormalized, model.parameters.output);
  const probabilities = probabilityMatrix(logits);
  const lastOffset = (probabilities.rows - 1) * probabilities.columns;
  const nextLogits = logits.data.slice(lastOffset, lastOffset + logits.columns);
  const nextCharacterSoftmax = softmaxTrace(nextLogits);
  const nextProbabilities = nextCharacterSoftmax.probabilities;

  return {
    inputTokenIds: Array.from(inputTokenIds),
    discardedContextTokenIds,
    contextTokenIds,
    tokenEmbeddings,
    positionEmbeddings,
    embeddings,
    layers,
    finalNormalized,
    logits,
    probabilities,
    nextCharacterSoftmax,
    nextCharacterDistribution: characterPredictions(nextLogits, nextProbabilities),
  };
}

export type GenerationStrategy = 'greedy' | 'sample';

export interface DecodingSettings {
  strategy: GenerationStrategy;
  temperature: number;
  seed: number;
}

export interface GenerationOptions extends Partial<DecodingSettings> {
  maxNewTokens?: number;
  topK?: number;
  randomOffset?: number;
}

export interface GenerationStep {
  contextTokenIds: number[];
  selectedTokenId: number;
  selectedCandidate: CharacterPrediction;
  topPredictions: CharacterPrediction[];
  attentionRows: CompactAttentionRow[];
}

export interface CompactAttentionRow {
  layerIndex: number;
  heads: number;
  keys: number;
  data: Float64Array;
}

export interface GenerationReplay {
  forwardTrace: ForwardTrace;
  temperatureTrace: SoftmaxTrace;
}

export interface GenerationResult {
  seed: number;
  strategy: GenerationStrategy;
  temperature: number;
  promptTokenIds: number[];
  generatedTokenIds: number[];
  generatedText: string;
  steps: GenerationStep[];
  finalTrace: ForwardTrace | null;
  finalTemperatureTrace: SoftmaxTrace | null;
  stoppedOnNewline: boolean;
}

function selectTopPredictions(
  predictions: CharacterPrediction[],
  count: number,
): CharacterPrediction[] {
  return predictions
    .slice()
    .sort((left, right) => right.probability - left.probability || left.tokenId - right.tokenId)
    .slice(0, count);
}

function compactAttentionRows(trace: ForwardTrace): CompactAttentionRow[] {
  return trace.layers.map((layer, layerIndex) => {
    const { heads, queries, keys, data } = layer.attentionWeights;
    const lastQuery = queries - 1;
    const compactData = new Float64Array(heads * keys);
    for (let head = 0; head < heads; head += 1) {
      const sourceOffset = (head * queries + lastQuery) * keys;
      compactData.set(data.subarray(sourceOffset, sourceOffset + keys), head * keys);
    }
    return { layerIndex, heads, keys, data: compactData };
  });
}

function selectSample(probabilities: Float64Array, random: () => number): number {
  const threshold = random();
  let cumulative = 0;
  for (let tokenId = 0; tokenId < probabilities.length; tokenId += 1) {
    cumulative += probabilities[tokenId]!;
    if (threshold < cumulative) return tokenId;
  }
  return probabilities.length - 1;
}

export function generate(
  model: TransformerModel,
  promptTokenIds: readonly number[],
  options: GenerationOptions = {},
): GenerationResult {
  const strategy = options.strategy ?? 'greedy';
  const temperature = options.temperature ?? 1;
  const seed = options.seed ?? 1;
  const maxNewTokens = options.maxNewTokens ?? MODEL_DIMENSIONS.contextLength;
  const topK = options.topK ?? 5;
  const randomOffset = options.randomOffset ?? 0;
  if (temperature < 0 || (strategy === 'sample' && temperature === 0)) {
    throw new RangeError('Sampling temperature must be greater than zero.');
  }
  if (!Number.isInteger(maxNewTokens) || maxNewTokens < 0) {
    throw new RangeError('Maximum new tokens must be a non-negative integer.');
  }
  if (!Number.isInteger(randomOffset) || randomOffset < 0) {
    throw new RangeError('Random offset must be a non-negative integer.');
  }

  const random = seededRandom(seed);
  for (let draw = 0; draw < randomOffset; draw += 1) random();
  const generatedTokenIds: number[] = [];
  const steps: GenerationStep[] = [];
  let finalTrace: ForwardTrace | null = null;
  let finalTemperatureTrace: SoftmaxTrace | null = null;
  let stoppedOnNewline = false;

  for (let stepIndex = 0; stepIndex < maxNewTokens; stepIndex += 1) {
    const contextTokenIds = [...promptTokenIds, ...generatedTokenIds]
      .slice(-MODEL_DIMENSIONS.contextLength);
    const trace = forward(model, contextTokenIds);
    const logits = Float64Array.from(
      trace.nextCharacterDistribution,
      (prediction) => prediction.logit,
    );
    const temperatureTrace = softmaxTrace(logits, temperature);
    const probabilities = temperatureTrace.probabilities;
    const predictions = characterPredictions(logits, probabilities);
    const selectedTokenId = strategy === 'greedy'
      ? selectTopPredictions(predictions, 1)[0]!.tokenId
      : selectSample(probabilities, random);

    generatedTokenIds.push(selectedTokenId);
    steps.push({
      contextTokenIds,
      selectedTokenId,
      selectedCandidate: predictions.find((prediction) => prediction.tokenId === selectedTokenId)!,
      topPredictions: selectTopPredictions(predictions, topK),
      attentionRows: compactAttentionRows(trace),
    });
    finalTrace = trace;
    finalTemperatureTrace = temperatureTrace;
    if (selectedTokenId === VOCABULARY.indexOf('\n')) {
      stoppedOnNewline = true;
      break;
    }
  }

  return {
    seed: seed >>> 0,
    strategy,
    temperature,
    promptTokenIds: Array.from(promptTokenIds),
    generatedTokenIds,
    generatedText: decode(generatedTokenIds),
    steps,
    finalTrace,
    finalTemperatureTrace,
    stoppedOnNewline,
  };
}

export function replayGenerationStep(
  model: TransformerModel,
  generation: GenerationResult,
  stepIndex: number,
): GenerationReplay {
  const step = generation.steps[stepIndex];
  if (step === undefined) {
    throw new RangeError(`Generation step ${stepIndex} does not exist.`);
  }
  const forwardTrace = forward(model, step.contextTokenIds);
  const logits = Float64Array.from(
    forwardTrace.nextCharacterDistribution,
    (prediction) => prediction.logit,
  );
  return {
    forwardTrace,
    temperatureTrace: softmaxTrace(logits, generation.temperature),
  };
}
