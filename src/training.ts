import {
  createModel,
  forward,
  generate,
  MODEL_DIMENSIONS,
  type LayerNormParameters,
  type LinearParameters,
  type Matrix,
  type ModelParameters,
  type TransformerBlockParameters,
  type TransformerModel,
  type TransformerLayerTrace,
} from './model.js';
import { tokenize } from './tokenizer.js';

export const TRAINING_EXCHANGES = Object.freeze([
  { user: 'hello', bot: 'hi!' },
  { user: 'what is your name?', bot: 'i am tiny.' },
  { user: 'how are you?', bot: 'i am fine.' },
  { user: 'what can you do?', bot: 'i can talk a bit.' },
  { user: 'who made you?', bot: 'a curious human.' },
  { user: 'are you smart?', bot: 'no, i am tiny.' },
  { user: 'bye', bot: 'see you!' },
  { user: 'thanks', bot: "you're welcome!" },
]);

export interface TrainingSettings {
  seed: number;
  steps: number;
  learningRate: number;
  beta1: number;
  beta2: number;
  epsilon: number;
}

export const DEFAULT_TRAINING_OPTIONS: Readonly<TrainingSettings> = Object.freeze({
  seed: 1337,
  steps: 80,
  learningRate: 0.01,
  beta1: 0.9,
  beta2: 0.999,
  epsilon: 1e-8,
});

export type TrainingOptions = Partial<TrainingSettings>;

export interface TrainingResult {
  model: TransformerModel;
  settings: TrainingSettings;
  seed: number;
  steps: number;
  loss: number;
  initialLoss: number;
  decodedReplies: string[];
}

export function createTrainingSequences(): number[][] {
  return TRAINING_EXCHANGES.map(({ user, bot }) => tokenize(
    `user: ${user}\nbot: ${bot}\n`,
  ).tokenIds);
}

function zeroMatrixLike(matrix: Matrix): Matrix {
  return { rows: matrix.rows, columns: matrix.columns, data: new Float64Array(matrix.data.length) };
}

function zeroLinearLike(linear: LinearParameters): LinearParameters {
  return { weight: zeroMatrixLike(linear.weight), bias: new Float64Array(linear.bias.length) };
}

function zeroNormLike(norm: LayerNormParameters): LayerNormParameters {
  return { scale: new Float64Array(norm.scale.length), bias: new Float64Array(norm.bias.length) };
}

function zeroBlockLike(block: TransformerBlockParameters): TransformerBlockParameters {
  return {
    attentionNorm: zeroNormLike(block.attentionNorm),
    query: zeroLinearLike(block.query),
    key: zeroLinearLike(block.key),
    value: zeroLinearLike(block.value),
    attentionOutput: zeroLinearLike(block.attentionOutput),
    mlpNorm: zeroNormLike(block.mlpNorm),
    mlpIn: zeroLinearLike(block.mlpIn),
    mlpOut: zeroLinearLike(block.mlpOut),
  };
}

function zeroParametersLike(parameters: ModelParameters): ModelParameters {
  return {
    tokenEmbedding: zeroMatrixLike(parameters.tokenEmbedding),
    positionEmbedding: zeroMatrixLike(parameters.positionEmbedding),
    blocks: parameters.blocks.map(zeroBlockLike),
    finalNorm: zeroNormLike(parameters.finalNorm),
    output: zeroLinearLike(parameters.output),
  };
}

function parameterArrays(parameters: ModelParameters): Float64Array[] {
  const arrays = [parameters.tokenEmbedding.data, parameters.positionEmbedding.data];
  for (const block of parameters.blocks) {
    arrays.push(block.attentionNorm.scale, block.attentionNorm.bias);
    arrays.push(
      block.query.weight.data, block.query.bias,
      block.key.weight.data, block.key.bias,
      block.value.weight.data, block.value.bias,
      block.attentionOutput.weight.data, block.attentionOutput.bias,
    );
    arrays.push(block.mlpNorm.scale, block.mlpNorm.bias);
    arrays.push(block.mlpIn.weight.data, block.mlpIn.bias);
    arrays.push(block.mlpOut.weight.data, block.mlpOut.bias);
  }
  arrays.push(parameters.finalNorm.scale, parameters.finalNorm.bias);
  arrays.push(parameters.output.weight.data, parameters.output.bias);
  return arrays;
}

function copyParameters(parameters: ModelParameters): ModelParameters {
  const copyMatrix = (matrix: Matrix): Matrix => ({
    rows: matrix.rows,
    columns: matrix.columns,
    data: new Float64Array(matrix.data),
  });
  const copyLinear = (linear: LinearParameters): LinearParameters => ({
    weight: copyMatrix(linear.weight),
    bias: new Float64Array(linear.bias),
  });
  const copyNorm = (norm: LayerNormParameters): LayerNormParameters => ({
    scale: new Float64Array(norm.scale),
    bias: new Float64Array(norm.bias),
  });
  const copyBlock = (block: TransformerBlockParameters): TransformerBlockParameters => ({
    attentionNorm: copyNorm(block.attentionNorm),
    query: copyLinear(block.query),
    key: copyLinear(block.key),
    value: copyLinear(block.value),
    attentionOutput: copyLinear(block.attentionOutput),
    mlpNorm: copyNorm(block.mlpNorm),
    mlpIn: copyLinear(block.mlpIn),
    mlpOut: copyLinear(block.mlpOut),
  });
  return {
    tokenEmbedding: copyMatrix(parameters.tokenEmbedding),
    positionEmbedding: copyMatrix(parameters.positionEmbedding),
    blocks: parameters.blocks.map(copyBlock),
    finalNorm: copyNorm(parameters.finalNorm),
    output: copyLinear(parameters.output),
  };
}

export function applySgdUpdate(
  model: TransformerModel,
  gradients: ModelParameters,
  learningRate: number,
): TransformerModel {
  const parameters = copyParameters(model.parameters);
  const parameterGroups = parameterArrays(parameters);
  const gradientGroups = parameterArrays(gradients);
  for (let group = 0; group < parameterGroups.length; group += 1) {
    const values = parameterGroups[group]!;
    const groupGradients = gradientGroups[group]!;
    for (let index = 0; index < values.length; index += 1) {
      values[index] = values[index]! - learningRate * groupGradients[index]!;
    }
  }
  return { seed: model.seed, parameters };
}

function addMatricesInPlace(target: Matrix, source: Matrix): void {
  for (let index = 0; index < target.data.length; index += 1) {
    target.data[index] = target.data[index]! + source.data[index]!;
  }
}

function backwardLinear(
  input: Matrix,
  parameters: LinearParameters,
  upstream: Matrix,
  gradients: LinearParameters,
): Matrix {
  const inputGradient = zeroMatrixLike(input);
  const inputWidth = parameters.weight.columns;
  const outputWidth = parameters.weight.rows;
  for (let row = 0; row < input.rows; row += 1) {
    const inputOffset = row * inputWidth;
    const outputOffset = row * outputWidth;
    for (let outputIndex = 0; outputIndex < outputWidth; outputIndex += 1) {
      const gradient = upstream.data[outputOffset + outputIndex]!;
      gradients.bias[outputIndex] = gradients.bias[outputIndex]! + gradient;
      const weightOffset = outputIndex * inputWidth;
      for (let inputIndex = 0; inputIndex < inputWidth; inputIndex += 1) {
        gradients.weight.data[weightOffset + inputIndex] =
          gradients.weight.data[weightOffset + inputIndex]!
          + gradient * input.data[inputOffset + inputIndex]!;
        inputGradient.data[inputOffset + inputIndex] =
          inputGradient.data[inputOffset + inputIndex]!
          + gradient * parameters.weight.data[weightOffset + inputIndex]!;
      }
    }
  }
  return inputGradient;
}

function backwardLayerNorm(
  input: Matrix,
  parameters: LayerNormParameters,
  upstream: Matrix,
  gradients: LayerNormParameters,
): Matrix {
  const width = input.columns;
  const inputGradient = zeroMatrixLike(input);
  for (let row = 0; row < input.rows; row += 1) {
    const offset = row * width;
    let mean = 0;
    for (let column = 0; column < width; column += 1) {
      mean += input.data[offset + column]!;
    }
    mean /= width;
    let variance = 0;
    for (let column = 0; column < width; column += 1) {
      const difference = input.data[offset + column]! - mean;
      variance += difference * difference;
    }
    variance /= width;
    const inverseStandardDeviation = 1 / Math.sqrt(variance + 1e-5);
    let meanNormalizedGradient = 0;
    let meanNormalizedProduct = 0;
    for (let column = 0; column < width; column += 1) {
      const normalized = (input.data[offset + column]! - mean) * inverseStandardDeviation;
      const outputGradient = upstream.data[offset + column]!;
      const normalizedGradient = outputGradient * parameters.scale[column]!;
      gradients.scale[column] = gradients.scale[column]! + outputGradient * normalized;
      gradients.bias[column] = gradients.bias[column]! + outputGradient;
      meanNormalizedGradient += normalizedGradient;
      meanNormalizedProduct += normalizedGradient * normalized;
    }
    meanNormalizedGradient /= width;
    meanNormalizedProduct /= width;
    for (let column = 0; column < width; column += 1) {
      const normalized = (input.data[offset + column]! - mean) * inverseStandardDeviation;
      const normalizedGradient = upstream.data[offset + column]! * parameters.scale[column]!;
      inputGradient.data[offset + column] = inverseStandardDeviation * (
        normalizedGradient - meanNormalizedGradient - normalized * meanNormalizedProduct
      );
    }
  }
  return inputGradient;
}

function backwardAttention(
  trace: TransformerLayerTrace,
  block: TransformerBlockParameters,
  gradients: TransformerBlockParameters,
  upstream: Matrix,
): Matrix {
  const { headCount, headWidth } = MODEL_DIMENSIONS;
  const sequenceLength = trace.query.rows;
  const width = trace.query.columns;
  const scale = 1 / Math.sqrt(headWidth);
  const queryGradient = zeroMatrixLike(trace.query);
  const keyGradient = zeroMatrixLike(trace.key);
  const valueGradient = zeroMatrixLike(trace.value);

  for (let head = 0; head < headCount; head += 1) {
    const headOffset = head * headWidth;
    for (let queryPosition = 0; queryPosition < sequenceLength; queryPosition += 1) {
      const weightOffset = (head * sequenceLength + queryPosition) * sequenceLength;
      const scoreGradients = new Float64Array(queryPosition + 1);
      let weightedScoreGradient = 0;
      for (let keyPosition = 0; keyPosition <= queryPosition; keyPosition += 1) {
        let weightGradient = 0;
        const keyOffset = keyPosition * width;
        const queryOffset = queryPosition * width;
        for (let component = 0; component < headWidth; component += 1) {
          const index = headOffset + component;
          const contextGradient = upstream.data[queryOffset + index]!;
          weightGradient += contextGradient * trace.value.data[keyOffset + index]!;
          valueGradient.data[keyOffset + index] = valueGradient.data[keyOffset + index]!
            + trace.attentionWeights.data[weightOffset + keyPosition]! * contextGradient;
        }
        const weight = trace.attentionWeights.data[weightOffset + keyPosition]!;
        scoreGradients[keyPosition] = weight * weightGradient;
        weightedScoreGradient += weight * weightGradient;
      }

      const queryOffset = queryPosition * width;
      for (let keyPosition = 0; keyPosition <= queryPosition; keyPosition += 1) {
        const keyOffset = keyPosition * width;
        const weight = trace.attentionWeights.data[weightOffset + keyPosition]!;
        const scoreGradient = (scoreGradients[keyPosition]! - weight * weightedScoreGradient) * scale;
        for (let component = 0; component < headWidth; component += 1) {
          const index = headOffset + component;
          queryGradient.data[queryOffset + index] = queryGradient.data[queryOffset + index]!
            + scoreGradient * trace.key.data[keyOffset + index]!;
          keyGradient.data[keyOffset + index] = keyGradient.data[keyOffset + index]!
            + scoreGradient * trace.query.data[queryOffset + index]!;
        }
      }
    }
  }

  const queryInputGradient = backwardLinear(
    trace.normalizedAttention,
    block.query,
    queryGradient,
    gradients.query,
  );
  const keyInputGradient = backwardLinear(
    trace.normalizedAttention,
    block.key,
    keyGradient,
    gradients.key,
  );
  const valueInputGradient = backwardLinear(
    trace.normalizedAttention,
    block.value,
    valueGradient,
    gradients.value,
  );
  addMatricesInPlace(queryInputGradient, keyInputGradient);
  addMatricesInPlace(queryInputGradient, valueInputGradient);
  return queryInputGradient;
}

function backwardFromTrace(
  model: TransformerModel,
  trace: ReturnType<typeof forward>,
  logitsGradient: Matrix,
  gradients: ModelParameters,
): void {
  let hiddenGradient = backwardLinear(
    trace.finalNormalized,
    model.parameters.output,
    logitsGradient,
    gradients.output,
  );
  const finalNormInput = trace.layers.length === 0
    ? trace.embeddings
    : trace.layers[trace.layers.length - 1]!.output;
  hiddenGradient = backwardLayerNorm(
    finalNormInput,
    model.parameters.finalNorm,
    hiddenGradient,
    gradients.finalNorm,
  );

  for (let layerIndex = trace.layers.length - 1; layerIndex >= 0; layerIndex -= 1) {
    const layer = trace.layers[layerIndex]!;
    const block = model.parameters.blocks[layerIndex]!;
    const blockGradients = gradients.blocks[layerIndex]!;

    const mlpActivationGradient = backwardLinear(
      layer.mlpActivation,
      block.mlpOut,
      hiddenGradient,
      blockGradients.mlpOut,
    );
    const preActivationGradient = zeroMatrixLike(layer.mlpPreActivation);
    for (let index = 0; index < preActivationGradient.data.length; index += 1) {
      if (layer.mlpPreActivation.data[index]! > 0) {
        preActivationGradient.data[index] = mlpActivationGradient.data[index]!;
      }
    }
    const normalizedMlpGradient = backwardLinear(
      layer.normalizedMlp,
      block.mlpIn,
      preActivationGradient,
      blockGradients.mlpIn,
    );
    const afterAttentionGradient = zeroMatrixLike(hiddenGradient);
    afterAttentionGradient.data.set(hiddenGradient.data);
    addMatricesInPlace(afterAttentionGradient, backwardLayerNorm(
      layer.afterAttentionResidual,
      block.mlpNorm,
      normalizedMlpGradient,
      blockGradients.mlpNorm,
    ));

    const attendedHeadsGradient = backwardLinear(
      layer.attendedHeads,
      block.attentionOutput,
      afterAttentionGradient,
      blockGradients.attentionOutput,
    );
    const normalizedAttentionGradient = backwardAttention(
      layer,
      block,
      blockGradients,
      attendedHeadsGradient,
    );
    addMatricesInPlace(afterAttentionGradient, backwardLayerNorm(
      layerIndex === 0 ? trace.embeddings : trace.layers[layerIndex - 1]!.output,
      block.attentionNorm,
      normalizedAttentionGradient,
      blockGradients.attentionNorm,
    ));
    hiddenGradient = afterAttentionGradient;
  }

  for (let position = 0; position < trace.contextTokenIds.length; position += 1) {
    const tokenId = trace.contextTokenIds[position]!;
    for (let column = 0; column < MODEL_DIMENSIONS.width; column += 1) {
      const gradient = hiddenGradient.data[position * MODEL_DIMENSIONS.width + column]!;
      const tokenIndex = tokenId * MODEL_DIMENSIONS.width + column;
      const positionIndex = position * MODEL_DIMENSIONS.width + column;
      gradients.tokenEmbedding.data[tokenIndex] = gradients.tokenEmbedding.data[tokenIndex]! + gradient;
      gradients.positionEmbedding.data[positionIndex] =
        gradients.positionEmbedding.data[positionIndex]! + gradient;
    }
  }
}

function validateSequences(sequences: readonly (readonly number[])[]): number {
  let targetCount = 0;
  for (const sequence of sequences) {
    if (sequence.length < 2) {
      throw new RangeError('Training sequences need at least two characters.');
    }
    if (sequence.length > MODEL_DIMENSIONS.contextLength + 1) {
      throw new RangeError(`Training sequences may contain at most ${MODEL_DIMENSIONS.contextLength + 1} characters.`);
    }
    targetCount += sequence.length - 1;
  }
  if (targetCount === 0) throw new RangeError('Training needs at least one sequence.');
  return targetCount;
}

function lossForTrace(
  trace: ReturnType<typeof forward>,
  sequence: readonly number[],
  logitsGradient?: Matrix,
): number {
  let loss = 0;
  for (let position = 0; position < sequence.length - 1; position += 1) {
    const targetTokenId = sequence[position + 1]!;
    const offset = position * trace.logits.columns;
    let maximum = Number.NEGATIVE_INFINITY;
    for (let tokenId = 0; tokenId < trace.logits.columns; tokenId += 1) {
      maximum = Math.max(maximum, trace.logits.data[offset + tokenId]!);
    }
    let exponentialSum = 0;
    for (let tokenId = 0; tokenId < trace.logits.columns; tokenId += 1) {
      exponentialSum += Math.exp(trace.logits.data[offset + tokenId]! - maximum);
    }
    loss += maximum + Math.log(exponentialSum) - trace.logits.data[offset + targetTokenId]!;
    if (logitsGradient !== undefined) {
      for (let tokenId = 0; tokenId < trace.logits.columns; tokenId += 1) {
        logitsGradient.data[offset + tokenId] = trace.probabilities.data[offset + tokenId]!;
      }
      logitsGradient.data[offset + targetTokenId] =
        logitsGradient.data[offset + targetTokenId]! - 1;
    }
  }
  return loss;
}

export function trainingLoss(
  model: TransformerModel,
  sequences: readonly (readonly number[])[],
): number {
  const targetCount = validateSequences(sequences);
  let totalLoss = 0;
  for (const sequence of sequences) {
    const trace = forward(model, sequence.slice(0, -1));
    totalLoss += lossForTrace(trace, sequence);
  }
  return totalLoss / targetCount;
}

export interface LossAndGradients {
  loss: number;
  gradients: ModelParameters;
}

export function computeLossAndGradients(
  model: TransformerModel,
  sequences: readonly (readonly number[])[],
): LossAndGradients {
  const targetCount = validateSequences(sequences);
  const gradients = zeroParametersLike(model.parameters);
  let totalLoss = 0;
  for (const sequence of sequences) {
    const trace = forward(model, sequence.slice(0, -1));
    const logitsGradient = zeroMatrixLike(trace.logits);
    totalLoss += lossForTrace(trace, sequence, logitsGradient);
    backwardFromTrace(model, trace, logitsGradient, gradients);
  }
  const inverseTargetCount = 1 / targetCount;
  for (const values of parameterArrays(gradients)) {
    for (let index = 0; index < values.length; index += 1) {
      values[index] = values[index]! * inverseTargetCount;
    }
  }
  return { loss: totalLoss * inverseTargetCount, gradients };
}

export interface AdamTrainingSnapshot extends LossAndGradients {
  step: number;
  model: TransformerModel;
}

export interface AdamTrainingSession {
  step(): number;
  snapshot(): AdamTrainingSnapshot;
}

function validatedTrainingSettings(options: TrainingOptions): TrainingSettings {
  const settings = { ...DEFAULT_TRAINING_OPTIONS, ...options };
  if (!Number.isInteger(settings.steps) || settings.steps < 0) {
    throw new RangeError('Training steps must be a non-negative integer.');
  }
  if (!(settings.learningRate > 0) || !(settings.beta1 >= 0 && settings.beta1 < 1)
    || !(settings.beta2 >= 0 && settings.beta2 < 1) || !(settings.epsilon > 0)) {
    throw new RangeError('Adam requires a positive learning rate and epsilon and betas in [0, 1).');
  }
  return settings;
}

export function createAdamTrainingSession(
  initialModel: TransformerModel,
  options: TrainingOptions = {},
): AdamTrainingSession {
  const settings = validatedTrainingSettings(options);
  const sequences = createTrainingSequences();
  const targetCount = validateSequences(sequences);
  if (targetCount !== 276) {
    throw new Error(`The ordered corpus must contain 276 next-character targets, received ${targetCount}.`);
  }

  const model: TransformerModel = {
    seed: initialModel.seed,
    parameters: copyParameters(initialModel.parameters),
  };
  const firstMoments = parameterArrays(zeroParametersLike(model.parameters));
  const secondMoments = parameterArrays(zeroParametersLike(model.parameters));
  const parameters = parameterArrays(model.parameters);
  let stepNumber = 0;

  function step(): number {
    if (stepNumber >= settings.steps) {
      throw new RangeError('Training session reached its configured step limit.');
    }

    const { loss, gradients } = computeLossAndGradients(model, sequences);
    const gradientArrays = parameterArrays(gradients);
    const nextStep = stepNumber + 1;
    const firstCorrection = 1 - settings.beta1 ** nextStep;
    const secondCorrection = 1 - settings.beta2 ** nextStep;
    for (let group = 0; group < parameters.length; group += 1) {
      const parameterValues = parameters[group]!;
      const gradientValues = gradientArrays[group]!;
      const firstMoment = firstMoments[group]!;
      const secondMoment = secondMoments[group]!;
      for (let index = 0; index < parameterValues.length; index += 1) {
        const gradient = gradientValues[index]!;
        firstMoment[index] = settings.beta1 * firstMoment[index]!
          + (1 - settings.beta1) * gradient;
        secondMoment[index] = settings.beta2 * secondMoment[index]!
          + (1 - settings.beta2) * gradient * gradient;
        const correctedFirst = firstMoment[index]! / firstCorrection;
        const correctedSecond = secondMoment[index]! / secondCorrection;
        parameterValues[index] = parameterValues[index]! - settings.learningRate * correctedFirst
          / (Math.sqrt(correctedSecond) + settings.epsilon);
      }
    }
    stepNumber = nextStep;
    return loss;
  }

  function snapshot(): AdamTrainingSnapshot {
    const { loss, gradients } = computeLossAndGradients(model, sequences);
    return {
      step: stepNumber,
      model: { seed: model.seed, parameters: copyParameters(model.parameters) },
      loss,
      gradients,
    };
  }

  return { step, snapshot };
}

function decodeReplies(model: TransformerModel): string[] {
  return TRAINING_EXCHANGES.map(({ user }) => {
    const prompt = tokenize(`user: ${user}\nbot: `).tokenIds;
    return generate(model, prompt, {
      strategy: 'greedy',
      maxNewTokens: MODEL_DIMENSIONS.contextLength,
    }).generatedText;
  });
}

export function trainModel(options: TrainingOptions = {}): TrainingResult {
  const settings = validatedTrainingSettings(options);
  const model = createModel(settings.seed);
  const session = createAdamTrainingSession(model, settings);
  const initialLoss = session.snapshot().loss;

  for (let step = 0; step < settings.steps; step += 1) session.step();
  const finalSnapshot = session.snapshot();
  return {
    model: finalSnapshot.model,
    settings,
    seed: finalSnapshot.model.seed,
    steps: settings.steps,
    loss: finalSnapshot.loss,
    initialLoss,
    decodedReplies: decodeReplies(finalSnapshot.model),
  };
}
