import { useMemo, useState } from 'react';
import { copy } from './copy.js';
import { useLearningLevel } from './learning-level.js';
import {
  createModel,
  forward,
  MODEL_DIMENSIONS,
  type CharacterPrediction,
  type TransformerModel,
} from './model.js';
import {
  applySgdUpdate,
  computeLossAndGradients,
  TRAINING_EXCHANGES,
} from './training.js';
import { decode, tokenize, VOCABULARY } from './tokenizer.js';

const SEED = 1337;
const LEARNING_RATE = 0.01;
const EXAMPLE = TRAINING_EXCHANGES[0]!;
const PROMPT = tokenize(`user: ${EXAMPLE.user}\nbot: `).tokenIds;
const EXAMPLE_SEQUENCE = tokenize(`user: ${EXAMPLE.user}\nbot: ${EXAMPLE.bot}\n`).tokenIds;
const EXAMPLE_TARGET = tokenize(EXAMPLE.bot).tokenIds[0]!;

interface SlowMotionTrainingProps {
  activeModel: TransformerModel;
  activeModelDescription: string;
  onModelChange: (model: TransformerModel, description: string) => void;
}

function displayCharacter(character: string): string {
  if (character === '\n') return copy.newlineLabel;
  if (character === ' ') return copy.spaceLabel;
  return character;
}

function formatNumber(value: number): string {
  return value.toFixed(12);
}

function highestProbabilityPrediction(
  distribution: readonly CharacterPrediction[],
): CharacterPrediction | null {
  return distribution.reduce<CharacterPrediction | null>((best, current) => (
    best === null || current.probability > best.probability ? current : best
  ), null);
}

function strongestOutputWeight(gradients: Float64Array, row: number): number {
  const firstIndex = row * MODEL_DIMENSIONS.width;
  let selectedIndex = firstIndex;
  for (let index = firstIndex + 1; index < firstIndex + MODEL_DIMENSIONS.width; index += 1) {
    if (Math.abs(gradients[index]!) > Math.abs(gradients[selectedIndex]!)) {
      selectedIndex = index;
    }
  }
  return selectedIndex;
}

export function SlowMotionTraining({
  activeModel,
  activeModelDescription,
  onModelChange,
}: SlowMotionTrainingProps) {
  const { level } = useLearningLevel();
  const [trainingModel, setTrainingModel] = useState(activeModel);
  const [trainingModelDescription, setTrainingModelDescription] = useState(activeModelDescription);
  const [hasReset, setHasReset] = useState(false);
  const [phase, setPhase] = useState(0);
  const [updatedModel, setUpdatedModel] = useState<TransformerModel | null>(null);
  const [selectedWeightIndex, setSelectedWeightIndex] = useState<number | null>(null);

  const walkthroughModel = hasReset ? trainingModel : activeModel;
  const walkthroughDescription = hasReset ? trainingModelDescription : activeModelDescription;

  const lossAndGradients = useMemo(
    () => walkthroughModel ? computeLossAndGradients(walkthroughModel, [EXAMPLE_SEQUENCE]) : null,
    [walkthroughModel],
  );
  const defaultWeightIndex = useMemo(
    () => lossAndGradients
      ? strongestOutputWeight(lossAndGradients.gradients.output.weight.data, EXAMPLE_TARGET)
      : 0,
    [lossAndGradients],
  );
  const weightIndex = selectedWeightIndex ?? defaultWeightIndex;
  const outputRow = Math.floor(weightIndex / MODEL_DIMENSIONS.width);
  const hiddenComponent = weightIndex % MODEL_DIMENSIONS.width;
  const selectedCharacter = VOCABULARY[outputRow]!;
  const selectedGradient = lossAndGradients?.gradients.output.weight.data[weightIndex] ?? 0;
  const weightBefore = walkthroughModel?.parameters.output.weight.data[weightIndex] ?? 0;
  const weightAfter = weightBefore - LEARNING_RATE * selectedGradient;
  const updatedWeight = updatedModel?.parameters.output.weight.data[weightIndex] ?? weightAfter;
  const predictionDistribution = walkthroughModel
    ? forward(walkthroughModel, PROMPT).nextCharacterDistribution
    : [];
  const prediction = highestProbabilityPrediction(predictionDistribution);
  const knownPrediction = predictionDistribution.find(({ character }) => character === VOCABULARY[EXAMPLE_TARGET]);
  const targetProbability = knownPrediction?.probability ?? 0;
  const targetPenalty = -Math.log(Math.max(targetProbability, Number.MIN_VALUE));
  const updatedDistribution = updatedModel
    ? forward(updatedModel, PROMPT).nextCharacterDistribution
    : [];
  const newPrediction = highestProbabilityPrediction(updatedDistribution);
  const updatedTargetProbability = updatedDistribution.find(
    ({ character }) => character === VOCABULARY[EXAMPLE_TARGET],
  )?.probability;

  function resetToSeed() {
    // A fresh object keeps the before and after model versions independent for replay.
    const resetModel = createModel(SEED);
    setTrainingModel(resetModel);
    setTrainingModelDescription('seeded random · seed 1337');
    setHasReset(true);
    setUpdatedModel(null);
    setSelectedWeightIndex(null);
    setPhase(0);
    onModelChange(resetModel, 'seeded random · seed 1337');
  }

  function selectPhase(nextPhase: number) {
    if (!hasReset) return;
    if ((nextPhase === 3 || nextPhase === 4) && !updatedModel && trainingModel && lossAndGradients) {
      const nextModel = applySgdUpdate(
        walkthroughModel,
        lossAndGradients.gradients,
        LEARNING_RATE,
      );
      setUpdatedModel(nextModel);
      onModelChange(nextModel, 'seeded random · 1 SGD update');
    }
    setPhase(nextPhase);
  }

  function selectOutputCharacter(row: number) {
    setSelectedWeightIndex(row * MODEL_DIMENSIONS.width + hiddenComponent);
  }

  function selectHiddenComponent(component: number) {
    setSelectedWeightIndex(outputRow * MODEL_DIMENSIONS.width + component);
  }

  return (
    <section
      className="slow-motion-training"
      aria-labelledby="slow-motion-title"
      data-tour-target="slow-motion"
      tabIndex={-1}
    >
      <div className="slow-motion-header">
        <div>
          <h2 id="slow-motion-title">{copy.slowMotion.title}</h2>
          <p className="slow-motion-description">{copy.slowMotion.description}</p>
        </div>
        <button className="slow-motion-reset" type="button" onClick={resetToSeed}>
          {copy.slowMotion.reset}
        </button>
      </div>

      <p className="slow-motion-model-status" role="status">
        {copy.slowMotion.modelStatus(activeModelDescription)}
      </p>
      <p className="slow-motion-model-status">
        {copy.slowMotion.trainingBasis(walkthroughDescription)}
      </p>

      <nav className="slow-motion-phases" aria-label={copy.slowMotion.phaseNavigation}>
        {copy.slowMotion.phases.map((label, index) => (
          <button
            className={phase === index ? 'is-selected' : ''}
            key={label}
            type="button"
            aria-label={label}
            aria-pressed={phase === index}
            disabled={!hasReset}
            onClick={() => selectPhase(index)}
          >
            <span className="slow-motion-phase-number">{index + 1}</span>
            {label}
          </button>
        ))}
      </nav>

      <div className="slow-motion-phase-content" aria-live="polite">
        {phase === 0 && (
          <div>
            <h3>{copy.slowMotion.phases[0]}</h3>
            <p className="slow-motion-phase-explanation">{copy.slowMotion.phaseExplanations[phase]![level]}</p>
            <p className="slow-motion-context"><span>{copy.slowMotion.contextLabel}</span><code>{copy.slowMotion.exampleContext}</code></p>
            <dl className="slow-motion-values">
              <div><dt>{copy.slowMotion.predictionLabel}</dt><dd>{prediction ? displayCharacter(prediction.character) : '—'}</dd></div>
              <div><dt>{copy.slowMotion.targetLabel}</dt><dd>{displayCharacter(decode([EXAMPLE_TARGET]))}</dd></div>
              <div><dt>{copy.slowMotion.probabilityLabel}</dt><dd>{prediction ? `${(prediction.probability * 100).toFixed(2)}%` : '—'}</dd></div>
              <div>
                <dt>{copy.slowMotion.targetProbabilityLabel}</dt>
                <dd><span aria-label={copy.slowMotion.targetProbabilityLabel}>{knownPrediction ? `${(targetProbability * 100).toFixed(8)}%` : '—'}</span></dd>
              </div>
            </dl>
          </div>
        )}

        {phase === 1 && (
          <div>
            <h3>{copy.slowMotion.phases[1]}</h3>
            <p className="slow-motion-phase-explanation">{copy.slowMotion.phaseExplanations[phase]![level]}</p>
            <p className="slow-motion-sequence">
              <code>{decode(EXAMPLE_SEQUENCE).replace(/\n/g, ' ↵ ')}</code>
            </p>
            <p className="slow-motion-target-count">
              {copy.slowMotion.targetCount(EXAMPLE_SEQUENCE.length - 1)}
            </p>
            <output className="slow-motion-number" aria-label={copy.slowMotion.lossOutputLabel}>
              {copy.slowMotion.lossPrefix} {lossAndGradients ? formatNumber(lossAndGradients.loss) : '—'}
            </output>
            <p className="slow-motion-target-count">
              {copy.slowMotion.targetPenaltyDescription(displayCharacter(decode([EXAMPLE_TARGET])), (targetProbability * 100).toFixed(2))}
            </p>
            <output className="slow-motion-number" aria-label={copy.slowMotion.targetPenaltyLabel}>
              {copy.slowMotion.targetPenaltyPrefix(displayCharacter(decode([EXAMPLE_TARGET])))} {formatNumber(targetPenalty)}
            </output>
          </div>
        )}

        {phase === 2 && (
          <div>
            <h3>{copy.slowMotion.phases[2]}</h3>
            <p className="slow-motion-phase-explanation">{copy.slowMotion.phaseExplanations[phase]![level]}</p>
            <output className="slow-motion-number" aria-label={copy.slowMotion.selectedGradientLabel}>
              {copy.slowMotion.gradientFormula(displayCharacter(selectedCharacter), hiddenComponent)}
              {' '}{formatNumber(selectedGradient)}
            </output>
          </div>
        )}

        {phase === 3 && (
          <div>
            <h3>{copy.slowMotion.updateTitle}</h3>
            <p className="slow-motion-phase-explanation">{copy.slowMotion.phaseExplanations[phase]![level]}</p>
            <div className="slow-motion-weight-controls">
              <label>
                <span>{copy.slowMotion.weightCharacter}</span>
                <select
                  aria-label={copy.slowMotion.weightCharacter}
                  value={outputRow}
                  onChange={(event) => selectOutputCharacter(Number(event.currentTarget.value))}
                >
                  {VOCABULARY.map((character, row) => (
                    <option key={`${row}-${character}`} value={row}>{displayCharacter(character)}</option>
                  ))}
                </select>
              </label>
              <label>
                <span>{copy.slowMotion.hiddenComponent}</span>
                <select
                  aria-label={copy.slowMotion.hiddenComponent}
                  value={hiddenComponent}
                  onChange={(event) => selectHiddenComponent(Number(event.currentTarget.value))}
                >
                  {Array.from({ length: MODEL_DIMENSIONS.width }, (_, component) => (
                    <option key={component} value={component}>{component}</option>
                  ))}
                </select>
              </label>
            </div>
            <div className="slow-motion-equation">
              <span>{copy.slowMotion.updateEquation}</span>
              <output aria-label={copy.slowMotion.weightUpdateArithmetic}>
                {formatNumber(weightBefore)} − {formatNumber(LEARNING_RATE)} × {formatNumber(selectedGradient)}
                {' = '}{formatNumber(updatedWeight)}
              </output>
              <span>{copy.slowMotion.updatedValueLabel}</span>
              <output aria-label={copy.slowMotion.selectedUpdatedWeight}>{formatNumber(updatedWeight)}</output>
            </div>
          </div>
        )}

        {phase === 4 && (
          <div>
            <h3>{copy.slowMotion.phases[4]}</h3>
            <p className="slow-motion-phase-explanation">{copy.slowMotion.phaseExplanations[phase]![level]}</p>
            <p>{copy.slowMotion.updatedPrediction}</p>
            <output className="slow-motion-prediction" aria-label={copy.slowMotion.updatedPredictionLabel}>
              {newPrediction ? displayCharacter(newPrediction.character) : '—'}
            </output>
            <p className="slow-motion-probability">
              {newPrediction ? `${copy.slowMotion.updatedProbabilityPrefix} ${(newPrediction.probability * 100).toFixed(2)}%` : '—'}
            </p>
            <p className="slow-motion-probability">
              {copy.slowMotion.updatedTargetProbabilityPrefix(displayCharacter(decode([EXAMPLE_TARGET])))}{' '}
              <span aria-label={copy.slowMotion.updatedTargetProbabilityLabel}>
                {updatedTargetProbability === undefined ? '—' : `${(updatedTargetProbability * 100).toFixed(8)}%`}
              </span>
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
