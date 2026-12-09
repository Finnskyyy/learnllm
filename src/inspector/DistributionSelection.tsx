import {
  softmaxTrace,
  type CharacterPrediction,
  type DecodingSettings,
  type SoftmaxTrace,
} from '../model.js';
import { decode } from '../tokenizer.js';
import { inspectorCopy } from './copy.js';

interface DistributionSelectionProps {
  station: 'Probabilities' | 'Selection';
  logits: Float64Array;
  settings: DecodingSettings;
  decodingDraft: DecodingSettings;
  tracedCandidate: CharacterPrediction;
  selectedPrediction?: CharacterPrediction;
  onDecodingDraftChange: (settings: DecodingSettings) => void;
  onReplayWithSettings: () => void;
  replayDisabled: boolean;
}

function formatNumber(value: number): string {
  return value.toFixed(12);
}

function visibleCharacter(character: string): string {
  if (character === ' ') return inspectorCopy.spaceCharacter;
  if (character === '\n') return inspectorCopy.newlineCharacter;
  return character;
}

function SoftmaxValues({
  logits,
  trace,
  tracedCandidate,
}: {
  logits: Float64Array;
  trace: SoftmaxTrace;
  tracedCandidate: CharacterPrediction;
}) {
  return (
    <div className="trace-values-section">
      <p className="softmax-explanation">{inspectorCopy.softmaxExplanation}</p>
      <dl className="softmax-summary">
        <div>
          <dt>{inspectorCopy.temperatureUsed}</dt>
          <dd><output aria-label={inspectorCopy.temperatureUsed}>{formatNumber(trace.temperature)}</output></dd>
        </div>
        <div>
          <dt>{inspectorCopy.maximumScaledLogit}</dt>
          <dd><output aria-label={inspectorCopy.maximumScaledLogit}>{formatNumber(trace.maximumScaledLogit)}</output></dd>
        </div>
        <div>
          <dt>{inspectorCopy.normalizationSum}</dt>
          <dd><output aria-label={inspectorCopy.normalizationSum}>{formatNumber(trace.normalizationSum)}</output></dd>
        </div>
      </dl>
      <div className="distribution-table-scroll">
        <table className="distribution-table">
          <thead>
            <tr>
              <th scope="col">{inspectorCopy.character}</th>
              <th scope="col">{inspectorCopy.rawLogit}</th>
              <th scope="col">{inspectorCopy.scaledLogit}</th>
              <th scope="col">{inspectorCopy.shiftedExponential}</th>
              <th scope="col">{inspectorCopy.probability}</th>
            </tr>
          </thead>
          <tbody>
            {Array.from(logits, (logit, tokenId) => (
              <tr
                data-candidate={tokenId === tracedCandidate.tokenId ? 'traced' : undefined}
                data-testid="trace-distribution-value"
                data-token-id={tokenId}
                key={tokenId}
              >
                <th scope="row">
                  <span>{decode([tokenId]) === ' ' ? 'space' : decode([tokenId]) === '\n' ? 'newline' : decode([tokenId])}</span>
                  <small>#{tokenId}</small>
                </th>
                <td><output aria-label={inspectorCopy.rawLogitFor(tokenId)}>{formatNumber(logit)}</output></td>
                <td><output aria-label={inspectorCopy.scaledLogitFor(tokenId)}>{formatNumber(trace.scaledLogits[tokenId]!)}</output></td>
                <td><output aria-label={inspectorCopy.shiftedExponentialFor(tokenId)}>{formatNumber(trace.exponentials[tokenId]!)}</output></td>
                <td><output aria-label={inspectorCopy.probabilityFor(tokenId)}>{formatNumber(trace.probabilities[tokenId]!)}</output></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function SelectionControls({
  decodingDraft,
  onDecodingDraftChange,
  onReplayWithSettings,
  replayDisabled,
}: Pick<DistributionSelectionProps, 'decodingDraft' | 'onDecodingDraftChange' | 'onReplayWithSettings' | 'replayDisabled'>) {
  function updateDraft(patch: Partial<DecodingSettings>) {
    onDecodingDraftChange({ ...decodingDraft, ...patch });
  }

  return (
    <div className="selection-controls">
      <label>
        <span>{inspectorCopy.decodingStrategy}</span>
        <select
          aria-label={inspectorCopy.decodingStrategy}
          value={decodingDraft.strategy}
          onChange={(event) => updateDraft({ strategy: event.currentTarget.value as DecodingSettings['strategy'] })}
        >
          <option value="greedy">{inspectorCopy.greedy}</option>
          <option value="sample">{inspectorCopy.seededSampling}</option>
        </select>
      </label>
      <label>
        <span>{inspectorCopy.temperature}</span>
        <input
          aria-label={inspectorCopy.temperature}
          type="number"
          min="0.1"
          step="0.1"
          value={decodingDraft.temperature}
          onChange={(event) => {
            const temperature = Number(event.currentTarget.value);
            if (Number.isFinite(temperature) && temperature > 0) updateDraft({ temperature });
          }}
        />
      </label>
      <label>
        <span>{inspectorCopy.samplingSeed}</span>
        <input
          aria-label={inspectorCopy.samplingSeed}
          type="number"
          min="0"
          step="1"
          value={decodingDraft.seed}
          onChange={(event) => {
            const seed = Number(event.currentTarget.value);
            if (Number.isInteger(seed) && seed >= 0) updateDraft({ seed });
          }}
        />
      </label>
      <button disabled={replayDisabled} onClick={onReplayWithSettings} type="button">
        {inspectorCopy.replayWithSettings}
      </button>
    </div>
  );
}

export function DistributionSelection({
  station,
  logits,
  settings,
  decodingDraft,
  tracedCandidate,
  selectedPrediction,
  onDecodingDraftChange,
  onReplayWithSettings,
  replayDisabled,
}: DistributionSelectionProps) {
  if (station === 'Probabilities') {
    return (
      <SoftmaxValues
        logits={logits}
        trace={softmaxTrace(logits, settings.temperature)}
        tracedCandidate={tracedCandidate}
      />
    );
  }

  const temperatureTrace = softmaxTrace(logits, settings.temperature);
  const mostLikelyTokenId = temperatureTrace.probabilities.reduce((best, probability, tokenId) => (
    probability > temperatureTrace.probabilities[best]! ? tokenId : best
  ), 0);

  return (
    <div className="trace-values-section">
      <h4>{inspectorCopy.selection}</h4>
      <p
        className="selected-output-value"
        data-testid="selected-output-value"
        data-token-id={tracedCandidate.tokenId}
      >
        {selectedPrediction ? (
          <>
            {inspectorCopy.chosenCharacter}: {visibleCharacter(selectedPrediction.character)}
            {' · '}{inspectorCopy.tokenId(selectedPrediction.tokenId)}
            {' · '}score before chances (logit) {formatNumber(selectedPrediction.logit)}
            {' · '}{inspectorCopy.probability} {formatNumber(selectedPrediction.probability)}
          </>
        ) : (
          <>
            {inspectorCopy.notYetChosen} {inspectorCopy.mostLikely}: {visibleCharacter(decode([mostLikelyTokenId]))}
            {' · '}score before chances (logit) {formatNumber(tracedCandidate.logit)}
            {' · '}{inspectorCopy.probability} {formatNumber(tracedCandidate.probability)}
          </>
        )}
      </p>
      <p className="selection-method">{inspectorCopy.methodUsed(settings.strategy, settings.seed, settings.temperature)}</p>
      <SelectionControls
        decodingDraft={decodingDraft}
        onDecodingDraftChange={onDecodingDraftChange}
        onReplayWithSettings={onReplayWithSettings}
        replayDisabled={replayDisabled}
      />
    </div>
  );
}
