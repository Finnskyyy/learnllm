import { useEffect, useMemo, useState } from 'react';
import { countParameters, forward, MODEL_DIMENSIONS, softmaxTrace, type CharacterPrediction, type DecodingSettings, type GenerationStep, type TransformerModel } from '../model.js';
import { formatEightDecimalNumber } from '../number-format.js';
import { decode, tokenize } from '../tokenizer.js';
import { EmbeddingHeatmap } from './EmbeddingHeatmap.js';
import { LayerInspector } from './LayerInspector.js';
import { inspectorCopy } from './copy.js';
import { SequenceStrip } from './SequenceStrip.js';
import { DistributionSelection } from './DistributionSelection.js';
import { StationNavigation, type StationName } from './StationNavigation.js';
import { useLearningLevel } from '../learning-level.js';
import './inspector.css';

interface TraceInspectorProps {
  model: TransformerModel;
  modelDescription: string;
  inputText: string;
  message: string;
  contextTokenIds: number[];
  prediction: GenerationStep | null;
  settings: DecodingSettings;
  decodingDraft: DecodingSettings;
  onDecodingDraftChange: (settings: DecodingSettings) => void;
  onReplayWithSettings: () => void;
  replayDisabled: boolean;
}

function visibleCharacter(character: string): string {
  if (character === ' ') return inspectorCopy.spaceCharacter;
  if (character === '\n') return inspectorCopy.newlineCharacter;
  return character;
}

function TokenSequence({ tokenIds }: { tokenIds: readonly number[] }) {
  return (
    <ol aria-label={inspectorCopy.inputTokens} className="inspector-token-list">
      {tokenIds.map((tokenId, position) => {
        const character = decode([tokenId]);
        return (
          <li className="inspector-token" data-testid="token-chip" key={`${position}-${tokenId}`}>
            <span>{visibleCharacter(character)}</span>
            <code>{tokenId}</code>
          </li>
        );
      })}
    </ol>
  );
}

function TokenIds({ tokenIds }: { tokenIds: readonly number[] }) {
  return (
    <ol aria-label={inspectorCopy.inputTokens} className="inspector-id-list">
      {tokenIds.map((tokenId, position) => (
        <li key={`${position}-${tokenId}`}>
          <span>{position + 1}</span>
          <code data-testid="token-id-value">{tokenId}</code>
        </li>
      ))}
    </ol>
  );
}

function DistributionValues({
  title,
  values,
  valueName,
  tracedCandidate,
}: {
  title: string;
  values: Float64Array;
  valueName: string;
  tracedCandidate: CharacterPrediction;
}) {
  return (
    <div className="trace-values-section">
      <h4>{title}</h4>
      <ol aria-label={title} className="distribution-value-list">
        {Array.from(values, (value, tokenId) => (
          <li
            data-candidate={tokenId === tracedCandidate.tokenId ? 'traced' : undefined}
            data-testid="trace-distribution-value"
            data-token-id={tokenId}
            key={tokenId}
          >
            <span>{visibleCharacter(decode([tokenId]))}</span>
            <span>{inspectorCopy.tokenIdLabel(tokenId)}</span>
            <code aria-label={inspectorCopy.valueForToken(valueName, tokenId)}>{formatEightDecimalNumber(value)}</code>
          </li>
        ))}
      </ol>
    </div>
  );
}

function FinalNormalizedValues({ values, position }: { values: Float64Array; position: number }) {
  return (
    <div className="trace-values-section">
      <h4>{inspectorCopy.finalNormalized}</h4>
      <p className="final-normalized-context" data-testid="final-context-position">
        {inspectorCopy.finalContextPosition(position)}
      </p>
      <p className="final-normalized-explanation">{inspectorCopy.finalNormalizedExplanation}</p>
      <ol aria-label={inspectorCopy.finalNormalized} className="trace-value-list">
        {Array.from(values, (value, dimension) => (
          <li key={dimension}>
            <span>{inspectorCopy.dimensionNumber(dimension + 1)}</span>
            <code
              aria-label={inspectorCopy.finalNormalizedValue(dimension + 1)}
              data-testid="final-normalized-value"
            >
              {formatEightDecimalNumber(value)}
            </code>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function TraceInspector({
  model,
  modelDescription,
  inputText,
  message,
  contextTokenIds,
  prediction,
  settings,
  decodingDraft,
  onDecodingDraftChange,
  onReplayWithSettings,
  replayDisabled,
}: TraceInspectorProps) {
  const { level } = useLearningLevel();
  const [selectedStation, setSelectedStation] = useState<StationName>('Text');
  const [selectedPosition, setSelectedPosition] = useState(0);
  const tokenization = useMemo(() => tokenize(inputText), [inputText]);
  const messageTokenization = useMemo(() => tokenize(message), [message]);
  const trace = useMemo(() => forward(model, contextTokenIds), [contextTokenIds, model]);
  const context = trace.contextTokenIds;
  const position = Math.min(selectedPosition, Math.max(0, context.length - 1));
  const tokenId = context[position] ?? 0;
  const character = decode([tokenId]);
  const layerOne = trace.layers[0];
  const layerTwo = trace.layers[1];
  const layerTwoInput = layerOne?.output ?? trace.embeddings;
  const finalLogitOffset = (trace.logits.rows - 1) * trace.logits.columns;
  const nextLogits = trace.logits.data.subarray(finalLogitOffset, finalLogitOffset + trace.logits.columns);
  const finalNormalizedOffset = (trace.finalNormalized.rows - 1) * trace.finalNormalized.columns;
  const finalNormalized = trace.finalNormalized.data.subarray(
    finalNormalizedOffset,
    finalNormalizedOffset + trace.finalNormalized.columns,
  );
  const nextProbabilities = softmaxTrace(nextLogits, settings.temperature).probabilities;
  const parameters = countParameters(model);
  const temperatureDistribution: CharacterPrediction[] = trace.nextCharacterDistribution.map(
    (item) => ({ ...item, probability: nextProbabilities[item.tokenId]! }),
  );
  const repeatedPieces = useMemo(() => {
    const positionsByTokenId = new Map<number, number[]>();
    messageTokenization.tokenIds.forEach((id, position) => {
      const positions = positionsByTokenId.get(id) ?? [];
      positions.push(position);
      positionsByTokenId.set(id, positions);
    });
    const formattedPrefixLength = tokenize('user: ').tokenIds.length;
    const summaries = [...positionsByTokenId.entries()]
      .filter(([, positions]) => positions.length > 1)
      .slice(0, 1)
      .map(([id, positions]) => {
        const character = visibleCharacter(decode([id]));
        const count = positions.length;
        const firstPair = positions.slice(0, 2);
        const pieceLabel = character === 'space'
          ? 'spaces'
          : character === 'newline'
            ? 'newlines'
            : `${character} pieces`;
        const place = count === 2 ? `Both ${pieceLabel}` : `The first two ${pieceLabel}`;
        const turnPositions = firstPair.map((position) => position + formattedPrefixLength + 1);
        return `${place} use token ID ${id}, at full-turn positions ${turnPositions.join(' and ')}.`;
      });
    return summaries.length > 0
      ? summaries.join(' ')
      : 'No supported character repeats in this message.';
  }, [messageTokenization]);
  const selectedPrediction = prediction?.selectedCandidate;
  const mostLikelyPrediction = temperatureDistribution.reduce(
    (best, candidate) => candidate.probability > best.probability ? candidate : best,
    temperatureDistribution[0]!,
  );
  const tracedCandidate = selectedPrediction ?? mostLikelyPrediction;
  let stationExplanation: string | null = null;
  let stationExample: string | null = null;
  let candidateTrace: string | null = null;
  switch (selectedStation) {
    case 'Text':
      stationExplanation = inspectorCopy.inputStationExplanations.text[level];
      stationExample = inspectorCopy.inputStationExamples.text(
        message,
        message.toLowerCase(),
        messageTokenization.discardedCharacters,
      );
      break;
    case 'Tokens':
      stationExplanation = inspectorCopy.inputStationExplanations.tokens[level];
      stationExample = inspectorCopy.inputStationExamples.tokens(
        message.toLowerCase(),
        repeatedPieces,
        messageTokenization.discardedCharacters,
      );
      break;
    case 'Token IDs':
      stationExplanation = inspectorCopy.inputStationExplanations.tokenIds[level];
      stationExample = inspectorCopy.inputStationExamples.tokenIds(repeatedPieces);
      break;
    case 'Embeddings':
      stationExplanation = inspectorCopy.inputStationExplanations.embeddings[level];
      stationExample = inspectorCopy.inputStationExamples.embeddings(
        visibleCharacter(character),
        tokenId,
        position,
        context.flatMap((id, index) => id === tokenId && index !== position ? [index] : []).slice(0, 1),
      );
      break;
    case 'Logits':
      stationExplanation = inspectorCopy.outputStationExplanations.logits[level];
      candidateTrace = `Following ${selectedPrediction ? 'the chosen' : 'the most likely, not-yet-chosen'} character “${visibleCharacter(tracedCandidate.character)}” (token ID ${tracedCandidate.tokenId}): score before chances (logit) ${formatEightDecimalNumber(tracedCandidate.logit)}. The last context position’s final numbers and this character’s learned output weights produce this score.`;
      break;
    case 'Probabilities':
      stationExplanation = inspectorCopy.outputStationExplanations.probabilities[level];
      candidateTrace = `For the same ${selectedPrediction ? 'chosen' : 'most likely, not-yet-chosen'} character “${visibleCharacter(tracedCandidate.character)}” (token ID ${tracedCandidate.tokenId}), temperature ${settings.temperature} turns that score into chance ${tracedCandidate.probability.toFixed(12)}.`;
      break;
    case 'Selection':
      stationExplanation = inspectorCopy.outputStationExplanations.selection(
        settings.strategy,
        selectedPrediction ? visibleCharacter(selectedPrediction.character) : null,
        selectedPrediction?.character === '\n',
      )[level];
      if (!selectedPrediction) {
        candidateTrace = settings.strategy === 'greedy'
          ? `No character has been emitted from this context yet. Greedy decoding would choose “${visibleCharacter(mostLikelyPrediction.character)}” because it has the highest chance, ${mostLikelyPrediction.probability.toFixed(12)}.`
          : `No character has been emitted from this context yet. Seeded sampling with seed ${settings.seed} can choose any candidate; “${visibleCharacter(mostLikelyPrediction.character)}” is most likely at ${mostLikelyPrediction.probability.toFixed(12)}.`;
      } else if (settings.strategy === 'greedy') {
        candidateTrace = `Greedy decoding chose “${visibleCharacter(tracedCandidate.character)}” (score ${formatEightDecimalNumber(tracedCandidate.logit)}, chance ${tracedCandidate.probability.toFixed(12)}) because it had the highest chance.`;
      } else {
        const sampledLower = tracedCandidate.tokenId !== mostLikelyPrediction.tokenId;
        candidateTrace = `Seeded sampling with seed ${settings.seed} chose “${visibleCharacter(tracedCandidate.character)}” (score ${formatEightDecimalNumber(tracedCandidate.logit)}, chance ${tracedCandidate.probability.toFixed(12)}). “${visibleCharacter(mostLikelyPrediction.character)}” had the highest chance, ${mostLikelyPrediction.probability.toFixed(12)}; this draw ${sampledLower ? 'chose a lower-probability character' : 'matched the most likely character'}.`;
      }
      break;
    case 'Layer 1':
    case 'Layer 2':
      break;
  }

  useEffect(() => {
    setSelectedPosition(0);
  }, [inputText, contextTokenIds]);

  function stationContent() {
    if (selectedStation === 'Text') {
      return (
        <div className="inspector-provenance">
          <div className="inspector-text-field">
            <h4>{inspectorCopy.modelInput}</h4>
            <pre data-testid="inspector-original-text">{tokenization.originalText}</pre>
          </div>
          <div className="inspector-text-field">
            <h4>{inspectorCopy.normalizedInput}</h4>
            <pre data-testid="inspector-normalized-text">{tokenization.normalizedText}</pre>
          </div>
          <div className="inspector-text-field">
            <h4>{inspectorCopy.discardedCharacters}</h4>
            <pre data-testid="inspector-discarded-characters">
              {tokenization.discardedCharacters.length > 0
                ? tokenization.discardedCharacters.join('')
                : inspectorCopy.none}
            </pre>
          </div>
        </div>
      );
    }

    if (selectedStation === 'Tokens') {
      return (
        <div className="trace-values-section">
          <h4>{inspectorCopy.inputTokens} · {inspectorCopy.tokenCount(tokenization.tokenIds.length)}</h4>
          <TokenSequence tokenIds={tokenization.tokenIds} />
        </div>
      );
    }

    if (selectedStation === 'Token IDs') {
      return (
        <div className="trace-values-section">
          <h4>{inspectorCopy.inputTokens} · {inspectorCopy.tokenCount(tokenization.tokenIds.length)}</h4>
          <TokenIds tokenIds={tokenization.tokenIds} />
        </div>
      );
    }

    if (selectedStation === 'Embeddings') {
      return (
        <div className="trace-values-section">
          <div className="embedding-explanation">
            <p>{inspectorCopy.tokenLookup(tokenId)}</p>
            <p>{inspectorCopy.positionLookup(position)}</p>
          </div>
          <p className="embedding-selected-token" data-testid="embedding-selected-token">
            {inspectorCopy.selectedToken(visibleCharacter(character), tokenId, position)}
          </p>
          <EmbeddingHeatmap trace={trace} selectedPosition={position} />
        </div>
      );
    }

    if (selectedStation === 'Layer 1' && layerOne) {
      return <LayerInspector key={selectedStation} blockInput={trace.embeddings} layer={layerOne} layerNumber={1} onSelectPosition={setSelectedPosition} selectedPosition={position} />;
    }

    if (selectedStation === 'Layer 2' && layerTwo) {
      return <LayerInspector key={selectedStation} blockInput={layerTwoInput} layer={layerTwo} layerNumber={2} onSelectPosition={setSelectedPosition} selectedPosition={position} />;
    }

    if (selectedStation === 'Logits') {
      return (
        <>
          <FinalNormalizedValues values={finalNormalized} position={context.length} />
          <DistributionValues
            title={inspectorCopy.logits}
            values={nextLogits}
            valueName={inspectorCopy.logitValue}
            tracedCandidate={tracedCandidate}
          />
        </>
      );
    }

    if (selectedStation === 'Probabilities') {
      return (
        <DistributionSelection
          station="Probabilities"
          logits={nextLogits}
          settings={settings}
          decodingDraft={decodingDraft}
          tracedCandidate={tracedCandidate}
          onDecodingDraftChange={onDecodingDraftChange}
          onReplayWithSettings={onReplayWithSettings}
          replayDisabled={replayDisabled}
        />
      );
    }

    return (
      <DistributionSelection
        station="Selection"
        logits={nextLogits}
        settings={settings}
        decodingDraft={decodingDraft}
        tracedCandidate={tracedCandidate}
        selectedPrediction={selectedPrediction}
        onDecodingDraftChange={onDecodingDraftChange}
        onReplayWithSettings={onReplayWithSettings}
        replayDisabled={replayDisabled}
      />
    );
  }

  return (
    <section aria-label={inspectorCopy.traceRegion} className="trace-inspector">
      <header className="inspector-header">
        <div>
          <h2>{inspectorCopy.title}</h2>
        </div>
        <div aria-label={inspectorCopy.selectedModel} className="inspector-model-info">
          <span>{modelDescription}</span>
          <span>{inspectorCopy.modelSeed(model.seed)}</span>
          <span>{inspectorCopy.parameterCount(parameters)}</span>
          <span>{inspectorCopy.dimensionsCount(MODEL_DIMENSIONS.width)}</span>
        </div>
      </header>

      <StationNavigation selectedStation={selectedStation} onSelectStation={setSelectedStation} />

      <div className="inspector-context">
        <div className="inspector-context-heading">
          <h3>{inspectorCopy.currentContext}</h3>
          <span>{inspectorCopy.tokenCount(context.length)}</span>
        </div>
        <SequenceStrip
          onSelectPosition={setSelectedPosition}
          selectedPosition={position}
          tokenIds={context}
        />
      </div>

      <div data-testid="station-detail" className="station-detail">
        <div className="station-detail-heading">
          <h3>{selectedStation}</h3>
          <span>{inspectorCopy.position(position)}</span>
        </div>
        {stationExplanation && (
          <p className="station-explanation" data-testid="station-explanation">
            {stationExplanation}
          </p>
        )}
        {stationExample && (
          <p className="station-explanation" data-testid="station-worked-example">
            <strong>Worked example: </strong>{stationExample}
          </p>
        )}
        {candidateTrace && (
          <p className="station-explanation" data-testid="candidate-trace">
            {candidateTrace}
          </p>
        )}
        {stationContent()}
      </div>
    </section>
  );
}
