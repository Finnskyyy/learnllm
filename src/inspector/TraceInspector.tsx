import { useEffect, useMemo, useState } from 'react';
import { countParameters, forward, MODEL_DIMENSIONS, type GenerationStep, type TransformerModel } from '../model.js';
import { decode, tokenize } from '../tokenizer.js';
import { EmbeddingHeatmap } from './EmbeddingHeatmap.js';
import { inspectorCopy } from './copy.js';
import { SequenceStrip } from './SequenceStrip.js';
import { StationNavigation, type StationName } from './StationNavigation.js';
import './inspector.css';

interface TraceInspectorProps {
  model: TransformerModel;
  inputText: string;
  contextTokenIds: number[];
  prediction: GenerationStep | null;
}

function visibleCharacter(character: string): string {
  if (character === ' ') return 'space';
  if (character === '\n') return 'newline';
  return character;
}

function formatNumber(value: number): string {
  return value.toFixed(8);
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

function VectorValues({ title, values }: { title: string; values: ArrayLike<number> }) {
  return (
    <div className="trace-values-section">
      <h4>{title}</h4>
      <ol aria-label={title} className="trace-value-list">
        {Array.from(values, (value, dimension) => (
          <li data-testid="trace-vector-value" key={dimension}>
            <span>Dimension {dimension + 1}</span>
            <code>{formatNumber(value)}</code>
          </li>
        ))}
      </ol>
    </div>
  );
}

function DistributionValues({
  title,
  values,
  valueName,
}: {
  title: string;
  values: Float64Array;
  valueName: string;
}) {
  return (
    <div className="trace-values-section">
      <h4>{title}</h4>
      <ol aria-label={title} className="distribution-value-list">
        {Array.from(values, (value, tokenId) => (
          <li data-testid="trace-distribution-value" key={tokenId}>
            <span>{decode([tokenId]) === ' ' ? 'space' : decode([tokenId]) === '\n' ? 'newline' : decode([tokenId])}</span>
            <span>Token ID {tokenId}</span>
            <code aria-label={`${valueName} for token ID ${tokenId}`}>{formatNumber(value)}</code>
          </li>
        ))}
      </ol>
    </div>
  );
}

export function TraceInspector({ model, inputText, contextTokenIds, prediction }: TraceInspectorProps) {
  const [selectedStation, setSelectedStation] = useState<StationName>('Text');
  const [selectedPosition, setSelectedPosition] = useState(0);
  const tokenization = useMemo(() => tokenize(inputText), [inputText]);
  const trace = useMemo(() => forward(model, contextTokenIds), [contextTokenIds, model]);
  const context = trace.contextTokenIds;
  const position = Math.min(selectedPosition, Math.max(0, context.length - 1));
  const tokenId = context[position] ?? 0;
  const character = decode([tokenId]);
  const tokenOffset = position * trace.tokenEmbeddings.columns;
  const layerOne = trace.layers[0]?.output;
  const layerTwo = trace.layers[1]?.output;
  const finalLogitOffset = (trace.logits.rows - 1) * trace.logits.columns;
  const nextLogits = trace.logits.data.subarray(finalLogitOffset, finalLogitOffset + trace.logits.columns);
  const nextProbabilities = trace.nextCharacterSoftmax.probabilities;
  const parameters = countParameters(model);
  const selectedPrediction = prediction
    ? trace.nextCharacterDistribution[prediction.selectedTokenId]
    : undefined;
  const mostLikely = trace.nextCharacterDistribution
    .slice()
    .sort((left, right) => right.probability - left.probability || left.tokenId - right.tokenId)[0];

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
          <p className="embedding-selected-token">
            Selected: {visibleCharacter(character)} · token ID {tokenId} · position {position}
          </p>
          <EmbeddingHeatmap trace={trace} selectedPosition={position} />
        </div>
      );
    }

    if (selectedStation === 'Layer 1' && layerOne) {
      return <VectorValues title={inspectorCopy.layerOutput(1)} values={layerOne.data.subarray(tokenOffset, tokenOffset + layerOne.columns)} />;
    }

    if (selectedStation === 'Layer 2' && layerTwo) {
      return <VectorValues title={inspectorCopy.layerOutput(2)} values={layerTwo.data.subarray(tokenOffset, tokenOffset + layerTwo.columns)} />;
    }

    if (selectedStation === 'Logits') {
      return <DistributionValues title={inspectorCopy.logits} values={nextLogits} valueName="Logit" />;
    }

    if (selectedStation === 'Probabilities') {
      return <DistributionValues title={inspectorCopy.probabilities} values={nextProbabilities} valueName="Probability" />;
    }

    return (
      <div className="trace-values-section">
        <h4>{inspectorCopy.selection}</h4>
        {selectedPrediction ? (
          <p className="selected-output-value">
            {inspectorCopy.chosenCharacter}: {visibleCharacter(selectedPrediction.character)} · token ID {selectedPrediction.tokenId} · probability {formatNumber(selectedPrediction.probability)}
          </p>
        ) : (
          <p className="selected-output-value">
            {inspectorCopy.notYetChosen} {inspectorCopy.mostLikely}: {mostLikely ? visibleCharacter(mostLikely.character) : ''}
          </p>
        )}
      </div>
    );
  }

  return (
    <section aria-label="Trace inspector" className="trace-inspector">
      <header className="inspector-header">
        <div>
          <p className="inspector-eyebrow">Trace inspector</p>
          <h2>{inspectorCopy.title}</h2>
        </div>
        <div aria-label="Selected model" className="inspector-model-info">
          <span>{inspectorCopy.modelSeed(model.seed)}</span>
          <span>{inspectorCopy.parameterCount(parameters)}</span>
          <span>{MODEL_DIMENSIONS.width} dimensions</span>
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
          <span>Position {position}</span>
        </div>
        {stationContent()}
      </div>
    </section>
  );
}
