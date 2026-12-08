import { decode } from '../tokenizer.js';
import { inspectorCopy } from './copy.js';

interface SequenceStripProps {
  tokenIds: readonly number[];
  selectedPosition: number;
  onSelectPosition: (position: number) => void;
}

function visibleCharacter(character: string): string {
  if (character === ' ') return '␠';
  if (character === '\n') return '↵';
  return character;
}

function characterName(character: string): string {
  if (character === ' ') return inspectorCopy.spaceCharacter;
  if (character === '\n') return inspectorCopy.newlineCharacter;
  return character;
}

export function SequenceStrip({
  tokenIds,
  selectedPosition,
  onSelectPosition,
}: SequenceStripProps) {
  return (
    <div className="trace-sequence" data-testid="context-sequence">
      {tokenIds.map((tokenId, position) => {
        const character = decode([tokenId]);
        return (
          <button
            aria-label={inspectorCopy.selectPosition(position + 1, characterName(character))}
            aria-pressed={position === selectedPosition}
            className="trace-sequence-token"
            data-position={position}
            data-token-id={tokenId}
            key={`${position}-${tokenId}`}
            onClick={() => onSelectPosition(position)}
            type="button"
          >
            <span className="trace-sequence-character" aria-hidden="true">
              {visibleCharacter(character)}
            </span>
            <span className="trace-sequence-id">{tokenId}</span>
          </button>
        );
      })}
      {tokenIds.length === 0 && <span className="trace-empty-sequence">{inspectorCopy.tracePlaceholder}</span>}
    </div>
  );
}
