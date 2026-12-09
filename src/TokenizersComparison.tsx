import { useState } from 'react';
import { TRAINING_EXCHANGES } from './training.js';
import { tokenizerComparisonCopy as copy } from './tokenizer-comparison-copy.js';
import { learnBpeMerges, tokenizeBpeWithMergeTrace, type BpeMerge } from './tokenizer-comparison.js';
import { useLearningLevel } from './learning-level.js';
import './tokenizers-comparison.css';

const trainingCorpus = TRAINING_EXCHANGES.map(({ user, bot }) =>
  `user: ${user}\nbot: ${bot}\n`);
const learnedMerges = learnBpeMerges(trainingCorpus);

function tokenizeWords(text: string): string[] {
  return text.match(/\s*\S+|\s+/gu) ?? [];
}

function showToken(token: string): string {
  return token
    .replaceAll(' ', copy.spaceSymbol)
    .replaceAll('\n', copy.newlineSymbol)
    .replaceAll('\t', copy.tabSymbol);
}

function whitespaceLabel(token: string): string | null {
  if (!token.includes(' ')) return null;
  if (token === ' ') return copy.spaceLabel;
  return token.startsWith(' ') ? copy.leadingSpaceLabel : copy.containsSpaceLabel;
}

interface TokenColumnProps {
  title: string;
  tokens: string[];
  explanation: string;
}

function TokenColumn({ title, tokens, explanation }: TokenColumnProps) {
  const headingId = `tokenizer-${title.toLowerCase().replaceAll(' ', '-')}`;

  return (
    <section className="tokenizer-column" aria-labelledby={headingId}>
      <div className="tokenizer-column-heading">
        <h3 id={headingId}>{title}</h3>
        <span data-testid="token-count">{copy.tokenCount(tokens.length)}</span>
      </div>
      <p className="tokenizer-explanation">{explanation}</p>
      {tokens.length === 0 ? (
        <p className="tokenizer-empty">{copy.emptyInput}</p>
      ) : (
        <ol className="tokenizer-token-list" aria-label={`${title} sequence`}>
          {tokens.map((token, index) => (
            <li className="tokenizer-token" key={`${index}-${token}`}>
              <span className="tokenizer-token-index">{index + 1}</span>
              <code>{showToken(token) || copy.emptyToken}</code>
              {whitespaceLabel(token) && (
                <span className="tokenizer-whitespace-label">{whitespaceLabel(token)}</span>
              )}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}

function MergeRow({ merge }: { merge: BpeMerge }) {
  return (
    <li
      className="bpe-merge-row"
      aria-label={`${merge.rank}: ${showToken(merge.left)} + ${showToken(merge.right)} ${copy.mergeArrow} ${showToken(merge.token)}, ${copy.mergeFrequencyLabel} ${merge.frequency}`}
    >
      <span className="bpe-merge-rank">{merge.rank}</span>
      <code>{showToken(merge.left)}</code>
      <span aria-hidden="true">+</span>
      <code>{showToken(merge.right)}</code>
      <span aria-hidden="true">{copy.mergeArrow}</span>
      <code className="bpe-merged-token">{showToken(merge.token)}</code>
      <span className="bpe-merge-frequency">×{merge.frequency}</span>
    </li>
  );
}

export function TokenizersComparison() {
  const [text, setText] = useState<string>(copy.initialText);
  const { level } = useLearningLevel();
  const bpeTokenization = tokenizeBpeWithMergeTrace(text, learnedMerges);

  return (
    <section
      className="tokenizer-comparison"
      aria-labelledby="tokenizer-comparison-title"
      data-tour-target="tokenizer"
      tabIndex={-1}
    >
      <header className="tokenizer-comparison-header">
        <div>
          <h2 id="tokenizer-comparison-title">{copy.title}</h2>
          <p>{copy.description}</p>
        </div>
      </header>

      <label className="tokenizer-input-label" htmlFor="tokenizer-input">{copy.inputLabel}</label>
      <textarea
        id="tokenizer-input"
        className="tokenizer-input"
        aria-label={copy.inputLabel}
        rows={2}
        value={text}
        placeholder={copy.inputPlaceholder}
        onChange={(event) => setText(event.currentTarget.value)}
      />

      <div className="tokenizer-columns">
        <TokenColumn
          title={copy.characterTokens}
          tokens={Array.from(text)}
          explanation={copy.explanations.character[level]}
        />
        <TokenColumn
          title={copy.wordTokens}
          tokens={tokenizeWords(text)}
          explanation={copy.explanations.word[level]}
        />
        <TokenColumn
          title={copy.bpeTokens}
          tokens={bpeTokenization.tokens}
          explanation={copy.explanations.bpe[level]}
        />
      </div>

      <section className="bpe-merges" aria-labelledby="bpe-merges-title">
        <div className="bpe-merges-heading">
          <div>
            <h3 id="bpe-merges-title">{copy.mergesTitle}</h3>
            <p>{copy.mergesDescription}</p>
          </div>
          <span>{copy.mergeCount(learnedMerges.length)}</span>
        </div>
        <p className="tokenizer-explanation">{copy.explanations.merges[level]}</p>
        <ol className="bpe-merge-list" aria-label={copy.orderedMerges}>
          {learnedMerges.map((merge) => <MergeRow key={merge.rank} merge={merge} />)}
        </ol>

        <section className="bpe-applied" aria-labelledby="bpe-applied-title">
          <h4 id="bpe-applied-title">{copy.appliedMergesTitle}</h4>
          <p className="bpe-applied-input">
            <span>{copy.appliedInputLabel}</span>{' '}
            {text.length === 0 ? copy.noTextEntered : <code>{showToken(text)}</code>}
          </p>
          <p>{text.length === 0 ? copy.emptyAppliedMergesDescription : copy.appliedMergesDescription}</p>
          {bpeTokenization.appliedMerges.length === 0 ? (
            <p className="tokenizer-empty">{copy.noAppliedMerges}</p>
          ) : (
            <ol className="bpe-merge-list bpe-applied-list" aria-label={copy.appliedMergesTitle}>
              {bpeTokenization.appliedMerges.map(({ merge, occurrences }) => (
                <li
                  className="bpe-merge-row"
                  aria-label={copy.appliedMergeRowLabel(
                    merge.rank,
                    showToken(merge.left),
                    showToken(merge.right),
                    showToken(merge.token),
                    occurrences,
                  )}
                  key={merge.rank}
                >
                  <span className="bpe-merge-rank">{merge.rank}</span>
                  <code>{showToken(merge.left)}</code>
                  <span aria-hidden="true">+</span>
                  <code>{showToken(merge.right)}</code>
                  <span aria-hidden="true">{copy.mergeArrow}</span>
                  <code className="bpe-merged-token">{showToken(merge.token)}</code>
                  <span className="bpe-merge-frequency">{copy.appliedMergeCount(occurrences)}</span>
                </li>
              ))}
            </ol>
          )}
        </section>
      </section>
    </section>
  );
}
