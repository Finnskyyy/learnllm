import { useState, type FormEvent } from 'react';
import {
  countParameters,
  generate,
  MODEL_DIMENSIONS,
  type GenerationStep,
  type TransformerModel,
} from './model.js';
import { copy } from './copy.js';
import { loadPretrainedModel } from './pretrained.js';
import { SlowMotionTraining } from './SlowMotionTraining.js';
import { decode, tokenize, type Tokenization } from './tokenizer.js';
import { TRAINING_EXCHANGES } from './training.js';
import { TraceInspector } from './inspector/TraceInspector.js';
import { TokenizersComparison } from './TokenizersComparison.js';

interface ChatTurn {
  prompt: string;
  tokenization: Tokenization;
  model: TransformerModel;
  reply: string;
  known: boolean;
  ended: boolean;
  replyLimitReached: boolean;
  prediction: GenerationStep | null;
}

interface PendingReply {
  promptTokenIds: number[];
  generatedTokenIds: number[];
  turnIndex: number;
  model: TransformerModel;
}

const pretrainedModel = loadPretrainedModel();
const MAX_REPLY_TOKENS = 64;

function createInitialTurn(model: TransformerModel): ChatTurn {
  const example = TRAINING_EXCHANGES[0]!;
  const tokenization = tokenize(`user: ${example.user}\nbot: `);
  const generation = generate(model, tokenization.tokenIds);
  return {
    prompt: example.user,
    tokenization,
    model,
    reply: generation.generatedText.replace(/\n$/, ''),
    known: true,
    ended: generation.stoppedOnNewline,
    replyLimitReached: !generation.stoppedOnNewline
      && generation.generatedTokenIds.length >= MAX_REPLY_TOKENS,
    prediction: generation.steps[0] ?? null,
  };
}

function predictionCharacter(character: string): string {
  if (character === '\n') return copy.newlineLabel;
  if (character === ' ') return copy.spaceLabel;
  return character;
}

function formatProbability(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`;
}

export function App() {
  const [draft, setDraft] = useState('');
  const [activeModel, setActiveModel] = useState(pretrainedModel);
  const [activeModelDescription, setActiveModelDescription] = useState('shipped pretrained model');
  const [turns, setTurns] = useState<ChatTurn[]>(() => [createInitialTurn(pretrainedModel)]);
  const [pendingReply, setPendingReply] = useState<PendingReply | null>(null);
  const [selectedTurnIndex, setSelectedTurnIndex] = useState(0);

  function replaceActiveModel(model: TransformerModel, description: string) {
    setActiveModel(model);
    setActiveModelDescription(description);
    setTurns([createInitialTurn(model)]);
    setSelectedTurnIndex(0);
    setPendingReply(null);
    setDraft('');
  }

  function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const prompt = draft;
    if (!prompt.trim() || pendingReply) return;

    const tokenization = tokenize(`user: ${prompt}\nbot: `);
    const known = TRAINING_EXCHANGES.some(
      (exchange) => exchange.user === prompt.toLowerCase(),
    );
    const turnIndex = turns.length;
    setTurns((current) => [...current, {
      prompt,
      tokenization,
      model: activeModel,
      reply: '',
      known,
      ended: false,
      replyLimitReached: false,
      prediction: null,
    }]);
    setPendingReply({
      promptTokenIds: tokenization.tokenIds,
      generatedTokenIds: [],
      turnIndex,
      model: activeModel,
    });
    setSelectedTurnIndex(turnIndex);
    setDraft('');
  }

  function replayReply(turnIndex: number) {
    if (pendingReply) return;
    const turn = turns[turnIndex];
    if (!turn) return;
    setTurns((current) => current.map((item, index) => index === turnIndex
      ? { ...item, reply: '', ended: false, replyLimitReached: false, prediction: null }
      : item));
    setSelectedTurnIndex(turnIndex);
    setPendingReply({
      promptTokenIds: turn.tokenization.tokenIds,
      generatedTokenIds: [],
      turnIndex,
      model: turn.model,
    });
  }

  function advanceReply() {
    if (!pendingReply) return;

    const result = generate(
      pendingReply.model,
      [...pendingReply.promptTokenIds, ...pendingReply.generatedTokenIds],
      { maxNewTokens: 1 },
    );
    const selectedTokenId = result.generatedTokenIds[0];
    if (selectedTokenId === undefined) return;

    const selectedCharacter = decode([selectedTokenId]);
    const generatedTokenIds = [...pendingReply.generatedTokenIds, selectedTokenId];
    const ended = selectedCharacter === '\n';
    const replyLimitReached = !ended && generatedTokenIds.length >= MAX_REPLY_TOKENS;
    setTurns((current) => current.map((turn, index) => index === pendingReply.turnIndex
      ? {
        ...turn,
        reply: ended ? turn.reply : `${turn.reply}${selectedCharacter}`,
        ended,
        replyLimitReached,
        prediction: result.steps[0] ?? null,
      }
      : turn));

    if (ended || replyLimitReached) {
      setPendingReply(null);
    } else {
      setPendingReply({ ...pendingReply, generatedTokenIds });
    }
  }

  const selectedTurn = turns[selectedTurnIndex] ?? turns[0]!;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label={`${copy.brand}, ${copy.brandDescriptor}`}>
          <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
          <span className="brand-type">
            <span className="brand-name">{copy.brand}</span>
            <span className="brand-caption">{copy.brandDescriptor}</span>
          </span>
        </a>
        <div className="device-badge">
          <span className="device-dot" aria-hidden="true" />
          {copy.browserBadge}
        </div>
      </header>

      <main id="top" className="page-content">
        <section className="hero" aria-labelledby="page-title">
          <h1 id="page-title">{copy.heroTitle}</h1>
          <p className="hero-description">{copy.heroDescription}</p>
        </section>

        <div className="workspace">
          <section className="chat-card" aria-labelledby="chat-title">
            <div className="chat-card-header">
              <div className="chat-title-group">
                <span className="chat-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none"><path d="M5.2 6.5h13.6A2.2 2.2 0 0 1 21 8.7v7.6a2.2 2.2 0 0 1-2.2 2.2H10l-5.8 2v-3.1a2.2 2.2 0 0 1-1.4-2.1V8.7a2.2 2.2 0 0 1 2.4-2.2Z" /><path d="M7 11h.01M12 11h.01M17 11h.01" /></svg>
                </span>
                <div>
                  <h2 id="chat-title">{copy.chatTitle}</h2>
                  <p className="chat-description">{copy.chatDescription}</p>
                </div>
              </div>
              <div className={`reply-status${pendingReply ? ' is-working' : ''}`} role="status">
                <span className="status-dot" aria-hidden="true" />
                {pendingReply ? copy.replyInProgress : turns.length > 0 ? copy.replyComplete : copy.readyToChat}
              </div>
            </div>

            <div className="conversation" aria-label={copy.conversationLabel}>
              {turns.map((turn, index) => (
                <div className="turn" key={`${turn.prompt}-${index}`}>
                  <article className="message user-message" aria-label={copy.userMessage}>
                    <span className="role-marker">{copy.roleLabels.user}</span>
                    <p>{turn.prompt}</p>
                    <button
                      aria-pressed={index === selectedTurnIndex}
                      className="inspect-prompt-button"
                      onClick={() => setSelectedTurnIndex(index)}
                      type="button"
                    >
                      {copy.inspectPrompt}
                    </button>
                  </article>
                  <article className="message bot-message" aria-label={copy.botMessage} aria-live="polite">
                    <span className="role-marker bot-role"><span className="bot-avatar" aria-hidden="true">✳</span>{copy.roleLabels.bot}</span>
                    <p className="reply-text">{turn.reply}<span className={index === pendingReply?.turnIndex ? 'typing-caret' : 'typing-caret is-hidden'} aria-hidden="true" /></p>
                    {turn.ended && (
                      <span className="newline-token" aria-label={copy.newlineExplanation}>
                        {copy.newlineLabel}
                      </span>
                    )}
                    {turn.prediction && (
                      <section className="prediction-panel" aria-label={copy.predictionRegion}>
                        <div className="prediction-heading">
                          <span>{copy.predictionTitle}</span>
                          <span className="prediction-selected">
                            {copy.topChoice}: {predictionCharacter(decode([turn.prediction.selectedTokenId]))}
                          </span>
                        </div>
                        <div className="prediction-list">
                          {turn.prediction.topPredictions.slice(0, 3).map((prediction) => (
                            <div
                              className={`prediction-candidate${prediction.tokenId === turn.prediction?.selectedTokenId ? ' is-selected' : ''}`}
                              key={prediction.tokenId}
                            >
                              <span className="candidate-token">{predictionCharacter(prediction.character)}</span>
                              <span className="candidate-track" aria-hidden="true">
                                <span style={{ width: `${prediction.probability * 100}%` }} />
                              </span>
                              <span className="candidate-probability">{formatProbability(prediction.probability)}</span>
                            </div>
                          ))}
                        </div>
                      </section>
                    )}
                    {turn.known
                      ? <p className="turn-note known-note">{copy.knownPromptNote}</p>
                      : <p className="turn-note unfamiliar-note">{copy.unfamiliarPromptNote(TRAINING_EXCHANGES.length)}</p>}
                    {turn.tokenization.discardedCharacters.length > 0 && (
                      <p className="turn-note">{copy.skippedCharacters(turn.tokenization.discardedCharacters.join(' '))}</p>
                    )}
                    {turn.replyLimitReached && <p className="turn-note">{copy.replyLimitReached}</p>}
                    {turn.ended && index === turns.length - 1 && !pendingReply && (
                      <button className="replay-button" type="button" onClick={() => replayReply(index)}>
                        {copy.stepThroughReply}<span aria-hidden="true">↗</span>
                      </button>
                    )}
                  </article>
                </div>
              ))}
            </div>

            <div className="chat-controls">
              {pendingReply ? (
                <button className="next-button" type="button" onClick={advanceReply}>
                  <span>{copy.nextCharacter}</span>
                  <span className="button-arrow" aria-hidden="true">↗</span>
                </button>
              ) : (
                <>
                  <div className="prompt-suggestions" aria-label={copy.examplesHeading}>
                    <p>{copy.examplesHeading}</p>
                    <div className="suggestion-list">
                      {TRAINING_EXCHANGES.slice(0, 3).map((exchange) => (
                        <button
                          className="suggestion-chip"
                          key={exchange.user}
                          type="button"
                          onClick={() => setDraft(exchange.user)}
                        >
                          {exchange.user}
                        </button>
                      ))}
                    </div>
                  </div>
                  <form className="message-form" onSubmit={sendMessage}>
                    <label className="sr-only" htmlFor="message-input">{copy.promptLabel}</label>
                    <input
                      id="message-input"
                      aria-label={copy.promptLabel}
                      autoComplete="off"
                      value={draft}
                      onChange={(event) => setDraft(event.currentTarget.value)}
                      placeholder={copy.promptPlaceholder}
                    />
                    <button className="send-button" type="submit" disabled={!draft.trim()}>
                      <span>{copy.sendMessage}</span>
                      <span className="send-arrow" aria-hidden="true">↗</span>
                    </button>
                  </form>
                </>
              )}
            </div>
          </section>

          <aside className="model-card" aria-labelledby="model-title">
            <div className="model-card-top">
              <p className="card-eyebrow">{copy.modelCardEyebrow}</p>
              <span className="model-spark" aria-hidden="true">✳</span>
            </div>
            <h2 id="model-title">{copy.modelCardTitle}</h2>
            <p className="model-description">{copy.modelDescription}</p>

            <div className="model-stats" aria-label={copy.modelDetails}>
              <div className="model-stat">
                <span className="stat-value">{countParameters(activeModel).toLocaleString('en-US')}</span>
                <span className="stat-label">{copy.parameterLabel}</span>
              </div>
              <div className="model-stat">
                <span className="stat-value">{MODEL_DIMENSIONS.layerCount}</span>
                <span className="stat-label">{copy.blockLabel}</span>
              </div>
              <div className="model-stat">
                <span className="stat-value">{MODEL_DIMENSIONS.headCount}</span>
                <span className="stat-label">{copy.headLabel}</span>
              </div>
            </div>
          </aside>
        </div>
        <TraceInspector
          contextTokenIds={selectedTurn.prediction?.contextTokenIds ?? selectedTurn.tokenization.tokenIds}
          inputText={selectedTurn.tokenization.originalText}
          model={selectedTurn.model}
          prediction={selectedTurn.prediction}
        />
        <SlowMotionTraining
          activeModel={activeModel}
          activeModelDescription={activeModelDescription}
          onModelChange={replaceActiveModel}
        />
        <TokenizersComparison />
      </main>
    </div>
  );
}
