import { useRef, useState, type FormEvent } from 'react';
import {
  countParameters,
  generate,
  MODEL_DIMENSIONS,
  type DecodingSettings,
  type GenerationStep,
  type TransformerModel,
} from './model.js';
import { copy } from './copy.js';
import { loadPretrainedModel } from './pretrained.js';
import { SlowMotionTraining } from './SlowMotionTraining.js';
import { ContinuousTraining, type ContinuousTrainingHandle } from './ContinuousTraining.js';
import { decode, tokenize, type Tokenization } from './tokenizer.js';
import { TRAINING_EXCHANGES } from './training.js';
import { TraceInspector } from './inspector/TraceInspector.js';
import { TokenizersComparison } from './TokenizersComparison.js';
import { FirstVisitTour, shouldShowFirstVisitTour } from './FirstVisitTour.js';
import { LearningLevelControl, useLearningLevel, type LearningLevel } from './learning-level.js';

interface ChatTurn {
  prompt: string;
  tokenization: Tokenization;
  model: TransformerModel;
  modelDescription: string;
  settings: DecodingSettings;
  reply: string;
  known: boolean;
  ended: boolean;
  replyLimitReached: boolean;
  steps: GenerationStep[];
  selectedStepIndex: number | null;
}

interface PendingReply {
  promptTokenIds: number[];
  generatedTokenIds: number[];
  turnIndex: number;
  model: TransformerModel;
  modelDescription: string;
  settings: DecodingSettings;
}

const pretrainedModel = loadPretrainedModel();
const MAX_REPLY_TOKENS = 64;
const DEFAULT_DECODING_SETTINGS: DecodingSettings = Object.freeze({
  strategy: 'greedy',
  temperature: 1,
  seed: 1,
});

function createInitialTurn(
  model: TransformerModel,
  modelDescription: string,
  settings: DecodingSettings = DEFAULT_DECODING_SETTINGS,
): ChatTurn {
  const example = TRAINING_EXCHANGES[0]!;
  const tokenization = tokenize(`user: ${example.user}\nbot: `);
  const generation = generate(model, tokenization.tokenIds, {
    ...settings,
    maxNewTokens: MAX_REPLY_TOKENS,
  });
  return {
    prompt: example.user,
    tokenization,
    model,
    modelDescription,
    settings,
    reply: generation.generatedText.replace(/\n$/, ''),
    known: true,
    ended: generation.stoppedOnNewline,
    replyLimitReached: !generation.stoppedOnNewline
      && generation.generatedTokenIds.length >= MAX_REPLY_TOKENS,
    steps: generation.steps,
    selectedStepIndex: generation.steps.length > 0 ? 0 : null,
  };
}

function predictionCharacter(character: string): string {
  if (character === '\n') return copy.newlineLabel;
  if (character === ' ') return copy.spaceLabel;
  return character;
}

function chatLearningExplanation(turn: ChatTurn, level: LearningLevel): string {
  const prediction = turn.steps[turn.selectedStepIndex ?? -1];
  if (!prediction) return copy.chatExplanation.waiting[level];

  return copy.chatExplanation.selected(
    prediction.selectedCandidate,
    turn.settings.strategy,
    prediction.selectedCandidate.character === '\n',
    MODEL_DIMENSIONS.contextLength,
    prediction.topPredictions[0]!,
    turn.settings.seed,
    turn.settings.temperature,
  )[level];
}

function visiblePredictionCandidates(step: GenerationStep) {
  const candidates = step.topPredictions.slice(0, 3);
  if (!candidates.some((candidate) => candidate.tokenId === step.selectedCandidate.tokenId)) {
    candidates.push(step.selectedCandidate);
  }
  return candidates;
}

function formatProbability(probability: number): string {
  return `${(probability * 100).toFixed(1)}%`;
}

export function App() {
  const { level } = useLearningLevel();
  const [tourOpen, setTourOpen] = useState(shouldShowFirstVisitTour);
  const [sandboxBlocked, setSandboxBlocked] = useState(shouldShowFirstVisitTour);
  const [draft, setDraft] = useState('');
  const [activeModel, setActiveModel] = useState(pretrainedModel);
  const [activeModelDescription, setActiveModelDescription] = useState('shipped pretrained model');
  const [turns, setTurns] = useState<ChatTurn[]>(() => [
    createInitialTurn(pretrainedModel, 'shipped pretrained model'),
  ]);
  const [pendingReply, setPendingReply] = useState<PendingReply | null>(null);
  const [selectedTurnIndex, setSelectedTurnIndex] = useState(0);
  const [decodingDraft, setDecodingDraft] = useState<DecodingSettings>(DEFAULT_DECODING_SETTINGS);
  const [guidedPredictionTurnIndex, setGuidedPredictionTurnIndex] = useState<number | null>(null);
  const continuousTrainingRef = useRef<ContinuousTrainingHandle>(null);
  const guidedPrediction = guidedPredictionTurnIndex === null
    ? undefined
    : turns[guidedPredictionTurnIndex];
  const guidedPredictionStep = guidedPrediction?.steps[0];
  const guidedCharacter = guidedPredictionStep
    ? predictionCharacter(decode([guidedPredictionStep.selectedTokenId]))
    : null;

  function replaceActiveModel(model: TransformerModel, description: string) {
    continuousTrainingRef.current?.cancelTraining();
    setActiveModel(model);
    setActiveModelDescription(description);
    setTurns((current) => [...current, createInitialTurn(model, description)]);
    setSelectedTurnIndex(turns.length);
    setPendingReply(null);
    setDraft('');
  }

  function updateActiveModel(model: TransformerModel, description: string) {
    setActiveModel(model);
    setActiveModelDescription(description);
  }

  function startReply(prompt: string, preserveDraft = false): number | null {
    if (!prompt.trim() || pendingReply) return null;
    const tokenization = tokenize(`user: ${prompt}\nbot: `);
    const known = TRAINING_EXCHANGES.some(
      (exchange) => exchange.user === prompt.toLowerCase(),
    );
    const turnIndex = turns.length;
    setTurns((current) => [...current, {
      prompt,
      tokenization,
      model: activeModel,
      modelDescription: activeModelDescription,
      settings: { ...decodingDraft },
      reply: '',
      known,
      ended: false,
      replyLimitReached: false,
      steps: [],
      selectedStepIndex: null,
    }]);
    setPendingReply({
      promptTokenIds: tokenization.tokenIds,
      generatedTokenIds: [],
      turnIndex,
      model: activeModel,
      modelDescription: activeModelDescription,
      settings: { ...decodingDraft },
    });
    setSelectedTurnIndex(turnIndex);
    if (!preserveDraft) setDraft('');
    return turnIndex;
  }

  function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    startReply(draft);
  }

  function startGuidedPrediction() {
    const turnIndex = startReply(copy.tour.exampleInput, true);
    if (turnIndex === null) return;
    setGuidedPredictionTurnIndex(turnIndex);
    setSandboxBlocked(false);
  }

  function replayReply(turnIndex: number) {
    if (pendingReply) return;
    const turn = turns[turnIndex];
    if (!turn) return;
    const nextTurnIndex = turns.length;
    setTurns((current) => [...current, {
      ...turn,
      reply: '',
      ended: false,
      replyLimitReached: false,
      steps: [],
      selectedStepIndex: null,
    }]);
    setSelectedTurnIndex(nextTurnIndex);
    setPendingReply({
      promptTokenIds: turn.tokenization.tokenIds,
      generatedTokenIds: [],
      turnIndex: nextTurnIndex,
      model: turn.model,
      modelDescription: turn.modelDescription,
      settings: turn.settings,
    });
  }

  function replayWithSettings(turnIndex: number) {
    if (pendingReply) return;
    const turn = turns[turnIndex];
    if (!turn) return;
    const nextTurnIndex = turns.length;
    const settings = { ...decodingDraft };
    setTurns((current) => [...current, {
      ...turn,
      reply: '',
      ended: false,
      replyLimitReached: false,
      steps: [],
      selectedStepIndex: null,
      settings,
    }]);
    setSelectedTurnIndex(nextTurnIndex);
    setPendingReply({
      promptTokenIds: turn.tokenization.tokenIds,
      generatedTokenIds: [],
      turnIndex: nextTurnIndex,
      model: turn.model,
      modelDescription: turn.modelDescription,
      settings,
    });
  }

  function advanceReply() {
    if (!pendingReply) return;

    const result = generate(
      pendingReply.model,
      [...pendingReply.promptTokenIds, ...pendingReply.generatedTokenIds],
      {
        ...pendingReply.settings,
        maxNewTokens: 1,
        randomOffset: pendingReply.generatedTokenIds.length,
      },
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
          steps: [...turn.steps, result.steps[0]!],
          selectedStepIndex: turn.steps.length,
      }
      : turn));

    if (ended || replyLimitReached) {
      setPendingReply(null);
    } else {
      setPendingReply({ ...pendingReply, generatedTokenIds });
    }
  }

  const selectedTurn = turns[selectedTurnIndex] ?? turns[0]!;
  const selectedPrediction = selectedTurn.steps[selectedTurn.selectedStepIndex ?? -1] ?? null;

  function selectPrediction(turnIndex: number, stepIndex: number) {
    setTurns((current) => current.map((turn, index) => index === turnIndex
      ? { ...turn, selectedStepIndex: stepIndex }
      : turn));
    setSelectedTurnIndex(turnIndex);
  }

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
        <div className="topbar-tools">
          {!tourOpen && (
            <button
              className="read-introduction-button"
              onClick={() => setTourOpen(true)}
              type="button"
            >
              {copy.tour.readAgain}
            </button>
          )}
          <LearningLevelControl />
          <div className="device-badge">
            <span className="device-dot" aria-hidden="true" />
            {copy.browserBadge}
          </div>
        </div>
      </header>

      <main id="top" className="page-content">
        <section className="hero" aria-labelledby="page-title">
          <h1 id="page-title">{copy.heroTitle}</h1>
          <p className="hero-description">{copy.heroDescription}</p>
        </section>

        {tourOpen && (
          <FirstVisitTour
            canTryExample={!pendingReply}
            hasGuidedPrediction={guidedPredictionTurnIndex !== null}
            hasMadePrediction={Boolean(guidedPredictionStep)}
            onClose={() => {
              setTourOpen(false);
              setSandboxBlocked(false);
            }}
            onTryExample={startGuidedPrediction}
            predictedCharacter={guidedCharacter}
          />
        )}

        <div className="sandbox-content" hidden={sandboxBlocked}>
        <div className="workspace">
          <section
            className="chat-card"
            aria-labelledby="chat-title"
            data-tour-target="chat"
            tabIndex={-1}
          >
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
                <div
                  className="turn"
                  data-testid="chat-turn"
                  data-tour-target={index === guidedPredictionTurnIndex ? 'guided-prediction' : undefined}
                  key={`${turn.prompt}-${index}`}
                  tabIndex={index === guidedPredictionTurnIndex ? -1 : undefined}
                >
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
                    {turn.steps.length > 0 && (
                      <nav aria-label={copy.predictionHistory(turn.prompt)} className="prediction-history">
                        {turn.steps.map((step, stepIndex) => (
                          <button
                            aria-label={copy.inspectPrediction(stepIndex + 1)}
                            aria-pressed={stepIndex === turn.selectedStepIndex}
                            className="prediction-history-step"
                            key={`${stepIndex}-${step.selectedTokenId}`}
                            onClick={() => selectPrediction(index, stepIndex)}
                            type="button"
                          >
                            <span>{stepIndex + 1}</span>
                            <span>{predictionCharacter(decode([step.selectedTokenId]))}</span>
                          </button>
                        ))}
                      </nav>
                    )}
                    {turn.ended && (
                      <span className="newline-token" aria-label={copy.newlineExplanation}>
                        {copy.newlineLabel}
                      </span>
                    )}
                    {selectedTurnIndex === index && selectedPrediction && (
                      <section className="prediction-panel" aria-label={copy.predictionRegion}>
                        <div className="prediction-heading">
                          <span>{copy.predictionTitle}</span>
                          <span className="prediction-selected">
                            <span>{copy.mostLikelyChoice}: {predictionCharacter(decode([selectedPrediction.topPredictions[0]!.tokenId]))}</span>
                            <span>{copy.chosenChoice}: {predictionCharacter(decode([selectedPrediction.selectedTokenId]))}</span>
                          </span>
                        </div>
                        <div className="prediction-list">
                          {visiblePredictionCandidates(selectedPrediction).map((prediction) => (
                            <div
                              className={`prediction-candidate${prediction.tokenId === selectedPrediction.selectedTokenId ? ' is-selected' : ''}`}
                              data-testid="prediction-candidate"
                              data-token-id={prediction.tokenId}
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
                    {selectedTurnIndex === index
                      ? (
                        <section
                          aria-label={copy.chatExplanation.region}
                          className="chat-learning-explanation"
                        >
                          <p>{chatLearningExplanation(turn, level)}</p>
                        </section>
                      )
                      : <p className="chat-learning-explanation-hint">{copy.chatExplanation.unselectedTurnHint}</p>}
                    {turn.known
                      ? <p className="turn-note known-note">{copy.knownPromptNote}</p>
                      : <p className="turn-note unfamiliar-note">{copy.unfamiliarPromptNote(TRAINING_EXCHANGES.length)}</p>}
                    {turn.tokenization.discardedCharacters.length > 0 && (
                      <p className="turn-note">{copy.skippedCharacters(turn.tokenization.discardedCharacters.join(' '))}</p>
                    )}
                    {turn.replyLimitReached && <p className="turn-note">{copy.replyLimitReached}</p>}
                    {turn.ended && !pendingReply && (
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
          contextTokenIds={selectedPrediction?.contextTokenIds ?? selectedTurn.tokenization.tokenIds}
          inputText={selectedTurn.tokenization.originalText}
          message={selectedTurn.prompt}
          model={selectedTurn.model}
          modelDescription={selectedTurn.modelDescription}
          prediction={selectedPrediction}
          settings={selectedTurn.settings}
          decodingDraft={decodingDraft}
          onDecodingDraftChange={setDecodingDraft}
          onReplayWithSettings={() => replayWithSettings(selectedTurnIndex)}
          replayDisabled={Boolean(pendingReply)}
        />
        <SlowMotionTraining
          activeModel={activeModel}
          activeModelDescription={activeModelDescription}
          onModelChange={replaceActiveModel}
        />
        <ContinuousTraining
          activeModel={activeModel}
          onModelSnapshot={updateActiveModel}
          ref={continuousTrainingRef}
        />
        <TokenizersComparison />
        </div>
      </main>
    </div>
  );
}
