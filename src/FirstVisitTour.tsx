import { useEffect, useRef, useState } from 'react';
import { copy } from './copy.js';
import { useLearningLevel } from './learning-level.js';

const STORAGE_KEY = 'learnllm.first-visit-tour';

export function shouldShowFirstVisitTour(): boolean {
  return window.localStorage.getItem(STORAGE_KEY) === null;
}

type TourStage = 'introduction' | 'prediction' | 'stations';

interface Journey {
  stage: TourStage;
  index: number;
}

interface FirstVisitTourProps {
  isOpen: boolean;
  reopenVersion: number;
  hasMadePrediction: boolean;
  canTryExample: boolean;
  predictedCharacter: string | null;
  onTryExample: () => void;
  onClose: () => void;
}

export function FirstVisitTour({
  isOpen,
  reopenVersion,
  hasMadePrediction,
  canTryExample,
  predictedCharacter,
  onTryExample,
  onClose,
}: FirstVisitTourProps) {
  const regionRef = useRef<HTMLElement>(null);
  const targetVersionRef = useRef(reopenVersion);
  const [journey, setJourney] = useState<Journey>({ stage: 'introduction', index: 0 });
  const { level } = useLearningLevel();
  const introductionSteps = copy.tour.introductionSteps;
  const stationSteps = copy.tour.stationSteps;
  const totalSteps = introductionSteps.length + 1 + stationSteps.length;
  const step = journey.stage === 'introduction'
    ? introductionSteps[journey.index]
    : journey.stage === 'prediction'
      ? copy.tour.livePredictionStep
      : stationSteps[journey.index];
  const stepNumber = journey.stage === 'introduction'
    ? journey.index + 1
    : journey.stage === 'prediction'
      ? introductionSteps.length + 1
      : introductionSteps.length + 1 + journey.index + 1;

  useEffect(() => {
    if (reopenVersion === 0) return;
    setJourney({ stage: 'introduction', index: 0 });
  }, [reopenVersion]);

  useEffect(() => {
    if (!isOpen) return;
    regionRef.current?.focus({ preventScroll: true });
    regionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, [isOpen, reopenVersion]);

  useEffect(() => {
    if (targetVersionRef.current !== reopenVersion) {
      targetVersionRef.current = reopenVersion;
      return;
    }
    if (!isOpen || journey.stage === 'introduction' || !step || !('target' in step)) return;

    const target = document.querySelector<HTMLElement>(`[data-tour-target="${step.target}"]`);
    if (!target) return;
    if (target instanceof HTMLButtonElement) target.click();
    target.focus({ preventScroll: true });
    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, [isOpen, journey, reopenVersion, step]);

  function finish() {
    window.localStorage.setItem(STORAGE_KEY, 'done');
    onClose();
  }

  function goPrevious() {
    if (journey.stage === 'introduction') {
      setJourney({ stage: 'introduction', index: journey.index - 1 });
    } else if (journey.stage === 'prediction') {
      setJourney({ stage: 'introduction', index: introductionSteps.length - 1 });
    } else if (journey.index === 0) {
      setJourney({ stage: 'prediction', index: 0 });
    } else {
      setJourney({ stage: 'stations', index: journey.index - 1 });
    }
  }

  function goNext() {
    if (journey.stage === 'introduction') {
      if (journey.index < introductionSteps.length - 1) {
        setJourney({ stage: 'introduction', index: journey.index + 1 });
      } else {
        onTryExample();
        setJourney({ stage: 'prediction', index: 0 });
      }
    } else if (journey.stage === 'prediction') {
      if (hasMadePrediction) setJourney({ stage: 'stations', index: 0 });
    } else if (journey.index < stationSteps.length - 1) {
      setJourney({ stage: 'stations', index: journey.index + 1 });
    } else {
      finish();
    }
  }

  if (!isOpen || !step) return null;

  const description = journey.stage === 'prediction' && predictedCharacter !== null
    ? copy.tour.livePredictionStep.completed[level](predictedCharacter)
    : step.description[level];
  const primaryLabel = journey.stage === 'introduction'
    && journey.index === introductionSteps.length - 1
    ? copy.tour.tryMessage
    : journey.stage === 'prediction'
      ? copy.tour.continueStations
      : journey.stage === 'stations' && journey.index === stationSteps.length - 1
        ? copy.tour.finish
        : copy.tour.next;
  const primaryDisabled = (journey.stage === 'prediction' && !hasMadePrediction)
    || (journey.stage === 'introduction'
      && journey.index === introductionSteps.length - 1
      && !canTryExample);
  const isIntroduction = journey.stage !== 'stations';
  const example = journey.stage === 'introduction'
    ? introductionSteps[journey.index]?.example
    : undefined;

  return (
    <section
      aria-label={copy.tour.region}
      className={`first-visit-tour${isIntroduction ? ' is-introduction' : ''}`}
      ref={regionRef}
      tabIndex={-1}
    >
      <div aria-live="polite" className="first-visit-tour-copy">
        <p className="first-visit-tour-progress">{copy.tour.stepLabel(stepNumber, totalSteps)}</p>
        <h2>{step.title}</h2>
        <p className="first-visit-tour-description">{description}</p>
        {example === 'pieces' && (
          <>
            <p className="tour-normalized-text">
              <span>After lowercasing</span>
              <code>{copy.tour.example.normalized}</code>
            </p>
            <table aria-label="Pieces and token IDs for hi hi!" className="tour-token-example">
              <tbody>
                <tr>
                  <th scope="row">Piece</th>
                  {copy.tour.example.pieces.map((piece, index) => (
                    <td key={`piece-${index}`}>
                      {piece.text === ' '
                        ? <><span aria-hidden="true">␠</span><small>space</small></>
                        : <span>{piece.text}</span>}
                    </td>
                  ))}
                </tr>
                <tr>
                  <th scope="row">ID</th>
                  {copy.tour.example.pieces.map((piece, index) => (
                    <td key={`id-${index}`}>{piece.id}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </>
        )}
        {example === 'ids' && (
          <div className="tour-token-readback" aria-label="Read token IDs back into text">
            <code>{copy.tour.example.idSequence}</code>
            <span aria-hidden="true">→</span>
            <strong>{copy.tour.example.decoded}</strong>
          </div>
        )}
        {example === 'alternate' && (
          <div aria-label="Another split of hi hi!" className="tour-token-split">
            {copy.tour.example.alternatePieces.map((piece, index) => (
              <span className="tour-token-split-piece" key={index}>
                <code>{piece.startsWith(' ') ? `␠${piece.slice(1)}` : piece}</code>
                {piece.startsWith(' ') && <small>starts with a space</small>}
              </span>
            ))}
          </div>
        )}
      </div>
      <nav aria-label={copy.tour.controls} className="first-visit-tour-controls">
        <button
          disabled={journey.stage === 'introduction' && journey.index === 0}
          onClick={goPrevious}
          type="button"
        >
          {copy.tour.previous}
        </button>
        <button disabled={primaryDisabled} onClick={goNext} type="button">
          {primaryLabel}
        </button>
        <button className="first-visit-tour-dismiss" onClick={finish} type="button">
          {copy.tour.dismiss}
        </button>
      </nav>
    </section>
  );
}
