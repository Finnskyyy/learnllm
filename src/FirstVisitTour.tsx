import { useEffect, useState } from 'react';
import { copy } from './copy.js';
import { useLearningLevel } from './learning-level.js';

const STORAGE_KEY = 'learnllm.first-visit-tour';

function initialStep(): number | null {
  return window.localStorage.getItem(STORAGE_KEY) === null ? 0 : null;
}

export function FirstVisitTour() {
  const [stepIndex, setStepIndex] = useState<number | null>(initialStep);
  const { level } = useLearningLevel();
  const steps = copy.tour.steps;
  const step = stepIndex === null ? null : steps[stepIndex];

  useEffect(() => {
    if (!step) return;

    const target = document.querySelector<HTMLElement>(`[data-tour-target="${step.target}"]`);
    if (!target) return;
    if (target instanceof HTMLButtonElement) target.click();
    target.focus({ preventScroll: true });
    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, [step]);

  function finish() {
    window.localStorage.setItem(STORAGE_KEY, 'done');
    setStepIndex(null);
  }

  if (!step || stepIndex === null) return null;

  return (
    <section aria-label={copy.tour.region} className="first-visit-tour">
      <div aria-live="polite" className="first-visit-tour-copy">
        <p className="first-visit-tour-progress">{copy.tour.stepLabel(stepIndex + 1, steps.length)}</p>
        <h2>{step.title}</h2>
        <p>{step.description[level]}</p>
      </div>
      <nav aria-label={copy.tour.controls} className="first-visit-tour-controls">
        <button
          disabled={stepIndex === 0}
          onClick={() => setStepIndex(stepIndex - 1)}
          type="button"
        >
          {copy.tour.previous}
        </button>
        {stepIndex < steps.length - 1 ? (
          <button onClick={() => setStepIndex(stepIndex + 1)} type="button">
            {copy.tour.next}
          </button>
        ) : (
          <button onClick={finish} type="button">{copy.tour.finish}</button>
        )}
        <button className="first-visit-tour-dismiss" onClick={finish} type="button">
          {copy.tour.dismiss}
        </button>
      </nav>
    </section>
  );
}
