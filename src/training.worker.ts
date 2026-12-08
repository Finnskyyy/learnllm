import { createAdamTrainingSession, DEFAULT_TRAINING_OPTIONS } from './training.js';
import type { TrainingWorkerInput, TrainingWorkerOutput } from './training-worker-messages.js';

const workerScope = self as unknown as {
  onmessage: ((event: MessageEvent<TrainingWorkerInput>) => void) | null;
  postMessage(message: TrainingWorkerOutput): void;
};

let stopRequested = false;
let currentStep = 0;
let lastSnapshotStep = -1;
let maxSteps = 0;
let snapshotInterval = 20;
let session: ReturnType<typeof createAdamTrainingSession> | null = null;

function sendSnapshot() {
  if (!session) return;
  const snapshot = session.snapshot();
  lastSnapshotStep = snapshot.step;
  workerScope.postMessage({ type: 'snapshot', snapshot });
}

function finish(type: 'stopped' | 'complete') {
  if (lastSnapshotStep !== currentStep) sendSnapshot();
  workerScope.postMessage({ type, step: currentStep });
  session = null;
}

function runNextStep() {
  if (!session) return;
  if (stopRequested) {
    finish('stopped');
    return;
  }
  if (currentStep >= maxSteps) {
    finish('complete');
    return;
  }

  session.step();
  currentStep += 1;
  if (currentStep % snapshotInterval === 0 || currentStep === maxSteps) sendSnapshot();
  if (currentStep === maxSteps) {
    finish('complete');
  } else {
    setTimeout(runNextStep, 0);
  }
}

workerScope.onmessage = (event) => {
  if (event.data.type === 'stop') {
    stopRequested = true;
    return;
  }

  if (event.data.type === 'start') {
    stopRequested = false;
    currentStep = 0;
    lastSnapshotStep = -1;
    maxSteps = event.data.maxSteps;
    snapshotInterval = event.data.snapshotInterval;
    session = createAdamTrainingSession(event.data.model, {
      ...DEFAULT_TRAINING_OPTIONS,
      seed: event.data.model.seed,
      steps: maxSteps,
    });
    sendSnapshot();
    setTimeout(runNextStep, 0);
  }
};
