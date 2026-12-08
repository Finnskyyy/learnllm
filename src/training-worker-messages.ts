import type { AdamTrainingSnapshot } from './training.js';
import type { TransformerModel } from './model.js';

export type TrainingWorkerInput =
  | {
    type: 'start';
    model: TransformerModel;
    maxSteps: number;
    snapshotInterval: number;
  }
  | { type: 'stop' };

export type TrainingWorkerOutput =
  | { type: 'snapshot'; snapshot: AdamTrainingSnapshot }
  | { type: 'stopped'; step: number }
  | { type: 'complete'; step: number };
