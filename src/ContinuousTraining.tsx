import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
} from 'react';
import { forward, type Matrix, type ModelParameters, type TransformerModel } from './model.js';
import { formatEightDecimalNumber } from './number-format.js';
import { continuousTrainingCopy as copy } from './continuous-training-copy.js';
import { MatrixHeatmap } from './inspector/MatrixHeatmap.js';
import { useLearningLevel } from './learning-level.js';
import { tokenize } from './tokenizer.js';
import type { AdamTrainingSnapshot } from './training.js';
import type { TrainingWorkerInput, TrainingWorkerOutput } from './training-worker-messages.js';
import './continuous-training.css';

const MAX_STEPS = 2000;
const SNAPSHOT_INTERVAL = 20;
const FIXED_CONTEXT = tokenize('user: hello\nbot: ').tokenIds;
const MATRIX_SERIES = copy.matrixSeries;

interface ContinuousTrainingProps {
  activeModel: TransformerModel;
  onModelSnapshot: (model: TransformerModel, description: string) => void;
}

export interface ContinuousTrainingHandle {
  cancelTraining(): void;
}

interface NamedMatrix {
  name: string;
  matrix: Matrix;
}

interface WeightChange {
  name: string;
  row: number;
  column: number;
  before: number;
  after: number;
  change: number;
}

function weightMatrices(parameters: ModelParameters): NamedMatrix[] {
  const matrices: NamedMatrix[] = MATRIX_SERIES.map(([key, name]) => ({
    name,
    matrix: parameters[key],
  }));
  for (const [layerIndex, block] of parameters.blocks.entries()) {
    const layerLabel = copy.block(layerIndex + 1);
    matrices.push(
      { name: `${layerLabel} · ${copy.matrixNames.queryWeight}`, matrix: block.query.weight },
      { name: `${layerLabel} · ${copy.matrixNames.keyWeight}`, matrix: block.key.weight },
      { name: `${layerLabel} · ${copy.matrixNames.valueWeight}`, matrix: block.value.weight },
      { name: `${layerLabel} · ${copy.matrixNames.attentionOutputWeight}`, matrix: block.attentionOutput.weight },
      { name: `${layerLabel} · ${copy.matrixNames.mlpInputWeight}`, matrix: block.mlpIn.weight },
      { name: `${layerLabel} · ${copy.matrixNames.mlpOutputWeight}`, matrix: block.mlpOut.weight },
    );
  }
  matrices.push({ name: copy.matrixNames.outputWeight, matrix: parameters.output.weight });
  return matrices;
}

function gradientMatrices(parameters: ModelParameters): NamedMatrix[] {
  return weightMatrices(parameters);
}

function attentionMatrix(model: TransformerModel): Matrix {
  const weights = forward(model, FIXED_CONTEXT).layers[0]!.attentionWeights;
  const { queries, keys, data } = weights;
  return {
    rows: queries,
    columns: keys,
    data: new Float64Array(data.subarray(0, queries * keys)),
  };
}

function largestChanges(initial: TransformerModel, current: TransformerModel): WeightChange[] {
  const initialMatrices = weightMatrices(initial.parameters);
  const currentMatrices = weightMatrices(current.parameters);
  const changes: WeightChange[] = [];
  for (const [matrixIndex, matrix] of currentMatrices.entries()) {
    const before = initialMatrices[matrixIndex]!.matrix;
    for (let index = 0; index < matrix.matrix.data.length; index += 1) {
      const beforeValue = before.data[index]!;
      const afterValue = matrix.matrix.data[index]!;
      changes.push({
        name: matrix.name,
        row: Math.floor(index / matrix.matrix.columns),
        column: index % matrix.matrix.columns,
        before: beforeValue,
        after: afterValue,
        change: afterValue - beforeValue,
      });
    }
  }
  return changes
    .sort((left, right) => Math.abs(right.change) - Math.abs(left.change))
    .slice(0, 5);
}

function lossCurve(snapshots: readonly AdamTrainingSnapshot[]): string {
  if (snapshots.length < 2) return '';
  const width = 720;
  const height = 150;
  const horizontalPadding = 12;
  const verticalPadding = 12;
  const losses = snapshots.map((snapshot) => snapshot.loss);
  const minimum = Math.min(...losses);
  const maximum = Math.max(...losses);
  const range = Math.max(1e-12, maximum - minimum);
  return snapshots.map((snapshot, index) => {
    const x = horizontalPadding + index * (width - horizontalPadding * 2) / (snapshots.length - 1);
    const y = height - verticalPadding
      - (snapshot.loss - minimum) * (height - verticalPadding * 2) / range;
    return `${x},${y}`;
  }).join(' ');
}

export const ContinuousTraining = forwardRef<ContinuousTrainingHandle, ContinuousTrainingProps>(
  function ContinuousTraining({ activeModel, onModelSnapshot }, ref) {
    const { level } = useLearningLevel();
    const workerRef = useRef<Worker | null>(null);
    const snapshotsRef = useRef<AdamTrainingSnapshot[]>([]);
    const followLatestRef = useRef(true);
    const [snapshots, setSnapshots] = useState<AdamTrainingSnapshot[]>([]);
    const [selectedSnapshotIndex, setSelectedSnapshotIndex] = useState(0);
    const [initialModel, setInitialModel] = useState<TransformerModel | null>(null);
    const [isRunning, setIsRunning] = useState(false);
    const [isStopping, setIsStopping] = useState(false);
    const [status, setStatus] = useState<string>(copy.ready);
    const [selectedMatrixName, setSelectedMatrixName] = useState(
      `${copy.block(1)} · ${copy.matrixNames.queryWeight}`,
    );

    useEffect(() => () => workerRef.current?.terminate(), []);

    const selectedSnapshot = snapshots[selectedSnapshotIndex] ?? snapshots.at(-1) ?? null;
    const inspectedModel = selectedSnapshot?.model ?? activeModel;
    const attention = useMemo(() => attentionMatrix(inspectedModel), [inspectedModel]);
    const availableGradients = useMemo(
      () => selectedSnapshot ? gradientMatrices(selectedSnapshot.gradients) : [],
      [selectedSnapshot],
    );
    const selectedGradient = availableGradients.find(({ name }) => name === selectedMatrixName)
      ?? availableGradients[0]
      ?? null;
    const changes = useMemo(
      () => initialModel && selectedSnapshot && selectedSnapshot.step > 0
        ? largestChanges(initialModel, selectedSnapshot.model)
        : [],
      [initialModel, selectedSnapshot],
    );
    const selectedStep = selectedSnapshot?.step ?? 0;
    const selectedSnapshotStep = selectedSnapshot?.step ?? null;
    const latestStep = snapshots.at(-1)?.step ?? 0;

    function receiveSnapshot(snapshot: AdamTrainingSnapshot) {
      const nextSnapshots = [...snapshotsRef.current, snapshot];
      snapshotsRef.current = nextSnapshots;
      setSnapshots(nextSnapshots);
      if (followLatestRef.current) setSelectedSnapshotIndex(nextSnapshots.length - 1);
      setStatus(copy.training(snapshot.step, MAX_STEPS));
      onModelSnapshot(snapshot.model, copy.activeModelDescription(snapshot.step));
    }

    function startTraining() {
      if (workerRef.current) return;
      const worker = new Worker(new URL('./training.worker.ts', import.meta.url), { type: 'module' });
      workerRef.current = worker;
      snapshotsRef.current = [];
      followLatestRef.current = true;
      setSnapshots([]);
      setSelectedSnapshotIndex(0);
      setInitialModel(activeModel);
      setIsRunning(true);
      setIsStopping(false);
      setStatus(copy.starting);

      worker.onmessage = (event: MessageEvent<TrainingWorkerOutput>) => {
        if (workerRef.current !== worker) return;
        const message = event.data;
        if (message.type === 'snapshot') {
          receiveSnapshot(message.snapshot);
          return;
        }

        worker.terminate();
        workerRef.current = null;
        setIsRunning(false);
        setIsStopping(false);
        setStatus(message.type === 'stopped' ? copy.stopped(message.step) : copy.complete(message.step));
      };
      worker.onerror = () => {
        if (workerRef.current !== worker) return;
        worker.terminate();
        workerRef.current = null;
        setIsRunning(false);
        setIsStopping(false);
        setStatus(copy.workerError);
      };

      const message: TrainingWorkerInput = {
        type: 'start',
        model: activeModel,
        maxSteps: MAX_STEPS,
        snapshotInterval: SNAPSHOT_INTERVAL,
      };
      worker.postMessage(message);
    }

    function stopTraining() {
      if (!workerRef.current || isStopping) return;
      setIsStopping(true);
      setStatus(copy.stopping);
      workerRef.current.postMessage({ type: 'stop' } satisfies TrainingWorkerInput);
    }

    function cancelTraining() {
      const worker = workerRef.current;
      if (!worker) return;
      worker.terminate();
      workerRef.current = null;
      setIsRunning(false);
      setIsStopping(false);
      setStatus(copy.cancelled(snapshotsRef.current.at(-1)?.step ?? 0));
    }

    useImperativeHandle(ref, () => ({ cancelTraining }));

    function selectSnapshot(event: ChangeEvent<HTMLInputElement>) {
      followLatestRef.current = false;
      setSelectedSnapshotIndex(Number(event.currentTarget.value));
    }

    function followLatest() {
      followLatestRef.current = true;
      setSelectedSnapshotIndex(Math.max(0, snapshots.length - 1));
    }

    return (
      <section
        className="continuous-training"
        aria-labelledby="continuous-training-title"
        data-tour-target="worker"
        tabIndex={-1}
      >
        <div className="continuous-training-header">
          <div>
            <h2 id="continuous-training-title">{copy.title}</h2>
            <p className="continuous-training-description">{copy.description}</p>
            <p className="continuous-training-explanation" data-testid="continuous-overview-explanation">
              {copy.explanations.overview[level]}
            </p>
          </div>
          <div className="continuous-training-actions">
            <button type="button" onClick={startTraining} disabled={isRunning}>
              {copy.start}
            </button>
            <button type="button" onClick={stopTraining} disabled={!isRunning || isStopping}>
              {copy.stop}
            </button>
          </div>
        </div>

        <p className="continuous-training-status" role="status" data-testid="training-status">{status}</p>

        <section className="continuous-training-loss" aria-labelledby="continuous-loss-title">
          <div className="continuous-training-subheading">
            <h3 id="continuous-loss-title">{copy.lossTitle}</h3>
            <output aria-label={copy.lossValue}>
              {selectedSnapshot ? formatEightDecimalNumber(selectedSnapshot.loss) : '—'}
            </output>
          </div>
          <svg
            aria-label={copy.lossCurve}
            className="continuous-training-curve"
            role="img"
            viewBox="0 0 720 150"
            preserveAspectRatio="none"
          >
            <polyline points={lossCurve(snapshots)} />
          </svg>
          <div className="continuous-training-loss-labels">
            <span>{copy.step(0)} · {snapshots[0] ? formatEightDecimalNumber(snapshots[0].loss) : '—'}</span>
            <span>{copy.step(latestStep)} · {snapshots.at(-1) ? formatEightDecimalNumber(snapshots.at(-1)!.loss) : '—'}</span>
          </div>
          <p className="continuous-training-explanation" data-testid="continuous-loss-explanation">
            {copy.explanations.loss(
              selectedSnapshotStep,
              selectedSnapshot?.loss ?? null,
              snapshots[0]?.loss ?? null,
            )[level]}
          </p>
        </section>

        <div className="continuous-training-timeline">
          <label htmlFor="training-snapshot-slider">{copy.snapshotLabel}</label>
          <input
            id="training-snapshot-slider"
            aria-label={copy.snapshotLabel}
            type="range"
            min="0"
            max={Math.max(0, snapshots.length - 1)}
            step="1"
            value={Math.min(selectedSnapshotIndex, Math.max(0, snapshots.length - 1))}
            disabled={snapshots.length < 2}
            onChange={selectSnapshot}
          />
          <output>
            {copy.stepLabel} <span data-testid="selected-snapshot-step">{selectedStep}</span>
          </output>
          <span>{copy.snapshotCount(snapshots.length)}</span>
          <button type="button" onClick={followLatest} disabled={snapshots.length === 0}>
            {copy.followLatest}
          </button>
        </div>
        <p className="continuous-training-explanation" data-testid="continuous-snapshot-explanation">
          {copy.explanations.snapshot(selectedSnapshotStep)[level]}
        </p>

        <div className="continuous-training-inspectors">
          <section className="continuous-training-inspector" aria-labelledby="gradient-title">
            <div className="continuous-training-subheading">
              <h3 id="gradient-title">{copy.gradientsTitle}</h3>
              <label>
                <span className="sr-only">{copy.matrixLabel}</span>
                <select
                  aria-label={copy.matrixLabel}
                  value={selectedGradient?.name ?? selectedMatrixName}
                  disabled={!selectedSnapshot}
                  onChange={(event) => setSelectedMatrixName(event.currentTarget.value)}
                >
                  {availableGradients.map(({ name }) => <option key={name}>{name}</option>)}
                </select>
              </label>
            </div>
            <p className="continuous-training-explanation" data-testid="continuous-gradient-explanation">
              {copy.explanations.gradients(
                selectedSnapshotStep,
                selectedGradient?.name ?? selectedMatrixName,
                selectedGradient?.matrix.rows ?? 0,
                selectedGradient?.matrix.columns ?? 0,
              )[level]}
            </p>
            {selectedGradient ? (
              <div data-testid="gradient-heatmap">
                <MatrixHeatmap
                  ariaLabel={copy.gradientFor(selectedGradient.name)}
                  columnName={copy.columnName}
                  helpText={copy.gradientHelp}
                  matrix={selectedGradient.matrix}
                  rowName={copy.rowName}
                />
              </div>
            ) : <p className="continuous-training-empty">{copy.noSnapshots}</p>}
          </section>

          <section className="continuous-training-inspector" aria-labelledby="attention-title">
            <div className="continuous-training-subheading">
              <h3 id="attention-title">{copy.attentionTitle}</h3>
              <code>{copy.attentionContext}</code>
            </div>
            <p className="continuous-training-explanation" data-testid="continuous-attention-explanation">
              {copy.explanations.attention(selectedSnapshotStep, attention.rows, attention.columns)[level]}
            </p>
            <div data-testid="attention-heatmap">
              <MatrixHeatmap
                ariaLabel={copy.attentionCanvas}
                columnName={copy.keyToken}
                helpText={copy.attentionHelp}
                matrix={attention}
                rowName={copy.queryToken}
              />
            </div>
          </section>

          <section className="continuous-training-inspector continuous-training-movers" aria-label={copy.largestChanges}>
            <h3>{copy.largestChanges}</h3>
            <p className="continuous-training-explanation" data-testid="continuous-changes-explanation">
              {copy.explanations.changes(selectedSnapshotStep, changes[0] ?? null)[level]}
            </p>
            {!selectedSnapshot || selectedSnapshot.step === 0 ? (
              <p className="continuous-training-empty">{selectedSnapshot ? copy.noChanges : copy.noSnapshots}</p>
            ) : changes.length === 0 ? (
              <p className="continuous-training-empty">{copy.noWeightChanges}</p>
            ) : (
              <ol>
                {changes.map((change, index) => (
                  <li key={`${change.name}-${change.row}-${change.column}`}>
                    <span>{copy.weightChange(index + 1, change.name, change.row + 1, change.column + 1)}</span>
                    <code>
                      {formatEightDecimalNumber(change.before)} → {formatEightDecimalNumber(change.after)}
                      {' '}({change.change >= 0 ? '+' : ''}{formatEightDecimalNumber(change.change)})
                    </code>
                  </li>
                ))}
              </ol>
            )}
          </section>
        </div>
      </section>
    );
  },
);
