export const continuousTrainingCopy = Object.freeze({
  title: 'Explore continuous training',
  explanations: Object.freeze({
    overview: Object.freeze({
      beginner: 'The worker trains the model in the background on eight short exchanges: 276 places where one character follows another. Adam (adaptive moment estimation) adjusts weights (the model’s learned numbers) using smoothed gradients, signals about how a small change affects prediction quality. A snapshot is a saved copy of the model and its measurements at one moment. No snapshot exists until training starts: Step 0 records the unchanged starting model, then later snapshots save progress every 20 updates and when training stops or finishes. Use the slider to inspect a saved state; the explanations beside each result show how to read it.',
      advanced: 'The worker applies Adam (adaptive moment estimation) to mean next-character loss across 8 stored exchanges (276 target positions). Adam maintains first and second gradient moments to update every parameter. It records an unchanged Step 0 baseline, then the model, loss, and freshly evaluated gradients every 20 updates and at stop or completion. The slider selects a saved state without issuing another training command.',
    }),
    snapshot: (step: number | null) => Object.freeze({
      beginner: step === null
        ? 'No training snapshot exists yet. Start Adam training to capture the active model as Step 0; that first snapshot measures its loss and gradients without updating its weights. Later snapshots are saved every 20 updates and when training stops or finishes. The slider chooses which saved model the readouts describe.'
        : step === 0
          ? 'Step 0 is the first snapshot: it captures the active model before Adam changes any weight. Its loss and gradients are measured at this starting point, with no weight changes yet. Later saved steps count updates from this baseline.'
          : `Step ${step} is a saved model after ${step} Adam updates. The loss, gradient matrix, attention, and weight-change list below describe this saved state. Move the slider to compare another snapshot; selecting one does not resume or change training.`,
      advanced: step === null
        ? 'Before the first snapshot, the readouts have no captured training state. Starting the worker copies the active model into an Adam session, evaluates loss and gradients at Step 0 without an update, then records snapshots every 20 updates and at stop or completion.'
        : step === 0
          ? 'Step 0 is the session baseline: the snapshot contains a copy of the active model before any Adam update, plus loss and gradients evaluated at those starting weights. Later step numbers count optimizer updates from this baseline.'
          : `The selected Step ${step} snapshot contains model parameters after ${step} Adam updates and loss and gradients evaluated at those parameters. The other panels read this same saved state. Selecting it only changes inspection; it does not resume the worker or alter its training controls.`,
    }),
    loss: (step: number | null) => Object.freeze({
      beginner: step === null
        ? 'No loss has been measured yet. Loss is a penalty for giving the expected next character a small chance; lower loss means better average guesses on the eight practice exchanges. After snapshots arrive, the number above follows the selected one, while the curve connects all saved steps and the captions show the first and latest measurements.'
        : step === 0
          ? 'At Step 0, the number above is the starting model’s average penalty across 276 next-character targets from eight practice exchanges. Lower loss means expected characters received more chance on average. The curve connects saved snapshots; its captions give the first and latest exact losses.'
          : `At selected Step ${step}, the number above is this model’s average penalty for the expected next character across the 276 targets in eight practice exchanges. Compare it with Step 0 to see whether training has reduced that penalty. The curve connects saved snapshots; its vertical scale stretches from the lowest to highest recorded loss, so use the captions for exact first and latest values.`,
      advanced: step === null
        ? 'No snapshot loss exists yet. Each snapshot reports mean cross-entropy: the mean negative log probability assigned to the expected character across 276 shifted targets from eight exchanges. The selected-snapshot number follows the slider; curve vertices are all saved steps, and the endpoint captions give exact first and latest losses.'
        : step === 0
          ? 'At Step 0, the displayed loss is mean cross-entropy over 276 shifted next-character targets from the eight stored exchanges, evaluated before any update. The number above follows the selected snapshot; the curve connects all saved steps and the endpoint captions show exact first and latest losses.'
          : `At selected Step ${step}, the displayed loss is mean negative log probability for the expected character across the same 276 targets. The output follows this selected snapshot. Curve vertices are saved steps; their vertical positions are scaled to the lowest and highest recorded losses, while the endpoint captions show exact first and latest values.`,
    }),
    gradients: (step: number | null, matrixName: string | null, rows: number, columns: number) => Object.freeze({
      beginner: step === null
        ? 'No gradient matrix has been captured yet. A matrix is a grid of numbers; here, each cell shows one weight’s gradient. A gradient is a signed signal for whether increasing a weight a little would raise or lower the average loss near the current model. The first snapshot evaluates one for every shown weight; after that, select a matrix and cell to read its row, column, and exact value.'
        : step === 0
          ? `At Step 0, the grid shows how each weight in ${matrixName ?? 'the selected matrix'} affects the starting model’s average loss. A gradient is a signed local sensitivity, not the amount Adam changed a weight. Select a cell to see its row, column, and exact value below; the largest-changes panel reports actual differences.`
          : `At selected Step ${step}, each cell is the signed gradient for a weight in ${matrixName ?? 'the selected matrix'}, evaluated at this saved model. A gradient indicates how a small weight increase would change average loss nearby; it is not the amount Adam changed the weight. Select a cell to read its row, column, and exact value below.`,
      advanced: step === null
        ? 'No gradient matrix has been captured yet. At each snapshot, the worker evaluates the derivative of mean training loss with respect to every entry in each displayed weight matrix. Select a matrix and cell after the first snapshot to inspect a signed partial derivative at its row and column.'
        : step === 0
          ? `At Step 0, this ${rows} × ${columns} ${matrixName ?? 'weight matrix'} contains partial derivatives of mean loss with respect to its weights, evaluated at the starting model over 276 targets. The selected cell’s readout is ∂L/∂w for that row and column. Adam’s update is not simply this value; its first and second moments also affect the change.`
          : `At selected Step ${step}, this ${rows} × ${columns} ${matrixName ?? 'weight matrix'} contains partial derivatives of mean loss with respect to its weights at this saved model, over the same 276 targets. The selected cell’s readout is ∂L/∂w for its row and column. Adam’s actual update also depends on its accumulated first and second moments.`,
    }),
    changes: (step: number | null) => Object.freeze({
      beginner: step === null
        ? 'No weight changes can be compared yet. Once a snapshot exists, this list compares its saved weights with the active model captured when training began; that starting model is the comparison point for every later snapshot.'
        : step === 0
          ? 'Step 0 is the starting model itself, so its weights have not changed from the starting model and the list is empty. Later snapshots compare against this same model captured when training began, not just against the previous snapshot.'
          : `At Step ${step}, the list shows the five biggest changes among the displayed weights since training began. Each row gives a weight’s matrix position, its starting and saved values, and the signed difference. The comparison always uses the same starting model, not the previous snapshot.`,
      advanced: step === null
        ? 'No selected snapshot is available to compare. For a later snapshot, each listed matrix weight is compared with the active model captured at worker start.'
        : step === 0
          ? 'At Step 0, the selected model is the baseline, so every displayed matrix-weight difference is zero and there are no rows. Later snapshots keep comparing with the active model captured when training began.'
          : `At Step ${step}, each row gives Δw = w_selected − w_start for one weight-matrix element; the list sorts all displayed matrix weights by |Δw| and shows the five largest. The baseline is the active model captured at worker start, not the previous snapshot; row and column numbers are one-based, and biases are not included.`,
    }),
    attention: (step: number | null, rows: number, columns: number) => {
      const state = step === null
        ? 'Before the first training snapshot, this uses the current active model'
        : step === 0
          ? 'At Step 0, this uses the starting model'
          : `At Step ${step}, this uses the selected saved model`;
      return Object.freeze({
        beginner: `${state} in the ${rows} × ${columns} grid above, on the same fixed input shown as “user: hello / bot:”. The slash marks a line break, and its ${rows} positions include a final space after “bot:”. Attention is how a character gathers information from earlier characters. Each row is a query position (the character asking for context); each column is a key position (an earlier or current character it can use). Select a cell to read its share of attention. Future positions to the right have zero share, and later snapshots reuse the same input so their differences come from the model.`,
        advanced: `${state} in the ${rows} × ${columns} layer 1, head 1 attention matrix on the fixed ${rows}-token input shown as “user: hello / bot:” (slash means newline; the final token is a space). Row i selects query vector qᵢ; column j selects key vector kⱼ. The cell is wᵢⱼ = softmax over j(qᵢ·kⱼ/√4), after scores for future positions j > i are set to −∞; √4 = 2 because the head width is four. Each row’s visible weights sum to one. The selected cell’s exact value is below; every snapshot uses these same positions.`,
      });
    },
  }),
  matrixSeries: Object.freeze([
    ['tokenEmbedding', 'Token embedding'],
    ['positionEmbedding', 'Position embedding'],
  ] as const),
  block: (number: number) => `Block ${number}`,
  matrixNames: Object.freeze({
    queryWeight: 'Query weight',
    keyWeight: 'Key weight',
    valueWeight: 'Value weight',
    attentionOutputWeight: 'Attention output weight',
    mlpInputWeight: 'MLP input weight',
    mlpOutputWeight: 'MLP output weight',
    outputWeight: 'Output weight',
  }),
  gradientFor: (matrix: string) => `Gradient for ${matrix}`,
  rowName: 'row',
  columnName: 'column',
  queryToken: 'query token',
  keyToken: 'key token',
  weightChange: (rank: number, name: string, row: number, column: number) =>
    `${rank}. ${name}[${row}, ${column}]`,
  stepLabel: 'Step',
  step: (number: number) => `Step ${number}`,
  description: 'Run up to 2,000 Adam steps, with a snapshot every 20 steps, then compare loss, gradients, weight changes, and attention over time.',
  ready: 'Ready to train · the first snapshot records the active model.',
  starting: 'Preparing the first snapshot…',
  training: (step: number, maxSteps: number) => `Training · step ${step} of ${maxSteps}`,
  stopping: 'Stop requested · finishing the current step…',
  stopped: (step: number) => `Stopped at step ${step}`,
  cancelled: (step: number) => `Training cancelled after step ${step} because the active model changed. Earlier snapshots are still available.`,
  complete: (step: number) => `Training complete · ${step} steps`,
  workerError: 'The training worker stopped unexpectedly. Start again to retry.',
  start: 'Start Adam training',
  stop: 'Stop Adam training',
  followLatest: 'Follow latest snapshot',
  lossTitle: 'Training loss',
  lossCurve: 'Training loss curve',
  lossValue: 'Current snapshot loss',
  snapshotLabel: 'Training snapshot',
  snapshotCount: (count: number) => `${count} snapshots · every 20 steps plus the final state`,
  matrixLabel: 'Gradient matrix',
  gradientsTitle: 'Matrix weight gradients',
  gradientHelp: 'Each color shows the gradient at this snapshot. Select a cell to read its value.',
  attentionTitle: 'Attention on one fixed input',
  attentionContext: 'user: hello / bot:',
  attentionCanvas: 'Attention weights for layer 1, head 1',
  attentionHelp: 'The same prompt and token positions are used at every snapshot. Select a cell to read its attention weight.',
  largestChanges: 'Largest actual weight changes',
  noChanges: 'No weight changes at step 0.',
  noSnapshots: 'Start training to capture the active model and its gradients.',
  noWeightChanges: 'The selected snapshot has no weight changes to compare.',
  activeModelDescription: (step: number) => `Adam training · step ${step}`,
});
