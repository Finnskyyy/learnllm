export const continuousTrainingCopy = Object.freeze({
  title: 'Explore continuous training',
  explanations: Object.freeze({
    overview: Object.freeze({
      beginner: 'What does repeated practice change? This run checks eight short exchanges at 276 places where one character follows another. It saves Step 0 before changing any learned number, then saves another snapshot every 20 updates and when you stop; a snapshot is one frozen model and its measurements. Adam (adaptive moment estimation) is the update rule: it smooths gradients, the clues about how a small number change affects the loss, before adjusting weights (learned numbers). Use the slider to compare saved moments; each panel explains its readout.',
      advanced: 'The worker applies Adam (adaptive moment estimation) to mean next-character loss across 8 stored exchanges (276 target positions). Adam maintains first and second gradient moments to update every parameter. It records an unchanged Step 0 baseline, then the model, loss, and freshly evaluated gradients every 20 updates and at stop or completion. The slider selects a saved state without issuing another training command.',
    }),
    snapshot: (step: number | null) => Object.freeze({
      beginner: step === null
        ? 'What can I inspect before practice starts? No training snapshot exists yet. Starting Adam training saves the active model as Step 0 and measures its loss and gradients without changing a weight. Later snapshots save the model after more updates; the slider chooses which saved moment every readout describes.'
        : step === 0
          ? 'How much has changed at the start? Step 0 is the active model before Adam changes any weight. Its loss and gradients measure the starting guesses; the weight-change list is empty because this is the comparison point. Later step numbers count updates from here.'
          : `Which moment are the panels showing? Step ${step} is a saved model after ${step} Adam updates. Its loss and gradient grid measure this model, the attention grid reuses the same text, and the weight list compares its learned numbers with Step 0. Move the slider to compare another saved moment; this only changes what you inspect.`,
      advanced: step === null
        ? 'Before the first snapshot, the readouts have no captured training state. Starting the worker copies the active model into an Adam session, evaluates loss and gradients at Step 0 without an update, then records snapshots every 20 updates and at stop or completion.'
        : step === 0
          ? 'Step 0 is the session baseline: the snapshot contains a copy of the active model before any Adam update, plus loss and gradients evaluated at those starting weights. Later step numbers count optimizer updates from this baseline.'
          : `The selected Step ${step} snapshot contains model parameters after ${step} Adam updates and loss and gradients evaluated at those parameters. The other panels read this same saved state. Selecting it only changes inspection; it does not resume the worker or alter its training controls.`,
    }),
    loss: (step: number | null, selectedLoss: number | null, startingLoss: number | null) => Object.freeze({
      beginner: step === null
        ? 'What does loss tell me? No loss has been measured yet. Loss is a penalty for giving the expected next character too little chance, averaged over the eight practice exchanges. After the first snapshot, the number above follows the selected moment; each point on the curve is a saved moment. The gradient grid below gives clues about which learned numbers could lower this penalty.'
        : step === 0
          ? `How good were the starting guesses? At Step 0, the displayed ${selectedLoss?.toFixed(8) ?? '—'} is the starting model’s average penalty across 276 next-character targets in eight practice exchanges. Lower loss means the known next characters got more chance. This is the first point on the curve; later points show whether repeated updates lower the penalty.`
          : `Did practice lower the penalty? At selected Step ${step}, this model’s average penalty is ${selectedLoss?.toFixed(8) ?? '—'} across 276 next-character targets. Step 0 was ${startingLoss?.toFixed(8) ?? '—'}, so this is ${selectedLoss !== null && startingLoss !== null ? `${Math.abs(selectedLoss - startingLoss).toFixed(8)} ${selectedLoss < startingLoss ? 'lower' : selectedLoss > startingLoss ? 'higher' : 'the same'} than the starting loss` : 'being compared with Step 0'}. Each curve point is a saved moment; its height shows the penalty, but the chart stretches between the lowest and highest recorded losses, so use the printed values for an exact comparison. The gradient grid below is a clue about how one small weight change could affect this loss.`,
      advanced: step === null
        ? 'No snapshot loss exists yet. Each snapshot reports mean cross-entropy: the mean negative log probability assigned to the expected character across 276 shifted targets from eight exchanges. The selected-snapshot number follows the slider; curve vertices are all saved steps, and the endpoint captions give exact first and latest losses.'
        : step === 0
          ? 'At Step 0, the displayed loss is mean cross-entropy over 276 shifted next-character targets from the eight stored exchanges, evaluated before any update. The number above follows the selected snapshot; the curve connects all saved steps and the endpoint captions show exact first and latest losses.'
          : `At selected Step ${step}, the displayed loss is mean negative log probability for the expected character across the same 276 targets. The output follows this selected snapshot. Curve vertices are saved steps; their vertical positions are scaled to the lowest and highest recorded losses, while the endpoint captions show exact first and latest values.`,
    }),
    gradients: (step: number | null, matrixName: string | null, rows: number, columns: number) => Object.freeze({
      beginner: step === null
        ? 'What would one cell in this grid tell me? No gradient matrix has been captured yet. A matrix is a grid of numbers, and each cell will show a weight’s gradient: a signed clue about whether a tiny increase would raise or lower average loss near this model. After Step 0 is saved, choose a matrix and cell to read its row, column, and value; the change list below shows what Adam actually changed.'
        : step === 0
          ? `What does the selected gradient mean? At Step 0, each cell in ${matrixName ?? 'the selected matrix'} shows whether a tiny increase to that weight would raise or lower the starting model’s average penalty. The selected cell’s row, column, and signed value appear below. This is a direction clue, not a change Adam already made; Step 0 is still unchanged.`
          : `What does this saved model’s gradient suggest? At selected Step ${step}, each cell in ${matrixName ?? 'the selected matrix'} is a signed clue about how a tiny increase to that weight would affect average penalty near this model. The selected cell’s row, column, and exact value appear below. It is not the amount Adam changed the weight; compare the actual change in the list below.`,
      advanced: step === null
        ? 'No gradient matrix has been captured yet. At each snapshot, the worker evaluates the derivative of mean training loss with respect to every entry in each displayed weight matrix. Select a matrix and cell after the first snapshot to inspect a signed partial derivative at its row and column.'
        : step === 0
          ? `At Step 0, this ${rows} × ${columns} ${matrixName ?? 'weight matrix'} contains partial derivatives of mean loss with respect to its weights, evaluated at the starting model over 276 targets. The selected cell’s readout is ∂L/∂w for that row and column. Adam’s update is not simply this value; its first and second moments also affect the change.`
          : `At selected Step ${step}, this ${rows} × ${columns} ${matrixName ?? 'weight matrix'} contains partial derivatives of mean loss with respect to its weights at this saved model, over the same 276 targets. The selected cell’s readout is ∂L/∂w for its row and column. Adam’s actual update also depends on its accumulated first and second moments.`,
    }),
    changes: (step: number | null, largestChange: {
      name: string;
      row: number;
      column: number;
      before: number;
      after: number;
      change: number;
    } | null) => Object.freeze({
      beginner: step === null
        ? 'What has training changed? No weight changes can be compared yet. Once a snapshot exists, each row will compare a saved learned number with the active model captured when training began. That same starting model is the baseline for every later snapshot.'
        : step === 0
          ? 'What has changed at the starting moment? Step 0 is the model training began with, so none of its weights have changed and the list is empty. Later rows show a learned number before and after updates plus the signed difference, always compared with this same starting model.'
          : `Which learned number moved most by Step ${step}? ${largestChange ? `${largestChange.name}[${largestChange.row + 1}, ${largestChange.column + 1}] went from ${largestChange.before.toFixed(8)} to ${largestChange.after.toFixed(8)}, a change of ${largestChange.change >= 0 ? '+' : ''}${largestChange.change.toFixed(8)}.` : 'The list shows the largest changes among the displayed weights.'} Each row gives a starting value, saved value, and signed difference. These are actual changes since Step 0, not just since the previous snapshot.`,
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
        beginner: `What does this grid show about the saved model? ${state}, using the same fixed text “user: hello / bot:” each time; the slash means a new line, and the ${rows} positions end with the space after “bot:”. Attention is how much a character uses earlier or current characters when it builds its next calculation. Each row is the character asking for context; each column is one it can use. For example, position ${rows} is the final space and cannot use any later position, so future cells are zero. Select a cell to read its share. Because every snapshot uses these same characters in the same positions, compare two grids to see how learned weights changed attention.`,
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
