export const inspectorCopy = Object.freeze({
  traceRegion: 'Trace inspector',
  title: 'Follow a prediction',
  selectedModel: 'Selected model',
  modelSeed: (seed: number) => `Model seed ${seed}`,
  dimensionsCount: (count: number) => `${count} dimensions`,
  parameterCount: (count: number) => `${count.toLocaleString('en-US')} parameters`,
  stationNavigation: 'Stations',
  stations: Object.freeze([
    'Text',
    'Tokens',
    'Token IDs',
    'Embeddings',
    'Layer 1',
    'Layer 2',
    'Logits',
    'Probabilities',
    'Selection',
  ]),
  modelInput: 'Exact model input',
  normalizedInput: 'Lowercase input',
  discardedCharacters: 'Discarded characters',
  none: 'None',
  currentContext: 'Current model context',
  tokenCount: (count: number) => `${count} tokens`,
  inputTokens: 'Tokenized input',
  contextSequence: 'Select a token in the model context',
  tracePlaceholder: 'Select an entry above to inspect this position.',
  tokenLookup: (tokenId: number) => `Token ID ${tokenId} selects the learned token row.`,
  positionLookup: (position: number) =>
    `Position ${position} selects a learned position vector. The model adds it to the token vector before layer 1.`,
  inputStationExplanations: Object.freeze({
    text: Object.freeze({
      beginner: 'The first box is the full conversation text sent for this turn, including the user: and bot: labels. The second box only lowercases it; unsupported characters can still appear there and are listed under Discarded characters. This model keeps only 34 known characters, so the ordered list below shows which characters remain. If more than 64 supported characters remain, the context strip above shows only the latest 64 that the model reads.',
      advanced: 'The original field is the turn’s formatted text, including the user: and bot: labels. Normalization lowercases but does not filter: unsupported characters can remain in that field and are listed as discarded. Tokenization removes them and maps retained characters through the 34-entry vocabulary. The token and ID stations show the full turn; forward inference reads only the last 64 tokens, shown in the context strip.',
    }),
    tokens: Object.freeze({
      beginner: 'A token is one piece of text the model processes; here, each supported character is one token. Each chip pairs a character with its token ID, the number that looks up that character’s learned values. This list keeps the order of every supported character in the full turn, including its user: and bot: labels; repeated characters can share an ID but appear at different places. If there are over 64 tokens, the context strip above shows only the last 64 the model reads.',
      advanced: 'Character tokenization maps each retained vocabulary character to its integer ID, preserving sequence order. Read each chip as (character, ID); repeated characters share an ID but occupy distinct positions. This list covers the full formatted turn, while the model uses at most the last 64 tokens shown in the context strip. That ordered ID sequence indexes token rows and is combined with position vectors before layer 1.',
    }),
    tokenIds: Object.freeze({
      beginner: 'Each code is a token ID: a fixed number for a character type, so repeated characters keep the same ID. The number beside it is the place in the full turn, counted from 1. This station lists all of the turn, but the context strip above is the actual model input and shows at most the last 64 tokens. The model counts context positions from 0 at the beginning of that strip; it selects the position vector, while the token ID selects the character vector.',
      advanced: 'Each code is a vocabulary index that starts at 0; the left-hand count is the place in the full formatted turn, counted from 1. Repeated characters can share an ID while occupying different places. Forward inference keeps at most the last 64 tokens, shown in the context strip, and indexes position embeddings from 0 at the start of that effective context. Token IDs index token-embedding rows; context positions index position-embedding rows.',
    }),
    embeddings: Object.freeze({
      beginner: 'An embedding, or vector, is a learned ordered list of 16 numbers. The selected place is a position in the current context strip, which starts at the latest 64 tokens if the full turn is longer; the model counts from 0 there. Its token ID picks the character’s token vector and its context position picks a position vector, so the same character can have a different input at another place. The first two heatmap rows show those inputs; the third row adds them dimension by dimension. The selected-dimension readout shows both numbers and their sum, which is the input to layer 1.',
      advanced: 'At the selected position, the token ID indexes a 16-value token-embedding row and the zero-based context position indexes a 16-value position-embedding row; context positions start at zero in the effective input, which is the last 64 tokens for a longer turn. Thus one token can have a different input at each position. For each dimension j, embedding[position, j] = tokenEmbedding[tokenId, j] + positionEmbedding[position, j]. The first, second, and third heatmap rows show those operands and their sum; the selected-dimension readout prints them. This sum is the input row to layer 1.',
    }),
  }),
  embeddingColumnEquation: (dimension: number, tokenValue: string, positionValue: string, addedValue: string) =>
    `Dimension ${dimension}: Token vector ${tokenValue} + Position vector ${positionValue} = Added vectors ${addedValue}`,
  logits: 'Next-character logits',
  finalNormalized: 'Final layer-normalized hidden vector',
  finalContextPosition: (position: number) => `Final context position ${position}`,
  finalNormalizedExplanation: 'The learned output projection applies its weights to this vector, then adds a learned bias to produce each logit.',
  outputStationExplanations: Object.freeze({
    logits: Object.freeze({
      beginner: 'The final normalized vector above is an ordered list of 16 numbers from the last context position. Final normalization centers and rescales that list using its average and spread, then applies learned multipliers and offsets before the output layer uses it. For each of 34 characters, the output projection pairs the list with a row of learned weights (numbers adjusted during training), multiplies matching entries, adds the products, then adds a learned bias (an extra learned offset). The result is a logit, a score before probabilities. The rows below pair each score with a character and its token ID, the character’s place in the vocabulary. These scores feed into Probabilities for the selected turn and its saved model.',
      advanced: 'At the final context position, the final layer-normalized hidden vector h has 16 components. The output projection uses W_out with 34 rows and 16 columns, plus a 34-value bias b. For token ID k, z[k] = sum over j=1..16 of W_out[k,j] * h[j] + b[k]. The vector above supplies h; the row below token ID k supplies its raw logit z[k]. Logits are unnormalized scores, not probabilities; this selected turn’s scores feed into temperature-scaled softmax.',
    }),
    probabilities: Object.freeze({
      beginner: 'This step takes the 34 logits on Logits: scores for possible next characters, not chances yet. It uses the temperature saved with the inspected turn; a lower temperature makes score gaps matter more, and a higher one makes them matter less. For each row, divide its logit by temperature, subtract the largest scaled score, then apply the exponential to get a positive shifted value. Subtracting the same maximum keeps the relative chances while keeping the numbers manageable. Divide each shifted value by the displayed sum to get its probability, a chance from 0 to 1. Follow one character across the raw logit, scaled logit, shifted exponential, and probability columns; the readouts above show temperature, maximum, and sum. All 34 probabilities add to 1 and feed the selection step.',
      advanced: 'For each of 34 token IDs k, let z[k] be its raw logit and T the temperature recorded for the inspected turn. Set m = max_j(z[j] / T), e[k] = exp(z[k] / T - m), S = sum of all 34 e values, and p[k] = exp(z[k] / T - m) / S = e[k] / S. Thus the raw-logit, scaled-logit, shifted-exponential, and probability columns in one row are the operands and result for that candidate; the summary gives T, m, and S. Dividing every logit by positive T adjusts distribution sharpness; subtracting shared m preserves probabilities while stabilizing exponentiation. The 34 p values sum to 1 and feed greedy decoding or seeded sampling in Selection.',
    }),
    selection: (
      strategy: 'greedy' | 'sample',
      character: string | null,
      ended: boolean,
    ) => {
      const currentChoice = character === null
        ? 'No character has been emitted yet. “Most likely” shows the highest-probability candidate, not an emitted choice.'
        : `The recorded prediction chose “${character}”, shown above under Generated next character.`;
      const result = character === null
        ? 'When a character is selected, it joins the context for the next prediction; a newline ends the reply.'
        : ended
          ? 'The selected newline ends the reply; the previous characters remain as its output.'
          : 'The selected character joins the context for the next prediction.';
      const selectedStep = character === null
        ? 'No token has been selected yet; “Most likely” is argmax(p), not an emitted token.'
        : `The recorded step selected “${character}” from this probability distribution.`;
      const rule = strategy === 'greedy'
        ? 'This turn uses greedy decoding, which chooses argmax(p), the row with the largest probability.'
        : 'This turn uses seeded sampling, which draws from all 34 probabilities; its choice can differ from argmax(p). The saved seed advances through the generated sequence.';
      return Object.freeze({
        beginner: `${currentChoice} Greedy decoding takes the row with the largest probability. Seeded sampling draws from all the probabilities, so it can choose a less-likely character; the method line shows the strategy, saved seed, and temperature. The method line and prediction belong to this selected turn, even if the active model changes. ${result} Controls below prepare a replay and do not rewrite this result.`,
        advanced: `${selectedStep} ${rule} On an earlier step, this readout uses the saved model, context, and decoding settings for this inspected prediction, even after the active model changes. The method line records strategy, seed, and temperature; controls below only set up another replay. ${result}`,
      });
    },
  }),
  dimensionNumber: (number: number) => `Dimension ${number}`,
  finalNormalizedValue: (number: number) => `Final normalized value for dimension ${number}`,
  probabilities: 'Next-character probabilities',
  selection: 'Next-character selection',
  logitValue: 'Logit',
  softmaxExplanation: 'For this step, divide each logit by its recorded temperature, subtract the largest scaled logit before exponentiation, then divide each shifted exponential by their sum.',
  temperatureUsed: 'Temperature used for this step',
  maximumScaledLogit: 'Maximum scaled logit',
  normalizationSum: 'Sum of shifted exponentials',
  character: 'Character',
  rawLogit: 'Raw logit',
  scaledLogit: 'Scaled logit',
  shiftedExponential: 'Shifted exponential',
  probability: 'Probability',
  rawLogitFor: (tokenId: number) => `Raw logit for token ID ${tokenId}`,
  scaledLogitFor: (tokenId: number) => `Scaled logit for token ID ${tokenId}`,
  shiftedExponentialFor: (tokenId: number) => `Shifted exponential for token ID ${tokenId}`,
  probabilityFor: (tokenId: number) => `Probability for token ID ${tokenId}`,
  tokenId: (tokenId: number) => `token ID ${tokenId}`,
  tokenIdLabel: (tokenId: number) => `Token ID ${tokenId}`,
  valueForToken: (valueName: string, tokenId: number) => `${valueName} for token ID ${tokenId}`,
  spaceCharacter: 'space',
  newlineCharacter: 'newline',
  selectPosition: (position: number, character: string) => `Select token position ${position}, ${character}`,
  selectedToken: (character: string, tokenId: number, position: number) =>
    `Selected: ${character} · token ID ${tokenId} · position ${position}`,
  position: (position: number) => `Position ${position}`,
  chosenCharacter: 'Generated next character',
  notYetChosen: 'No character has been emitted from this context yet.',
  mostLikely: 'Most likely next character',
  methodUsed: (strategy: string, seed: number, temperature: number) =>
    `${strategy === 'sample' ? 'Seeded sampling' : 'Greedy decoding'} · seed ${seed} · temperature ${temperature}`,
  decodingStrategy: 'Decoding strategy',
  greedy: 'Greedy',
  seededSampling: 'Seeded sampling',
  temperature: 'Temperature',
  samplingSeed: 'Sampling seed',
  replayWithSettings: 'Replay with these settings',
  embeddingHeatmap: 'Embedding heatmap',
  heatmapColorScale: 'Heatmap color scale',
  heatmapHelp: 'Select a cell with a pointer or arrow keys. The equation below compares both input rows with their sum for the same dimension.',
  negative: 'negative',
  zero: 'zero',
  positive: 'positive',
  dimensions: 'dimensions',
  selectedValue: 'Selected value',
  embeddingRows: Object.freeze(['Token vector', 'Position vector', 'Added vectors']),
});

export const layerInspectorCopy = Object.freeze({
  region: 'Layer computation inspector',
  computationStep: 'Layer computation step',
  valueHeatmap: 'Layer value heatmap',
  attentionHead: 'Attention head',
  queryPosition: 'Query position',
  keyPosition: 'Key position',
  heatmapHelp: 'Select a cell with a pointer, or focus the heatmap and use the arrow keys.',
  arithmeticTitle: 'Selected query · key arithmetic',
  arithmeticHelp: 'The trace records these four products, their sum, the scaled score, the causal mask, and the attention probability.',
  componentList: 'Query key component products',
  component: (number: number) => `Component ${number}`,
  head: (number: number) => `Head ${number}`,
  queryComponent: (number: number) => `Query component ${number}`,
  keyComponent: (number: number) => `Key component ${number}`,
  productComponent: (number: number) => `Product component ${number}`,
  rawSum: 'Raw sum',
  rawSumExplanation: 'Add the four query-key products before scaling.',
  scale: 'Scale by head width',
  scaleExplanation: (width: number, root: number) => `Divide the raw sum by √${width} = ${root}.`,
  scaleExpression: (width: number, factor: string) => `1 / √${width} = ${factor}`,
  causalMask: 'Causal mask',
  causalMaskExplanation: 'Keys at or before the query are allowed; later keys are hidden.',
  allowedPosition: 'Allowed',
  maskedPosition: 'Masked (future position)',
  attentionWeight: 'Attention weight',
  attentionWeightExplanation: 'After masking, softmax assigns this key its attention weight.',
  matrixAxes: Object.freeze({
    contextPosition: 'Context position',
    dimension: 'Dimension',
    queryDimension: 'Query dimension',
    keyDimension: 'Key dimension',
    valueDimension: 'Value dimension',
    keyPosition: 'Key position',
    headComponent: 'Head component',
    queryPosition: 'Query position',
    headOutputDimension: 'Head output dimension',
    feedForwardUnit: 'Feed-forward unit',
  }),
  stages: Object.freeze([
    {
      id: 'normalized-attention',
      label: 'Attention normalization',
      explanation: 'Layer normalization prepares each position before the query, key, and value projections.',
    },
    {
      id: 'query',
      label: 'Queries',
      explanation: 'The query projection creates four width-4 query vectors, one for each attention head.',
    },
    {
      id: 'key',
      label: 'Keys',
      explanation: 'The key projection creates the vectors each query compares with to score context positions.',
    },
    {
      id: 'value',
      label: 'Values',
      explanation: 'The value projection creates the information each attention head can mix across allowed positions.',
    },
    {
      id: 'query-key-products',
      label: 'Query · key products',
      explanation: 'For the selected query and head, each row shows the four component products against one candidate key.',
    },
    {
      id: 'raw-scores',
      label: 'Raw Q · K sums',
      explanation: 'Each raw score is the sum of its four query-key component products, before scaling.',
    },
    {
      id: 'scaled-scores',
      label: 'Scaled scores before masking',
      explanation: 'The model divides each raw score by √4 (2) before applying the causal mask.',
    },
    {
      id: 'masked-scores',
      label: 'Causal mask',
      explanation: 'Future keys are set to negative infinity. Softmax then gives those masked positions zero weight.',
    },
    {
      id: 'attention-weights',
      label: 'Attention weights',
      explanation: 'Softmax turns the allowed scaled scores into weights that sum to one for this query and head.',
    },
    {
      id: 'attended-heads',
      label: 'Attended heads',
      explanation: 'Each head uses its attention weights to form a weighted sum of the allowed value vectors.',
    },
    {
      id: 'attention-projection',
      label: 'Attention projection',
      explanation: 'The model concatenates the four attended heads and projects them back to the model width.',
    },
    {
      id: 'attention-residual',
      label: 'Attention residual',
      explanation: 'The attention projection is added to the representation that entered this transformer block.',
    },
    {
      id: 'normalized-mlp',
      label: 'Feed-forward normalization',
      explanation: 'A second layer normalization prepares the post-attention residual for the feed-forward network.',
    },
    {
      id: 'mlp-pre-activation',
      label: 'Feed-forward before ReLU',
      explanation: 'The first feed-forward projection expands the normalized representation to 64 values.',
    },
    {
      id: 'mlp-activation',
      label: 'Feed-forward after ReLU',
      explanation: 'ReLU keeps positive feed-forward values and changes negative values to zero.',
    },
    {
      id: 'mlp-projection',
      label: 'Feed-forward projection',
      explanation: 'The second feed-forward projection maps the 64 activated values back to the model width.',
    },
    {
      id: 'layer-output',
      label: 'Layer output',
      explanation: 'The feed-forward projection is added to the attention residual to produce this block output.',
    },
  ] as const),
});
