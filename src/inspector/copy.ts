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

export interface ExplanationByLevel {
  beginner: string;
  advanced: string;
}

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
  blockIntroduction: (layer: 1 | 2, level: 'beginner' | 'advanced') => {
    if (level === 'beginner') {
      return layer === 1
        ? 'Layer 1 receives each character’s learned token vector added to its learned position vector. A transformer block is one round of processing. Attention compares context positions, then mixes their information; this block has four heads, separate learned views that each do this with their own numbers. The selected step’s axis labels identify its heatmap rows and columns.'
        : 'Layer 2 receives the 16-number outputs of Layer 1 at each context position. It processes those updated representations again, so the second block can build on patterns the first block found. Its attention uses four heads, separate learned views that compare and mix context positions. Axis labels vary by operation and identify the heatmap’s rows and columns.';
    }
    return layer === 1
      ? 'Block 1 input is the context-length × 16 embedding matrix: each row is the token embedding plus its position embedding. The block produces another context-length × 16 matrix. Its attention sublayer reads these incoming rows; the residual path later adds the attention result back to them.'
      : 'Block 2 input is Layer 1’s context-length × 16 output matrix, not a fresh token lookup. It applies the same attention operations to those updated rows; its output becomes the input to the final normalization and next-character projection.';
  },
  selectedHeatmapCell: (label: string, value: string) =>
    `The highlighted heatmap cell is ${label} = ${value}.`,
  attentionArithmetic: Object.freeze({
    componentProducts: (
      head: number,
      query: number,
      key: number,
      products: string,
      raw: string,
      scaled: string,
      allowed: boolean,
      weight: string,
    ) => Object.freeze({
      beginner: `Head ${head} is one of four separate attention views. Query position ${query} compares its four query numbers with the four key numbers at position ${key}: ${products}. Their products add to raw score ${raw}; dividing by √4 = 2 gives scaled score ${scaled}. ${allowed ? `This key is allowed, so the score reaches softmax and gets attention weight ${weight}.` : `This key is in the future, so the mask changes its score to −∞ and softmax gives it weight ${weight}.`}`,
      advanced: `For head ${head}, query i=${query} and key j=${key}, the component products q[h,i,c] × k[h,j,c] are ${products}; Σ₍c=1…4₎ equals raw score ${raw}. S_scaled[h,i,j] = S_raw/√dₖ = ${raw}/√4 = ${scaled}. ${allowed ? `Since j≤i, the mask preserves ${scaled}; softmax assigns weight ${weight}.` : `Since j>i, the mask sets this score to −∞ before softmax; this key's probability is ${weight}.`}`,
    }),
    rawScore: (head: number, query: number, key: number, products: string, raw: string) => Object.freeze({
      beginner: `For head ${head}, query position ${query} compares with key position ${key}. Add its four displayed products (${products}) to get raw score ${raw}, a measure of how strongly those two vectors match before scaling. The next step divides it by 2.`,
      advanced: `For head ${head}, query i=${query}, and key j=${key}, S_raw[h,i,j] = Σ₍c=1…4₎ q[h,i,c]k[h,j,c]. The displayed products (${products}) sum to ${raw}; the next operation divides by √4.`,
    }),
    scaledScore: (head: number, query: number, key: number, raw: string, scaled: string) => Object.freeze({
      beginner: `For head ${head}, query position ${query} and key position ${key}, divide raw score ${raw} by 2 (the square root of the four numbers in a head) to get scaled score ${scaled}. The causal mask next hides any key position later than the query.`,
      advanced: `For head ${head}, query i=${query}, and key j=${key}, S_scaled[h,i,j] = S_raw[h,i,j]/√dₖ = ${raw}/√4 = ${scaled}. The causal mask next sets future keys to −∞ before softmax.`,
    }),
    maskedScore: (
      head: number,
      query: number,
      key: number,
      scaled: string,
      allowed: boolean,
      finalScore: string,
      weight: string,
    ) => Object.freeze({
      beginner: allowed
        ? `For head ${head}, query position ${query} can use key position ${key}, because that character is not later. Its scaled score ${scaled} stays. Softmax—a step that turns scores into shares adding to one—gives it attention weight ${weight}. The future stays hidden so the answer cannot leak into its own input.`
        : `For head ${head}, query position ${query} cannot use future key position ${key}. Its scaled score ${scaled} becomes ${finalScore}, so softmax gives it attention weight ${weight}, or zero. During training, the model's practice on example text, looking ahead would give away the next character it is supposed to predict.`,
      advanced: allowed
        ? `For head ${head}, query i=${query} can attend to key j=${key}, because j≤i. The mask preserves S_scaled=${scaled}; softmax assigns this key weight ${weight}. Future characters remain hidden to prevent target leakage during next-character training.`
        : `For head ${head}, query i=${query} cannot attend to future key j=${key}, where j>i. The causal mask changes S_scaled=${scaled} to S_masked=${finalScore} before softmax, so a[h,i,j]=${weight}. A later target character would leak into the model's input during next-character training.`,
    }),
    attentionWeight: (
      head: number,
      query: number,
      key: number,
      score: string,
      allowed: boolean,
      weight: string,
    ) => Object.freeze({
      beginner: `For head ${head}, softmax turns all this query's allowed scaled scores into shares of attention. Key position ${key} has masked score ${score}${allowed ? '' : ' (negative infinity because it is in the future)'} and receives weight ${weight}. The shares add to one; each multiplies a value vector to make this head's output.`,
      advanced: `For head ${head} and query i=${query}, softmax normalizes the masked key-position score row. Key j=${key} has S_masked=${score}${allowed ? '' : ' (−∞ because j>i)'} and a[h,i,j]=${weight}. The row weights sum to one and multiply v[h,j] in the attended-head sum.`,
    }),
  }),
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
      explanation: Object.freeze({
        beginner: 'Each row is one position’s 16-number representation as it enters this block. Layer normalization adjusts the numbers within that row using its average and spread, then learned scale and offset, so attention can compare positions on a steadier scale. The result feeds the query, key, and value projections.',
        advanced: 'For each context-position row x ∈ R^16, layer normalization computes its mean μ and variance σ², then applies (x − μ) / √(σ² + 10⁻⁵) elementwise, followed by learned scale γ and bias β. The context-position × feature matrix feeds W_Q, W_K, and W_V.',
      }),
    },
    {
      id: 'query',
      label: 'Queries',
      explanation: Object.freeze({
        beginner: 'A query is the question a position asks of the context; a key is a learned description of what a candidate position can offer. The model uses four heads—separate attention views that each learn to compare positions—with four query numbers per head. In this heatmap, each row is a position and the 16 columns contain its four head vectors. Each query is compared with keys to score possible context positions.',
        advanced: 'For each normalized row xᵢ ∈ R^16, the learned affine projection qᵢ = W_Qxᵢ + b_Q produces 16 components, split into four contiguous heads of width four. Heatmap rows are positions and columns are query components; q[h,i,c] is dotted with keys for candidate positions.',
      }),
    },
    {
      id: 'key',
      label: 'Keys',
      explanation: Object.freeze({
        beginner: 'A query is a position’s question about the context; a key is each context position’s learned description of what it can offer. The normalized 16-number row is projected into four attention heads, with four key numbers per head. A query compares its four numbers with a candidate key’s four numbers; matching patterns get a larger score before the future-position mask is applied.',
        advanced: 'The key projection kⱼ = W_Kxⱼ + b_K maps each normalized 16-feature row to four width-4 key vectors. For head h, query i scores candidate key j with the dot product Σ₍c=1…4₎ q[h,i,c]k[h,j,c]. The selected head and query/key positions are controlled below.',
      }),
    },
    {
      id: 'value',
      label: 'Values',
      explanation: Object.freeze({
        beginner: 'A value is the information a context position can contribute. Attention gives each allowed position a weight, or share of focus; later, each of four heads—separate attention views—multiplies the values by those weights and adds the results. The normalized row becomes four value vectors of four numbers each, and a future position with weight zero contributes nothing.',
        advanced: 'The value projection vⱼ = W_Vxⱼ + b_V maps each normalized 16-feature row to four width-4 value vectors. For head h and query i, the attention row weights v[h,j] across keys j; the resulting weighted sum is the head output passed to the attention projection.',
      }),
    },
    {
      id: 'query-key-products',
      label: 'Query · key products',
      explanation: Object.freeze({
        beginner: 'A head is one of four separate attention views. A query is the question at one position; a key is the learned description for a candidate position. For the selected head and query, the model multiplies matching numbers in its query and each candidate key. The heatmap rows are key positions and its four columns are the component products. The four products for the key selected below add to a raw score; the displayed arithmetic follows that sum through scaling and the mask.',
        advanced: 'For selected head h and query i, each key row j displays the four products p[h,i,j,c] = q[h,i,c] × k[h,j,c]. Columns are components c=1…4. The selected key’s products sum to its raw dot product, then divide by √4 before masking; the controls and arithmetic below identify h, i, and j.',
      }),
    },
    {
      id: 'raw-scores',
      label: 'Raw Q · K sums',
      explanation: Object.freeze({
        beginner: 'A query is the question at one position, and a key describes a candidate context position. For each query and head—a separate attention view—the model adds four matching query–key products to get a raw score, a number measuring how well their vectors match. The heatmap rows are query positions and columns are key positions. These unscaled scores feed the division by √4, then the future-position mask.',
        advanced: 'For every head h and pair (i,j), the raw score S[h,i,j] = Σ₍c=1…4₎ q[h,i,c]k[h,j,c] is the sum of the four component products. The heatmap axes are query position × key position. Each score is divided by √dₖ = √4 before the causal mask.',
      }),
    },
    {
      id: 'scaled-scores',
      label: 'Scaled scores before masking',
      explanation: Object.freeze({
        beginner: 'A query is the question at one position, and a key describes a candidate context position. Their raw score measures how well their vectors match. The model divides each score by √4, which is 2 for the four numbers in one head. Scaling keeps these dot products from growing too large for softmax as a head gets wider. The heatmap pairs each query row with each key column. Next, the causal mask hides positions later than the query.',
        advanced: 'The scaled score is S_scaled[h,i,j] = S_raw[h,i,j] / √dₖ. This model has dₖ=4, so it divides each raw dot product by 2, retaining the query-position × key-position axes. The causal mask is applied to the scaled scores before softmax.',
      }),
    },
    {
      id: 'masked-scores',
      label: 'Causal mask',
      explanation: Object.freeze({
        beginner: 'A query is the character position being processed; a key is one possible context position. The causal mask lets a query use keys at its position or earlier and hides every later one. During training, the model practices on example text, and a later character could give away the character it is trying to predict. The selected future score becomes negative infinity, so softmax—the step that turns scores into shares adding to one—gives it zero attention weight.',
        advanced: 'After scaling, the causal mask sets S_masked[h,i,j] to −∞ whenever j>i; otherwise it preserves S_scaled[h,i,j]. Softmax across each query row therefore assigns a future key exactly zero probability. This prevents target leakage in next-character training; the selected head, query, key, masked score, and weight are shown below.',
      }),
    },
    {
      id: 'attention-weights',
      label: 'Attention weights',
      explanation: Object.freeze({
        beginner: 'A query is one position’s question about the context; keys are the positions it may consider. Softmax is the step that turns scores into shares adding to one. It gives that query attention weights, or shares of focus, from the scaled scores that survived the mask. The heatmap rows are queries and columns are keys; each row’s weights sum to one. A future key has zero weight. These weights multiply value vectors and feed a head, one of the block’s separate attention views.',
        advanced: 'For each head h and query i, a[h,i,:] = softmax(S_masked[h,i,:]) normalizes across key positions. The weights on each query row sum to one; a future key at j>i is zero because its masked score is −∞. Each a[h,i,j] weights v[h,j] in the attended-head sum.',
      }),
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

export type LayerStage = (typeof layerInspectorCopy.stages)[number];
