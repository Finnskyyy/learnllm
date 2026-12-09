export interface AttentionSelection {
  head: number;
  query: number;
  key: number;
}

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
  inputStationExamples: Object.freeze({
    text: (message: string, normalizedMessage: string, discardedCharacters: readonly string[]) => {
      const excerpt = (value: string) => {
        const characters = Array.from(value);
        const visible = characters.slice(0, 40).join('').replace(/[\r\n]/g, '↵');
        return `“${visible}${characters.length > 40 ? '…' : ''}”`;
      };
      const discarded = discardedCharacters.length > 0
        ? ` “${discardedCharacters[0]}”${discardedCharacters.length > 1 ? ` is one of ${discardedCharacters.length} unsupported characters` : ' has no ID in this model’s vocabulary'}, so it is dropped.`
        : ' Every character in this message has an ID in this model’s vocabulary.';
      return `Your message ${excerpt(message)} is lowercased to ${excerpt(normalizedMessage)}.${discarded} The context strip above shows the supported pieces used for this prediction, in order; it contains at most the latest 64 pieces.`;
    },
    tokens: (normalizedMessage: string, repeatedPieces: string, discardedCharacters: readonly string[]) => {
      const discarded = discardedCharacters.length > 0
        ? ` “${discardedCharacters[0]}”${discardedCharacters.length > 1 ? ` is one of ${discardedCharacters.length} unsupported characters` : ' has no vocabulary ID'} and is absent.`
        : '';
      const characters = Array.from(normalizedMessage);
      const excerpt = `“${characters.slice(0, 40).join('').replace(/[\r\n]/g, '↵')}${characters.length > 40 ? '…' : ''}”`;
      return `After lowercasing, the message reads ${excerpt}. Each chip below is one supported character and its vocabulary ID.${discarded} ${repeatedPieces} The context strip above shows the IDs this prediction reads, in order.`;
    },
    tokenIds: (repeatedPieces: string) =>
      `The code under each piece is its vocabulary ID: it names the character type, not its place. The number beside it is the piece’s position in the full formatted turn, counted from 1. ${repeatedPieces} The context strip above shows the IDs this prediction reads, in order, and uses at most the latest 64 pieces.`,
    embeddings: (character: string, tokenId: number, position: number, otherPositions: readonly number[]) => {
      const otherOccurrences = otherPositions.length > 0
        ? ` The same “${character}” also appears at context ${otherPositions.map((other) => `position ${other}`).join(' and ')}; it selects this same learned token row.`
        : ` If “${character}” appears elsewhere, its ID ${tokenId} selects this same learned token row there too.`;
      return `The selected character is “${character}” at context position ${position} (piece ${position + 1} in the strip). Token ID ${tokenId} selects its learned token row.${otherOccurrences} Position ${position} selects its own learned position row. The equation below adds the token and position values in each dimension; the result is the input to layer 1.`;
    },
  }),
  embeddingColumnEquation: (dimension: number, tokenValue: string, positionValue: string, addedValue: string) =>
    `Dimension ${dimension}: Token vector ${tokenValue} + Position vector ${positionValue} = Added vectors ${addedValue}`,
  logits: 'Next-character logits',
  finalNormalized: 'Final layer-normalized hidden vector',
  finalContextPosition: (position: number) => `Final context position ${position}`,
  finalNormalizedExplanation: 'The learned output projection applies its weights to this vector, then adds a learned bias to produce each logit.',
  outputStationExplanations: Object.freeze({
    logits: Object.freeze({
      beginner: 'The Logits station’s Final layer-normalized hidden vector readout is an ordered list of 16 numbers from the last context position. Final normalization centers and rescales that list using its average and spread, then applies learned multipliers and offsets before the output layer uses it. For each of 34 characters, the output projection pairs the list with a row of learned weights (numbers adjusted during training), multiplies matching entries, adds the products, then adds a learned bias (an extra learned offset). The result is a logit, a score before probabilities. The Next-character logits list pairs each score with a character and its token ID, the character’s place in the vocabulary. These scores feed into Probabilities for the selected turn and its saved model.',
      advanced: 'At the final context position, the final layer-normalized hidden vector h has 16 components. The output projection uses W_out with 34 rows and 16 columns, plus a 34-value bias b. For token ID k, z[k] = sum over j=1..16 of W_out[k,j] * h[j] + b[k]. The Final layer-normalized hidden vector readout gives h; the Next-character logits list gives each token ID k its raw logit z[k]. Logits are unnormalized scores, not probabilities; this selected turn’s scores feed into temperature-scaled softmax.',
    }),
    probabilities: Object.freeze({
      beginner: 'Probabilities turn the 34 scores on Logits into chances for the next character. The temperature saved with this turn controls how strongly score gaps matter: a lower temperature makes the most favored candidates stand out more, while a higher one makes chances more even. To keep the arithmetic manageable, the model divides each score by temperature, subtracts the same largest scaled score, then applies the exponential function, a curve that turns a score into a positive amount and makes larger scores grow faster. Dividing each amount by the displayed sum gives a probability from 0 to 1. Follow one character across its Logits score, scaled score, positive amount, and chance; the readouts for temperature, maximum, and sum show the values used. All 34 chances add to 1 and feed the selection step.',
      advanced: 'For each of 34 token IDs k, let z[k] be its raw logit and T the temperature recorded for the inspected turn. Set m = max_j(z[j] / T), e[k] = exp(z[k] / T - m), S = sum of all 34 e values, and p[k] = exp(z[k] / T - m) / S = e[k] / S. Thus the raw-logit, scaled-logit, shifted-exponential, and probability columns in one row are the operands and result for that candidate; the summary gives T, m, and S. Dividing every logit by positive T adjusts distribution sharpness; subtracting shared m preserves probabilities while stabilizing exponentiation. The 34 p values sum to 1 and feed greedy decoding or seeded sampling in Selection.',
    }),
    selection: (
      strategy: 'greedy' | 'sample',
      character: string | null,
      ended: boolean,
    ) => {
      const currentChoice = character === null
        ? 'No character has been emitted yet. “Most likely” shows the highest-probability candidate, not an emitted choice.'
        : `The recorded prediction chose “${character}”; the Generated next character readout records that choice.`;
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
        ? 'What enters this round? A vector is an ordered list of numbers. Each context position starts with its learned token vector added to its learned position vector: 16 numbers describing its character and place. This transformer block is one round of work: four attention heads—separate views—gather information from earlier positions, then the block processes each position on its own. Its 16-number output goes to Layer 2.'
        : 'What enters the second round? Layer 2 receives the 16-number outputs of Layer 1 at each context position. This transformer block is another round of work: four attention heads—separate views—gather useful information from earlier positions, then the block processes each position on its own. Its updated rows go on to score the next character.';
    }
    return layer === 1
      ? 'Block 1 input is the context-length × 16 embedding matrix: each row is the token embedding plus its position embedding. The block produces another context-length × 16 matrix. Its attention sublayer reads these incoming rows; the residual path later adds the attention result back to them.'
      : 'Block 2 input is Layer 1’s context-length × 16 output matrix, not a fresh token lookup. It applies the same attention operations to those updated rows; its output becomes the input to the final normalization and next-character projection.';
  },
  layerOutputDestination: (layer: 1 | 2, level: 'beginner' | 'advanced') => {
    if (layer === 1) {
      return level === 'beginner'
        ? 'This block sends its updated 16-number row at every context position into Layer 2, where attention and the feed-forward network process it again.'
        : 'Layer 1 emits a context-position × 16 matrix that is the input hidden state for Layer 2.';
    }
    return level === 'beginner'
      ? 'This is the last block. Its updated rows go to final normalization, then the output projection turns the last position into scores for the next character.'
      : 'Layer 2 emits the context-position × 16 hidden matrix. Final layer normalization and the output projection then produce next-character logits from the last context position.';
  },
  stageQuestions: Object.freeze({
    'attention-projection': 'How does attention turn the information it gathered into an update?',
    'attention-residual': 'How does the block keep what it already knew while adding attention’s update?',
    'normalized-mlp': 'How does this position get ready for its next calculation?',
    'mlp-pre-activation': 'How does the feed-forward part expand this position’s information?',
    'mlp-activation': 'Which of these learned signals should continue?',
    'mlp-projection': 'How does the wider calculation fit back into the block?',
    'layer-output': 'How does the block combine the two results for this position?',
  }) as Partial<Record<string, string>>,
  stageExamples: Object.freeze({
    attentionProjection: (position: number, dimension: number, gatheredValues: string, value: string) =>
      `At context position ${position}, the four attention heads provide 16 gathered numbers; the first four are ${gatheredValues}. The learned projection combines them into Dimension ${dimension} = ${value}. This update is added to the block input next.`,
    normalizedMlp: (position: number, dimension: number, before: string, after: string) =>
      `At context position ${position}, Dimension ${dimension} changes from ${before} in the attention residual to ${after} after normalization. This normalized row enters the feed-forward calculation.`,
    mlpPreActivation: (position: number, unit: number, inputs: string, value: string) =>
      `At context position ${position}, the normalized input starts ${inputs}. The learned expansion makes Feed-forward unit ${unit} equal ${value}; ReLU checks this value next.`,
    mlpActivation: (position: number, unit: number, before: string, after: string) =>
      `At context position ${position}, Feed-forward unit ${unit} changes from ${before} to ${after}: max(0, ${before}) = ${after}. The gated row goes to the projection.`,
    mlpProjection: (position: number, dimension: number, inputs: string, value: string) =>
      `At context position ${position}, the activated input starts ${inputs}. The learned projection combines its 64 numbers into Dimension ${dimension} = ${value}; this update is added to the attention residual next.`,
  }),
  residualOperands: (
    kind: 'attention' | 'feed-forward',
    position: number,
    dimension: number,
    left: string,
    right: string,
    result: string,
  ): ExplanationByLevel => kind === 'attention'
    ? Object.freeze({
      beginner: `At context position ${position}, dimension ${dimension}, the skip connection adds the block input ${left} to the attention projection ${right}, giving attention residual ${result}.`,
      advanced: `At position i=${position}, feature j=${dimension}, attentionResidual[i,j] = blockInput[i,j] (${left}) + attentionProjection[i,j] (${right}) = ${result}.`,
    })
    : Object.freeze({
      beginner: `At context position ${position}, dimension ${dimension}, the second skip connection adds the attention residual ${left} to the feed-forward projection ${right}, giving the block output ${result}.`,
      advanced: `At position i=${position}, feature j=${dimension}, output[i,j] = attentionResidual[i,j] (${left}) + mlpProjection[i,j] (${right}) = ${result}.`,
    }),
  selectedHeatmapCell: (label: string, value: string) =>
    `The highlighted heatmap cell is ${label} = ${value}.`,
  attentionArithmetic: Object.freeze({
    componentProducts: (
      selection: AttentionSelection,
      products: string,
      raw: string,
      scaled: string,
      allowed: boolean,
      weight: string,
    ) => {
      const { head, query, key } = selection;
      return Object.freeze({
        beginner: `Head ${head + 1} is one of four separate attention views. Query position ${query + 1} compares its four query numbers with the four key numbers at position ${key + 1}: ${products}. Their products add to raw score ${raw}; dividing by √4 = 2 gives scaled score ${scaled}. ${allowed ? `This key is allowed, so the score reaches softmax and gets attention weight ${weight}.` : `This key is in the future, so the mask changes its score to −∞ and softmax gives it weight ${weight}.`}`,
        advanced: `For head ${head + 1}, query i=${query + 1} and key j=${key + 1}, the component products q[h,i,c] × k[h,j,c] are ${products}; Σ₍c=1…4₎ equals raw score ${raw}. S_scaled[h,i,j] = S_raw/√dₖ = ${raw}/√4 = ${scaled}. ${allowed ? `Since j≤i, the mask preserves ${scaled}; softmax assigns weight ${weight}.` : `Since j>i, the mask sets this score to −∞ before softmax; this key's probability is ${weight}.`}`,
      });
    },
    rawScore: (selection: AttentionSelection, products: string, raw: string) => {
      const { head, query, key } = selection;
      return Object.freeze({
        beginner: `For head ${head + 1}, query position ${query + 1} compares with key position ${key + 1}. Add its four displayed products (${products}) to get raw score ${raw}, a measure of how strongly those two vectors match before scaling. The next step divides it by 2.`,
        advanced: `For head ${head + 1}, query i=${query + 1}, and key j=${key + 1}, S_raw[h,i,j] = Σ₍c=1…4₎ q[h,i,c]k[h,j,c]. The displayed products (${products}) sum to ${raw}; the next operation divides by √4.`,
      });
    },
    scaledScore: (selection: AttentionSelection, raw: string, scaled: string) => {
      const { head, query, key } = selection;
      return Object.freeze({
        beginner: `For head ${head + 1}, query position ${query + 1} and key position ${key + 1}, divide raw score ${raw} by 2 (the square root of the four numbers in a head) to get scaled score ${scaled}. The causal mask next hides any key position later than the query.`,
        advanced: `For head ${head + 1}, query i=${query + 1}, and key j=${key + 1}, S_scaled[h,i,j] = S_raw[h,i,j]/√dₖ = ${raw}/√4 = ${scaled}. The causal mask next sets future keys to −∞ before softmax.`,
      });
    },
    maskedScore: (
      selection: AttentionSelection,
      scaled: string,
      allowed: boolean,
      finalScore: string,
      weight: string,
    ) => {
      const { head, query, key } = selection;
      return Object.freeze({
        beginner: allowed
          ? `For head ${head + 1}, query position ${query + 1} can use key position ${key + 1}, because that character is not later. Its scaled score ${scaled} stays. Softmax—a step that turns scores into shares adding to one—gives it attention weight ${weight}. The future stays hidden so the answer cannot leak into its own input.`
          : `For head ${head + 1}, query position ${query + 1} cannot use future key position ${key + 1}. Its scaled score ${scaled} becomes ${finalScore}, so softmax gives it attention weight ${weight}, or zero. During training, the model's practice on example text, looking ahead would give away the next character it is supposed to predict.`,
        advanced: allowed
          ? `For head ${head + 1}, query i=${query + 1} can attend to key j=${key + 1}, because j≤i. The mask preserves S_scaled=${scaled}; softmax assigns this key weight ${weight}. Future characters remain hidden to prevent target leakage during next-character training.`
          : `For head ${head + 1}, query i=${query + 1} cannot attend to future key j=${key + 1}, where j>i. The causal mask changes S_scaled=${scaled} to S_masked=${finalScore} before softmax, so a[h,i,j]=${weight}. A later target character would leak into the model's input during next-character training.`,
      });
    },
    attentionWeight: (
      selection: AttentionSelection,
      score: string,
      allowed: boolean,
      weight: string,
    ) => {
      const { head, query, key } = selection;
      return Object.freeze({
        beginner: `For head ${head + 1}, softmax turns all this query's allowed scaled scores into shares of attention. Key position ${key + 1} has masked score ${score}${allowed ? '' : ' (negative infinity because it is in the future)'} and receives weight ${weight}. The shares add to one; each multiplies a value vector to make this head's output.`,
        advanced: `For head ${head + 1} and query i=${query + 1}, softmax normalizes the masked key-position score row. Key j=${key + 1} has S_masked=${score}${allowed ? '' : ' (−∞ because j>i)'} and a[h,i,j]=${weight}. The row weights sum to one and multiply v[h,j] in the attended-head sum.`,
      });
    },
  }),
  attentionStageExamples: Object.freeze({
    normalization: (label: string, input: string, output: string): ExplanationByLevel => Object.freeze({
      beginner: `Why adjust these numbers first? At ${label}, the input is ${input} and the value after normalization is ${output}. Layer normalization adjusts all 16 numbers in the row using their average and spread, then a learned scale and offset (numbers adjusted during training). The steadier row gives the queries, keys, and values their input.`,
      advanced: `At ${label}, normalization maps ${input} to ${output}. For the full row, layer normalization subtracts the mean, divides by the square root of variance plus 10⁻⁵, then applies learned scale and bias before the query, key, and value projections.`,
    }),
    query: (label: string, head: number, component: number, value: string): ExplanationByLevel => Object.freeze({
      beginner: `What is this position asking? At ${label}, head ${head}, component ${component} has query value ${value}. A query is a position’s question about which earlier positions may help; its four numbers are compared with each position’s key to make scores.`,
      advanced: `At ${label}, q[head ${head}, component ${component}] = ${value}. The four query components for this head are dotted with each candidate key to produce the position scores.`,
    }),
    key: (label: string, head: number, component: number, value: string): ExplanationByLevel => Object.freeze({
      beginner: `What can this position offer? At ${label}, head ${head}, component ${component} has key value ${value}. A key is four numbers that describe a position for comparison; the query compares its own four numbers with this key to score how useful the position may be.`,
      advanced: `At ${label}, k[head ${head}, component ${component}] = ${value}. Each query is compared with this position’s four key components to produce its attention score.`,
    }),
    value: (label: string, head: number, component: number, value: string): ExplanationByLevel => Object.freeze({
      beginner: `What information can this position contribute? At ${label}, head ${head}, component ${component} has value ${value}. A value is the information a position can pass along. Its attention weight—a share of focus—multiplies this number; a zero weight contributes nothing.`,
      advanced: `At ${label}, v[head ${head}, component ${component}] = ${value}. The attention weight for this key position multiplies this value component; the weighted values are summed into the attended head.`,
    }),
    attendedHead: (
      label: string,
      head: number,
      component: number,
      keyPosition: number,
      weight: string,
      value: string,
      contribution: string,
      attended: string,
      allowed: boolean,
    ): ExplanationByLevel => Object.freeze({
      beginner: `What did this head gather? At ${label}, head ${head}, component ${component} totals ${attended}. Position ${keyPosition} ${allowed ? 'adds' : 'is later, so adds nothing to'} one part: attention weight ${weight} × value ${value} = ${contribution}. The head adds contributions from the current and earlier positions; the four heads’ results are joined next.`,
      advanced: `At ${label}, z[head ${head}, component ${component}] = ${attended}. Key position j=${keyPosition} contributes a[h,i,j] × v[h,j,c] = ${weight} × ${value} = ${contribution}${allowed ? '' : ' (future position masked to zero)'}; summing the current and earlier keys gives this attended component. The four head outputs are concatenated next.`,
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
        beginner: 'Why prepare each row before comparing positions? This step adjusts its 16 numbers using the row’s average and spread, then a learned scale and offset (numbers adjusted during training). This is layer normalization; it gives the query, key, and value steps a steadier starting point.',
        advanced: 'For each context-position row x ∈ R^16, layer normalization computes its mean μ and variance σ², then applies (x − μ) / √(σ² + 10⁻⁵) elementwise, followed by learned scale γ and bias β. The context-position × feature matrix feeds W_Q, W_K, and W_V.',
      }),
    },
    {
      id: 'query',
      label: 'Queries',
      explanation: Object.freeze({
        beginner: 'What is each position looking for? A query is its question about which earlier positions may help. This step gives each of four attention heads—separate views—four query numbers per position. The next step compares each query with the keys of possible positions.',
        advanced: 'For each normalized row xᵢ ∈ R^16, the learned affine projection qᵢ = W_Qxᵢ + b_Q produces 16 components, split into four contiguous heads of width four. Heatmap rows are positions and columns are query components; q[h,i,c] is dotted with keys for candidate positions.',
      }),
    },
    {
      id: 'key',
      label: 'Keys',
      explanation: Object.freeze({
        beginner: 'What can each position offer? A key is four numbers that describe it for comparison, for each attention head. The query compares its own four numbers with this key to make a score. A higher score gives that position more attention after the next steps. The future-position mask is applied afterward.',
        advanced: 'The key projection kⱼ = W_Kxⱼ + b_K maps each normalized 16-feature row to four width-4 key vectors. For head h, query i scores candidate key j with the dot product Σ₍c=1…4₎ q[h,i,c]k[h,j,c]. The selected head and query/key positions are controlled below.',
      }),
    },
    {
      id: 'value',
      label: 'Values',
      explanation: Object.freeze({
        beginner: 'What information should a position pass along? A value is the information it can contribute, with four numbers for each attention head. Later, the position’s attention weight—a share of focus—multiplies its value; a future position’s zero weight means it adds nothing.',
        advanced: 'The value projection vⱼ = W_Vxⱼ + b_V maps each normalized 16-feature row to four width-4 value vectors. For head h and query i, the attention row weights v[h,j] across keys j; the resulting weighted sum is the head output passed to the attention projection.',
      }),
    },
    {
      id: 'query-key-products',
      label: 'Query · key products',
      explanation: Object.freeze({
        beginner: 'How does the model compare two positions? For the selected head and query, multiply each of its four query numbers by the matching number in a candidate key. Add the four products to get a raw score, a measure of how well they match. The selected trace below follows those products into the score.',
        advanced: 'For selected head h and query i, each key row j displays the four products p[h,i,j,c] = q[h,i,c] × k[h,j,c]. Columns are components c=1…4. The selected key’s products sum to its raw dot product, then divide by √4 before masking; the controls and arithmetic below identify h, i, and j.',
      }),
    },
    {
      id: 'raw-scores',
      label: 'Raw Q · K sums',
      explanation: Object.freeze({
        beginner: 'How strong is each match before adjustment? Add the four query–key products to get a raw score for each pair of positions. A higher score means a stronger match. The next step divides these scores by 2, then hides future positions.',
        advanced: 'For every head h and pair (i,j), the raw score S[h,i,j] = Σ₍c=1…4₎ q[h,i,c]k[h,j,c] is the sum of the four component products. The heatmap axes are query position × key position. Each score is divided by √dₖ = √4 before the causal mask.',
      }),
    },
    {
      id: 'scaled-scores',
      label: 'Scaled scores before masking',
      explanation: Object.freeze({
        beginner: 'Why divide the scores? Each raw score is divided by √4 = 2 because a head has four numbers. Scaling keeps scores from growing just because each head uses more numbers. Then the causal mask hides positions later than the query.',
        advanced: 'The scaled score is S_scaled[h,i,j] = S_raw[h,i,j] / √dₖ. This model has dₖ=4, so it divides each raw dot product by 2, retaining the query-position × key-position axes. The causal mask is applied to the scaled scores before softmax.',
      }),
    },
    {
      id: 'masked-scores',
      label: 'Causal mask',
      explanation: Object.freeze({
        beginner: 'Can the model look at a later position? No. The causal mask lets a position use itself and earlier positions, then hides later ones. This prevents training from giving away the next character: a hidden score becomes negative infinity (below any ordinary score), so softmax (which turns scores into shares adding to one) gives it zero weight.',
        advanced: 'After scaling, the causal mask sets S_masked[h,i,j] to −∞ whenever j>i; otherwise it preserves S_scaled[h,i,j]. Softmax across each query row therefore assigns a future key exactly zero probability. This prevents target leakage in next-character training; the selected head, query, key, masked score, and weight are shown below.',
      }),
    },
    {
      id: 'attention-weights',
      label: 'Attention weights',
      explanation: Object.freeze({
        beginner: 'How much focus does each allowed position get? Softmax turns the scores that survived the mask into attention weights, or shares that add to one for each query. A future position gets zero. Each share multiplies that position’s value in the next step.',
        advanced: 'For each head h and query i, a[h,i,:] = softmax(S_masked[h,i,:]) normalizes across key positions. The weights on each query row sum to one; a future key at j>i is zero because its masked score is −∞. Each a[h,i,j] weights v[h,j] in the attended-head sum.',
      }),
    },
    {
      id: 'attended-heads',
      label: 'Attended heads',
      explanation: Object.freeze({
        beginner: 'What did a head gather? For each head, multiply every allowed position’s four-number value by its attention weight, then add those weighted values. This gives one four-number result per head and position. The four heads’ results are joined in the next step.',
        advanced: 'For head h and query position i, the attended output is z[h,i] = Σⱼ a[h,i,j]v[h,j]: a[h,i,j] is the softmax weight on key position j and v[h,j] is that position’s four-component value vector. The sum is across key positions. The heatmap rows are context positions and its 16 columns concatenate four width-4 head outputs. Concatenated rows feed the learned output projection W_Oz + b_O.',
      }),
    },
    {
      id: 'attention-projection',
      label: 'Attention projection',
      explanation: Object.freeze({
        beginner: 'The four attended heads are joined into one 16-number row for each context position. A learned projection makes weighted sums of those numbers and adds a learned offset, combining what the heads found into one representation. The heatmap has 16 output dimensions per position. This result is added to the representation that entered the block.',
        advanced: 'For each context-position row, concatenate the four attended head vectors into zᵢ ∈ R^16, then apply the learned affine projection yᵢ = W_Ozᵢ + b_O, where W_O is 16 × 16 and b_O has 16 values. Heatmap rows are positions and columns are output dimensions. This projected attention is added to the block input in the residual step.',
      }),
    },
    {
      id: 'attention-residual',
      label: 'Attention residual',
      explanation: Object.freeze({
        beginner: 'A residual, or skip connection, keeps the block’s incoming representation and adds the new information from attention. Each context-position row has 16 dimensions, and each output number combines the same position and dimension from both inputs. The selected-cell equation below shows both live values and their sum. That updated row goes to feed-forward normalization.',
        advanced: 'The attention residual is the element-wise sum rᵢ = xᵢ + W_Ozᵢ + b_O, where xᵢ is the block input row and W_Ozᵢ + b_O is its projected attention result. Both operands and r are context length × 16. The selected-cell equation below identifies the exact position, dimension, operands, and sum. r is input to the feed-forward layer normalization.',
      }),
    },
    {
      id: 'normalized-mlp',
      label: 'Feed-forward normalization',
      explanation: Object.freeze({
        beginner: 'The attention residual is the 16-number row after the attention result was added to the block input. A feed-forward network is another learned part of the block that processes each position’s numbers on their own. Layer normalization adjusts this row using its average and spread, then learned scale and offset, helping the network work with numbers on a steady scale. The rows still represent context positions and the columns are dimensions. These normalized numbers enter the feed-forward network.',
        advanced: 'For each attention-residual row rᵢ ∈ R^16, the second layer norm computes μᵢ and σᵢ², then applies (rᵢ−μᵢ)/√(σᵢ²+10⁻⁵) elementwise, followed by learned γ and β. The normalized context-position × 16 row nᵢ becomes input to the first feed-forward affine layer W₁nᵢ + b₁.',
      }),
    },
    {
      id: 'mlp-pre-activation',
      label: 'Feed-forward before ReLU',
      explanation: Object.freeze({
        beginner: 'The feed-forward network is a learned set of calculations applied to each position separately. It takes the normalized 16-number row and expands it into 64 combinations, each made with learned weights and an offset. This wider hidden layer lets the network detect different patterns in the position’s representation. The heatmap rows are context positions and its columns are the 64 feed-forward units. A gate called ReLU next decides which values continue: positive numbers pass through and negative ones become zero.',
        advanced: 'The first feed-forward affine layer computes uᵢ = W₁nᵢ + b₁, mapping the normalized 16-feature row nᵢ to 64 units (W₁ is 64 × 16 and b₁ has 64 values). Heatmap axes are context position × feed-forward unit. ReLU next maps each pre-activation value to max(0,uᵢ,k).',
      }),
    },
    {
      id: 'mlp-activation',
      label: 'Feed-forward after ReLU',
      explanation: Object.freeze({
        beginner: 'ReLU (rectified linear unit) is a simple gate applied to each of the 64 numbers from the feed-forward expansion: it keeps a positive number and changes a negative number to zero. This lets the network pass some learned patterns forward while turning others off for this position. The context-position × feed-forward-unit heatmap lets you compare the same units before and after the gate. The activated row goes to the projection back to 16 dimensions.',
        advanced: 'Let uᵢ,k be the pre-activation value produced by the first feed-forward projection for position i and unit k. ReLU applies elementwise: aᵢ,k = max(0,uᵢ,k) for each of the 64 units. Its heatmap has context-position × unit axes; negative pre-activations become exactly zero while positive values are unchanged. The activated matrix a feeds the second projection W₂aᵢ + b₂.',
      }),
    },
    {
      id: 'mlp-projection',
      label: 'Feed-forward projection',
      explanation: Object.freeze({
        beginner: 'ReLU has made the 64 expanded numbers for each context position pass through or become zero. The feed-forward projection combines them into a 16-number update using learned weights and an offset, returning to the model’s usual width. The heatmap columns are the 16 dimensions of this update. The block adds it to the attention residual next.',
        advanced: 'For each position, the activated row aᵢ ∈ R^64 is mapped by the second affine layer mᵢ = W₂aᵢ + b₂ back to 16 model features (W₂ is 16 × 64 and b₂ has 16 values). Heatmap axes are context position × model dimension. Its output is added elementwise to the attention residual.',
      }),
    },
    {
      id: 'layer-output',
      label: 'Layer output',
      explanation: Object.freeze({
        beginner: 'The final residual addition is a skip connection: one input is the attention residual (the block input plus its attention update), and the other is the feed-forward update. It adds their numbers dimension by dimension at every context position. The selected-cell equation below shows both live values and their sum. The result is this block’s output.',
        advanced: 'The block output is the element-wise residual sum yᵢ = rᵢ + mᵢ, where rᵢ is the attention residual and mᵢ is the feed-forward projection. Both matrices and y have shape context length × 16. The selected-cell equation below exposes both operands and the resulting output value.',
      }),
    },
  ] as const),
});

export type LayerStage = (typeof layerInspectorCopy.stages)[number];
