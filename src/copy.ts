import type { CharacterPrediction } from './model.js';

export const copy = Object.freeze({
  documentTitle: 'LearnLLM — A tiny language model',
  brand: 'learnllm',
  brandDescriptor: 'a hands-on language lab',
  browserBadge: 'Runs in your browser',
  learningLevel: Object.freeze({
    legend: 'Explanation level',
    beginner: 'Beginner',
    advanced: 'Advanced',
  }),
  heroTitle: 'Say hello to your first language model.',
  heroDescription: 'Ask a question, then reveal the reply one character at a time.',
  tour: Object.freeze({
    region: 'First-visit tour',
    controls: 'Tour controls',
    stepLabel: (step: number, total: number) => `Step ${step} of ${total}`,
    previous: 'Previous',
    next: 'Next',
    dismiss: 'Dismiss tour',
    finish: 'Finish tour',
    readAgain: 'Read the introduction',
    tryMessage: 'Try the same message in chat',
    resumeExample: 'Resume the same chat example',
    continueStations: 'Continue to station tour',
    waitingForCurrentReply: 'A reply is already in progress below. Choose “Next character” there until it finishes. Then return here to try “Hi hi!”.',
    exampleInput: 'Hi hi!',
    example: Object.freeze({
      normalized: 'hi hi!',
      pieces: Object.freeze([
        Object.freeze({ text: 'h', id: 7 }),
        Object.freeze({ text: 'i', id: 8 }),
        Object.freeze({ text: ' ', id: 26 }),
        Object.freeze({ text: 'h', id: 7 }),
        Object.freeze({ text: 'i', id: 8 }),
        Object.freeze({ text: '!', id: 29 }),
      ]),
      idSequence: '7, 8, 26, 7, 8, 29',
      decoded: 'hi hi!',
      alternatePieces: Object.freeze(['hi', ' hi!']),
    }),
    introductionSteps: Object.freeze([
      Object.freeze({
        title: 'What does a language model learn?',
        example: null,
        description: Object.freeze({
          beginner: 'I type a message and a reply appears. A language model practices on examples of text and notices patterns in what tends to follow what. This small sandbox practiced on eight short conversations; large language models learn from far more text. To calculate a choice, it first needs numbers for the text. How does “Hi hi!” become those numbers?',
          advanced: 'A language model learns patterns by training to predict what text follows its context. This small character model practiced on eight short conversations, unlike large language models trained on far more text. Follow “Hi hi!” from text to the numbers this model uses.',
        }),
      }),
      Object.freeze({
        title: 'Split the same message into pieces',
        description: Object.freeze({
          beginner: 'This sandbox lowercases “Hi hi!” to “hi hi!”. A tokenizer is the set of rules that splits text into pieces. A token is one piece the model handles at a time. This chat uses one supported character per piece, and the space gets its own piece.',
          advanced: 'This sandbox lowercases “Hi hi!” to “hi hi!” and treats each supported character, including a space, as one token. A tokenizer defines how text is split into tokens before they are mapped to IDs.',
        }),
        example: 'pieces',
      }),
      Object.freeze({
        title: 'Look up the piece numbers',
        description: Object.freeze({
          beginner: 'The vocabulary is the numbered list used to look up each piece. Its token ID is the number for that piece. The same “h” appears twice, so it has ID 7 both times. Read the IDs in order to get the text back.',
          advanced: 'The character vocabulary maps each supported piece to its token ID. Repeated characters share an ID; the ordered IDs still preserve the original sequence. Looking them up in order reconstructs “hi hi!”.',
        }),
        example: 'ids',
      }),
      Object.freeze({
        title: 'Another model can group characters',
        description: Object.freeze({
          beginner: 'The word comparison splits the same text into “hi” and “ hi!”, keeping groups of characters together. Other models can learn common groups of letters as pieces, so fewer pieces can represent the input. This comparison uses whitespace boundaries; the chat lowercases its input and skips characters outside its supported list.',
          advanced: 'The word comparison splits “hi hi!” into “hi” and “ hi!”, while this chat lowercases its input and maps its 34 supported characters to IDs, skipping others. Other tokenizers can learn reusable letter groups, so one token may cover several characters; this sandbox’s live model remains character-based.',
        }),
        example: 'alternate',
      }),
      Object.freeze({
        title: 'How does a model choose what comes next?',
        example: null,
        description: Object.freeze({
          beginner: 'The context is the text the model can read before its next choice. It uses that context and patterns learned during training to give possible next characters different chances. It chooses one piece, adds it to the context, then uses the longer context for its next choice. Training is practice on examples where the next piece is known.',
          advanced: 'The context contains the prompt and any pieces already generated. Learned weights turn it into scores for possible next characters; scores become chances for selection. The selected piece is appended to context for the next prediction. Training adjusts those weights using known next pieces.',
        }),
      }),
    ]),
    livePredictionStep: Object.freeze({
      title: 'Make the first prediction',
      description: Object.freeze({
        beginner: 'The chat now has a fresh “Hi hi!” message. Choose “Next character” once. The chosen character appears after “bot:” and becomes part of the context for the next choice.',
        advanced: 'The chat contains a new “Hi hi!” prompt. Choose “Next character” to score the current context and append the selected token for the next prediction.',
      }),
      completed: Object.freeze({
        beginner: (character: string) => `The model chose “${character}”. You can see it after “bot:”; it is now part of the context the model can read for its next choice.`,
        advanced: (character: string) => `The selected character “${character}” is appended after “bot:” and is part of the context for the next prediction.`,
      }),
    }),
    stationSteps: Object.freeze([
      Object.freeze({
        target: 'chat',
        title: 'Start with a conversation',
        description: Object.freeze({
          beginner: 'The conversation shows what the model read and the character it chose. Each new character joins the text it can read before its next choice.',
          advanced: 'Each step scores the 34-character vocabulary from the current prompt and generated prefix, then appends the chosen character as context for the next prediction.',
        }),
      }),
      Object.freeze({
        target: 'input-embedding',
        title: 'Input becomes embeddings',
        description: Object.freeze({
          beginner: 'A character’s ID looks up learned values, and its place in the context looks up another set. The model adds the two sets before layer 1.',
          advanced: 'Select a context token and compare its learned 16-value token vector, 16-value position vector, and their element-wise sum, the input to layer 1.',
        }),
      }),
      Object.freeze({
        target: 'attention',
        title: 'Attention reads the context',
        description: Object.freeze({
          beginner: 'At each place, attention looks back at earlier characters for useful information. Future characters stay hidden because the model must predict them. Layer 1 passes its updated information to Layer 2, which helps choose the next character.',
          advanced: 'In the highlighted Layer 1 station, choose “Causal mask” in the Layer computation step selector. Select a head, query and future key with the controls in “Selected query · key arithmetic,” then trace the four q×k products, their sum, division by √4 and the mask to the displayed −∞ score and zero softmax weight. Then choose “Attended heads” to inspect zᵢ = Σⱼ aᵢⱼvⱼ, follow W_Ozᵢ + b_O into the attention residual, and trace the 16→64→16 feed-forward path into its residual output. Layer 1 sends its context-length × 16 output matrix to Layer 2; Layer 2 sends its output to final normalization and the next-character projection.',
        }),
      }),
      Object.freeze({
        target: 'probabilities-selection',
        title: 'Probabilities drive selection',
        description: Object.freeze({
          beginner: 'The model gives each possible next character a score. The scores become chances, then the model chooses one character. It adds that character to the context for its next choice.',
          advanced: 'From the final context vector h, the output layer computes z[k] = Wout[k] · h + b[k] for 34 characters. In Probabilities, follow p[k] = exp(z[k] / T - m) / S using this turn’s temperature T, shared maximum m, and normalization sum S. Selection applies this turn’s greedy or seeded-sampling rule, then appends the chosen token to context for the next prediction.',
        }),
      }),
      Object.freeze({
        target: 'slow-motion',
        title: 'Watch one weight learn',
        description: Object.freeze({
          beginner: 'How does one example change a guess? The panel compares the model’s top choice with the known next character “h” and shows how much chance it gave “h”. That chance sets the training penalty and guides a small change to a weight (an adjustable learned number); rerunning “user: hello / bot:” shows the new guess.',
          advanced: 'Reset to seed 1337, then trace hello → hi!: mean loss over 20 shifted targets, one output-weight gradient, the 0.01 × gradient update, and a fresh prediction from the same “user: hello / bot:” prompt.',
        }),
      }),
      Object.freeze({
        target: 'worker',
        title: 'Train with the worker',
        description: Object.freeze({
          beginner: 'What changes after repeated practice? The worker repeats small updates and saves snapshots along the way: a Step 0 starting copy, then later copies with new measurements. Compare their average penalty, changed learned numbers, and attention on the same “user: hello / bot:” text to see what the updates changed.',
          advanced: 'The worker records the active model at Step 0, then saves model, loss, and gradient values every 20 updates and when training stops or finishes. Select an earlier snapshot to compare its mean loss, per-weight derivatives, largest changes from the start, and layer 1 head 1 attention on a fixed input; the explanations beside the results show each baseline.',
        }),
      }),
      Object.freeze({
        target: 'tokenizer',
        title: 'Compare tokenizers',
        description: Object.freeze({
          beginner: 'Compare how characters, words, and learned pieces split the same text. The numbered boxes show token boundaries. In the BPE panel, see which neighboring pieces join. This chat uses character tokens.',
          advanced: 'Compare character and whitespace word boundaries. The merge rows give corpus frequencies and rank order; the applied list shows which ranks match your text. Chat uses a character-level tokenizer.',
        }),
      }),
    ]),
  }),
  chatTitle: 'Start a conversation',
  chatDescription: 'A little model, trained on eight short exchanges.',
  examplesHeading: 'A few prompts it knows',
  promptLabel: 'Your message',
  promptPlaceholder: 'Ask a short question…',
  sendMessage: 'Send message',
  nextCharacter: 'Next character',
  replyInProgress: 'Reply in progress',
  replyComplete: 'Reply complete',
  readyToChat: 'Ready to chat',
  modelCardEyebrow: 'Model snapshot',
  modelCardTitle: 'Small enough to explore',
  modelDescription: 'A character-level transformer that continues text from patterns it practiced.',
  parameterLabel: 'learned weights',
  blockLabel: 'transformer blocks',
  headLabel: 'attention heads per block',
  newlineLabel: '↵ newline',
  newlineExplanation: 'The model chose newline to end this reply.',
  predictionRegion: 'Next character prediction',
  predictionTitle: 'Next character',
  chatExplanation: Object.freeze({
    region: 'Chat learning explanation',
    unselectedTurnHint: 'Select an Inspect prediction control to read the saved result and explanation for that step.',
    waiting: Object.freeze({
      beginner: 'No character has been emitted yet. The user message is the text the model can read. Choose “Next character” to see which character the model chooses from its set of 34 characters. It adds that character to the text it reads for the next choice.',
      advanced: 'The current context ends with the prompt and bot marker; no output token has been selected yet. Choose “Next character” to score the 34-character vocabulary and select one token using this turn’s decoding strategy.',
    }),
    selected: (
      candidate: CharacterPrediction,
      strategy: 'greedy' | 'sample',
      ended: boolean,
      contextLength: number,
      mostLikely: CharacterPrediction,
      seed: number,
      temperature: number,
    ) => Object.freeze({
      beginner: (() => {
        const character = candidate.character === '\n'
          ? 'newline'
          : candidate.character === ' ' ? 'space' : candidate.character;
        const mostLikelyCharacter = mostLikely.character === '\n'
          ? 'newline'
          : mostLikely.character === ' ' ? 'space' : mostLikely.character;
        const scoreAndChance = `The prediction panel shows the choices for this step. At the last position in the text it read, the model gave “${character}” (token ID ${candidate.tokenId}) a score before chances (logit) of ${candidate.logit.toFixed(8)}. At temperature ${temperature}, that became a chance of ${candidate.probability.toFixed(12)}.`;
        const selection = strategy === 'greedy'
          ? `Greedy decoding picks the highest chance, which was “${mostLikelyCharacter}” (${mostLikely.probability.toFixed(12)}).`
          : `Seeded sampling with seed ${seed} drew “${character}” (${candidate.probability.toFixed(12)}); “${mostLikelyCharacter}” had the highest chance (${mostLikely.probability.toFixed(12)}), so this draw${candidate.tokenId === mostLikely.tokenId ? ' matched the most likely character' : ' chose a lower-probability character'}.`;
        return `${scoreAndChance} ${selection} ${ended
          ? 'The model chose the end-of-reply newline, so the reply is complete. Earlier character choices remain in its history.'
          : `The reply includes the chosen character “${character}”. For the next step, it joins the text the model can read.`}`;
      })(),
      advanced: `For this step, the model uses up to the latest ${contextLength} supported characters from the prompt and generated prefix. Its two transformer blocks update the hidden representation at each context position; final normalization and a learned output projection compute a logit for each of the 34 characters, and softmax converts those scores to probabilities. The selected candidate is token ID ${candidate.tokenId} with logit ${candidate.logit.toFixed(8)} and probability ${candidate.probability.toFixed(12)}. ${strategy === 'greedy' ? 'Greedy decoding chooses the highest-probability character.' : `Seeded sampling with seed ${seed} draws from that probability distribution; the most likely candidate is token ID ${mostLikely.tokenId}.`} The panel shows the most likely and chosen characters with their probabilities.${ended ? ' The chosen newline marks the end of the reply.' : ` The chosen character is appended to the context used by the next prediction.`}`,
    }),
  }),
  mostLikelyChoice: 'Most likely',
  chosenChoice: 'Chosen',
  stepThroughReply: 'Step through reply',
  spaceLabel: 'space',
  roleLabels: Object.freeze({ user: 'user:', bot: 'bot:' }),
  userMessage: 'user message',
  botMessage: 'bot message',
  conversationLabel: 'Conversation',
  modelDetails: 'Model details',
  inspectPrompt: 'Inspect this prompt',
  predictionHistory: (prompt: string) => `Predictions for ${prompt}`,
  inspectPrediction: (number: number) => `Inspect prediction ${number}`,
  slowMotion: Object.freeze({
    title: 'Watch one weight learn',
    description: 'Reset the chat to seeded random weights, then inspect one real SGD step.',
    modelStatus: (model: string) => `Active chat model: ${model}`,
    trainingBasis: (model: string) => `Walkthrough computes from: ${model}`,
    reset: 'Reset to seed 1337',
    phases: Object.freeze([
      'Prediction',
      'Loss',
      'Backward pass',
      'SGD update',
      'New prediction',
    ]),
    phaseExplanations: Object.freeze([
      Object.freeze({
        beginner: 'What character is the model about to type? With “user: hello / bot:” as its context, it scores the 34 characters it can produce. “Model prediction” is its highest-scoring choice and “Chance for most likely character” is that choice’s share of the total chance. This example’s known next character is “h”; its separate chance shows how much probability the model gave the answer we know. Loss next turns the chance for “h” into a penalty and checks all 20 next-character places in the exchange.',
        advanced: 'Run the current model on the prompt “user: hello / bot:”; after Reset, this is the seeded model. Its output layer produces 34 logits, and softmax turns them into a probability for each character. This panel shows the highest-probability character and its probability; the separate target is “h”. Loss next checks the full exchange, not just this one prediction.',
      }),
      Object.freeze({
        beginner: 'How far was the model from the example? The known next character is “h”; its cross-entropy penalty is the number below, calculated as minus the log of the chance shown in Prediction. A smaller chance for “h” makes a larger penalty. The “Example loss” averages these penalties over all 20 next-character places in “user: hello ↵ bot: hi! ↵”, so it checks the full exchange rather than one guess. Backward pass uses that average to find which learned numbers could lower it.',
        advanced: 'For the displayed 21-character training sequence “user: hello ↵ bot: hi! ↵”, the model reads the first 20 characters and predicts the following character at each position. The displayed loss is mean negative log probability of those 20 targets across the 34-character vocabulary. It is the scalar objective before any update; Backward pass differentiates this same mean.',
      }),
      Object.freeze({
        beginner: 'Which learned number could lower the example’s penalty? A gradient is a signed clue about what would happen if one weight moved a tiny amount. The number below belongs to one output weight: a positive gradient means increasing it would raise the average loss nearby, while a negative one means increasing it would lower the loss. It is not a probability or the amount of the change. Stochastic gradient descent (SGD) uses this direction in the next phase to update the weight.',
        advanced: 'Differentiate the scalar mean loss with respect to the selected element of the output-weight matrix, a 34 × 16 matrix: its row selects an output character and its column selects one of the model’s 16 hidden components. The displayed ∂L/∂w is this element’s gradient. A positive value means increasing it locally raises loss; SGD subtracts the gradient times the learning rate. This value comes from the same 20 targets shown in Loss.',
      }),
      Object.freeze({
        beginner: 'What does one weight change look like? A weight is an adjustable number the model learned; the selected output weight connects one of its 16 internal summary numbers to a character’s score. The equation shows its starting value, then subtracts 0.01 times the signed gradient to get the value read back from the updated model. SGD (stochastic gradient descent) applies the same rule across the model; here, 0.01 is the learning rate that sets the step size. New prediction uses that updated model on the same context so you can see what changed.',
        advanced: 'For the selected output-weight row and hidden component, the panel reads the old weight from the starting model and ∂L/∂w from the displayed mean loss. One SGD step computes w_new = w_old − 0.01 × ∂L/∂w (learning rate η = 0.01); the value read back from the updated parameter must match this arithmetic. The same gradient rule updates every parameter, and the resulting model feeds the next prediction.',
      }),
      Object.freeze({
        beginner: 'Did one update change the guess? The updated model reads “user: hello / bot:” again. Compare the chance for the known next “h” here with its chance in Prediction to see how this one training update changed the answer we know. “Updated prediction” is the character the model would actually add; its chance may belong to a different character. Training can use the known “h” and the rest of the example, while a live reply has to choose without seeing its answer first.',
        advanced: 'Run the one-step updated model on the same prompt “user: hello / bot:” and compare the new argmax and its softmax probability with Prediction. This isolates the immediate effect of one SGD step on the displayed next-character distribution; the training objective itself was averaged across all 20 targets in the exchange.',
      }),
    ]),
    phaseNavigation: 'Training phases',
    contextLabel: 'Context',
    predictionLabel: 'Model prediction',
    targetLabel: 'Training target',
    probabilityLabel: 'Chance for most likely character',
    targetProbabilityLabel: 'Chance for known next character',
    targetCount: (count: number) => `Averaged over ${count} shifted next-character targets; each character after the first is one target.`,
    lossOutputLabel: 'Example loss',
    lossPrefix: 'Cross-entropy:',
    targetPenaltyLabel: 'Penalty on known next character',
    targetPenaltyDescription: (character: string, probability: string) =>
      `Cross-entropy for the known “${character}”: minus the log of its ${probability}% chance.`,
    targetPenaltyPrefix: (character: string) => `Cross-entropy for “${character}”:`,
    selectedGradientLabel: 'Selected weight gradient',
    gradientFormula: (character: string, component: number) =>
      `∂L/∂w for output.weight[${character}, ${component}]:`,
    weightCharacter: 'Output character',
    hiddenComponent: 'Hidden component',
    updateTitle: 'Actual SGD update',
    updateEquation: 'old weight − learning rate × gradient = new weight',
    weightUpdateArithmetic: 'Weight update arithmetic',
    updatedValueLabel: 'Value read from the updated model',
    selectedUpdatedWeight: 'Selected weight in updated model',
    updatedPrediction: 'The updated model predicts',
    updatedPredictionLabel: 'Updated prediction',
    updatedProbabilityPrefix: 'Probability:',
    updatedTargetProbabilityLabel: 'Chance for known next character after update',
    updatedTargetProbabilityPrefix: (character: string) => `Chance for known “${character}” after update:`,
    exampleContext: 'user: hello / bot:',
  }),
  knownPromptNote: 'Practiced prompt · This question is one of the model’s training examples.',
  unfamiliarPromptNote: (conversationCount: number) => `New prompt · This tiny model has memorized ${conversationCount} conversations. Its reply is a learned text pattern, not an answer based on understanding.`,
  skippedCharacters: (characters: string) => `The tiny vocabulary skipped: ${characters}.`,
  replyLimitReached: 'The reply reached the 64-character safety limit before newline.',
});
