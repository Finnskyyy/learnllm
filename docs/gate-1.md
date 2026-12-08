# Gate 1 training record

## Reproduce

Use Node 22.22.0 and pnpm 11.17.0, then run:

```sh
corepack pnpm pretrain
```

The command runs `trainModel()` from the production TypeScript core through Vite's SSR loader. It prints the settings, loss, target count and decoded replies, and exits nonzero if loss is at least `0.1` or any reply differs from the expected text.

## Fixed experiment

- Seed: `1337` (seeded model initialization; the training and greedy decoding steps use no randomness)
- Optimizer: Adam, `beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`
- Learning rate: `0.01`; steps: `80`
- Numeric type: Float64
- Data: the eight #1 exchanges, serialized as `user: {question}\nbot: {reply}\n` in the specified order. Each exchange resets context. The mean next-character cross-entropy covers all `276` transitions across the eight sequences.
- Initial mean cross-entropy: `3.795785958327652`
- Final mean cross-entropy: `0.06902892472178103`

Greedy decoding starts from `user: {question}\nbot: ` for each exchange and compares the generated reply including its final newline:

```text
hi!
i am tiny.
i am fine.
i can talk a bit.
a curious human.
no, i am tiny.
see you!
you're welcome!
```

## Gradient check

`corepack pnpm test -- tests/training.test.ts` checks the production `trainingLoss` and `computeLossAndGradients` paths. It compares central differences for one coordinate in each parameter group: token and position embeddings, every normalization and projection in both blocks, final normalization and output projection. The selected non-bias coordinates have nonzero weights and nonzero gradients. The perturbation is `1e-5 * max(1, abs(weight))`; nonzero gradients must have relative error below `1e-6`. For gradients below `1e-8`, the test uses an absolute error tolerance of `1e-10` to cover zero-gradient invariances such as key-projection bias.

`trainModel(options)` is the deterministic entry point for callers that need the trained model. It returns the model, settings metadata, measured losses and exact greedy replies.

## Browser artifact

Recreate the shipped weights with:

```sh
corepack pnpm pretrain:artifact
```

The command runs the same Node trainer, checks the Gate 1 loss and all eight exact replies, then writes `src/pretrained-model.json`. The JSON uses ordinary numeric arrays. `loadModelArtifact()` restores those arrays as `Float64Array` values, and `loadPretrainedModel()` supplies the same artifact to the browser app. The headless artifact test reloads the generated file through that production loader and checks every reply again.

The committed Playwright checks exercise the built static site with:

```sh
corepack pnpm test:browser
```

This command builds first, then serves the static output for Chromium checks. Its preview port defaults to `4173`; set `LEARNLLM_TEST_PORT` when another worktree is testing at the same time. Vite uses a relative asset base so the build can live under the Pages repository path.
