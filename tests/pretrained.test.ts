import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { loadModelArtifact } from '../src/pretrained.js';
import { countParameters, generate } from '../src/model.js';
import { tokenize } from '../src/tokenizer.js';
import { TRAINING_EXCHANGES } from '../src/training.js';

describe('the exported pretrained model', () => {
  it('reloads through the production loader and reproduces every training reply', () => {
    const artifact = readFileSync(
      new URL('../src/pretrained-model.json', import.meta.url),
      'utf8',
    );
    const model = loadModelArtifact(artifact);

    expect(countParameters(model)).toBe(8738);
    expect(model.parameters.tokenEmbedding.data).toBeInstanceOf(Float64Array);

    for (const { user, bot } of TRAINING_EXCHANGES) {
      const prompt = tokenize(`user: ${user}\nbot: `).tokenIds;
      const reply = generate(model, prompt, { maxNewTokens: 64 });
      expect(reply.stoppedOnNewline).toBe(true);
      expect(reply.generatedText).toBe(`${bot}\n`);
    }
  });
});
