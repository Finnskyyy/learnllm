import { describe, expect, it } from 'vitest';
import { decode, tokenize, VOCABULARY } from '../src/index.js';

describe('character tokenizer', () => {
  it('uses the specified 34-character vocabulary order', () => {
    expect(VOCABULARY.join('')).toBe("abcdefghijklmnopqrstuvwxyz \n:!?.,'");
  });

  it('lowercases, reports discarded characters, and round-trips retained input', () => {
    const result = tokenize('HELLO~?');

    expect(result.originalText).toBe('HELLO~?');
    expect(result.normalizedText).toBe('hello~?');
    expect(result.discardedCharacters).toEqual(['~']);
    expect(decode(result.tokenIds)).toBe('hello?');
  });

  it('round-trips the full vocabulary', () => {
    const text = VOCABULARY.join('');
    const result = tokenize(text);

    expect(result.tokenIds).toEqual(VOCABULARY.map((_, tokenId) => tokenId));
    expect(decode(result.tokenIds)).toBe(text);
  });
});
