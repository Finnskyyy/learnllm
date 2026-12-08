export const VOCABULARY = Object.freeze([
  ...'abcdefghijklmnopqrstuvwxyz',
  ' ',
  '\n',
  ':',
  '!',
  '?',
  '.',
  ',',
  "'",
]);

const tokenIdByCharacter = new Map(
  VOCABULARY.map((character, tokenId) => [character, tokenId]),
);

export interface Tokenization {
  originalText: string;
  normalizedText: string;
  tokenIds: number[];
  discardedCharacters: string[];
}

export function tokenize(text: string): Tokenization {
  const normalizedText = text.toLowerCase();
  const tokenIds: number[] = [];
  const discardedCharacters: string[] = [];

  for (const character of normalizedText) {
    const tokenId = tokenIdByCharacter.get(character);
    if (tokenId === undefined) {
      discardedCharacters.push(character);
    } else {
      tokenIds.push(tokenId);
    }
  }

  return { originalText: text, normalizedText, tokenIds, discardedCharacters };
}

export function decode(tokenIds: readonly number[]): string {
  return tokenIds.map((tokenId) => {
    const character = VOCABULARY[tokenId];
    if (character === undefined) {
      throw new RangeError(`Token ID ${tokenId} is outside the vocabulary.`);
    }
    return character;
  }).join('');
}
