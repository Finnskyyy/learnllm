export interface BpeMerge {
  rank: number;
  left: string;
  right: string;
  token: string;
  frequency: number;
}

function pretokenize(text: string): string[] {
  return text.match(/\s*\S+|\s+/gu) ?? [];
}

function applyMerge(tokens: readonly string[], left: string, right: string): string[] {
  const result: string[] = [];

  for (let index = 0; index < tokens.length;) {
    if (tokens[index] === left && tokens[index + 1] === right) {
      result.push(`${left}${right}`);
      index += 2;
    } else {
      result.push(tokens[index]!);
      index += 1;
    }
  }

  return result;
}

export function learnBpeMerges(corpus: readonly string[]): BpeMerge[] {
  const sequences = corpus.map((text) => pretokenize(text).map((token) => Array.from(token)));
  const merges: BpeMerge[] = [];

  for (;;) {
    const pairCounts = new Map<string, { left: string; right: string; frequency: number }>();
    const pairOrder: string[] = [];

    for (const sequence of sequences) {
      for (let index = 0; index < sequence.length; index += 1) {
        const tokens = sequence[index]!;
        for (let tokenIndex = 0; tokenIndex < tokens.length - 1; tokenIndex += 1) {
          const left = tokens[tokenIndex]!;
          const right = tokens[tokenIndex + 1]!;
          const key = JSON.stringify([left, right]);
          const pair = pairCounts.get(key);
          if (pair) {
            pair.frequency += 1;
          } else {
            pairOrder.push(key);
            pairCounts.set(key, { left, right, frequency: 1 });
          }
        }
      }
    }

    let bestKey: string | undefined;
    let bestFrequency = 1;
    for (const key of pairOrder) {
      const pair = pairCounts.get(key)!;
      if (pair.frequency > bestFrequency) {
        bestKey = key;
        bestFrequency = pair.frequency;
      }
    }
    if (bestKey === undefined) break;

    const bestPair = pairCounts.get(bestKey)!;
    merges.push({
      rank: merges.length + 1,
      left: bestPair.left,
      right: bestPair.right,
      token: `${bestPair.left}${bestPair.right}`,
      frequency: bestPair.frequency,
    });

    for (let sequenceIndex = 0; sequenceIndex < sequences.length; sequenceIndex += 1) {
      sequences[sequenceIndex] = sequences[sequenceIndex]!.map((tokens) =>
        applyMerge(tokens, bestPair.left, bestPair.right));
    }
  }

  return merges;
}

export function tokenizeBpe(text: string, merges: readonly BpeMerge[]): string[] {
  return pretokenize(text).flatMap((pretoken) => {
    let tokens = Array.from(pretoken);
    for (const merge of merges) {
      tokens = applyMerge(tokens, merge.left, merge.right);
    }
    return tokens;
  });
}
