import { expect, openStationTour, test } from './fixtures.js';

test('compares character, word, and corpus-learned BPE tokens for one text', async ({ page }) => {
  await page.goto('/');

  const comparison = page.getByRole('region', { name: 'Compare tokenizers' });
  await expect(comparison).toBeVisible();

  const input = comparison.getByRole('textbox', { name: 'Text to tokenize' });
  await expect(input).toHaveValue('what is your name?');

  const characters = comparison.getByRole('region', { name: 'Character tokens' });
  const words = comparison.getByRole('region', { name: 'Word tokens' });
  const bpe = comparison.getByRole('region', { name: 'BPE tokens' });
  await expect(characters).toContainText('18 tokens');
  await expect(words).toContainText('4 tokens');

  const bpeCountText = await bpe.getByTestId('token-count').textContent();
  const bpeCount = Number(bpeCountText?.match(/\d+/)?.[0]);
  expect(bpeCount).toBeGreaterThan(4);
  expect(bpeCount).toBeLessThan(18);
  await expect(comparison.getByRole('listitem', { name: /␠ \+ i → ␠i, frequency \d+/ })).toBeVisible();

  await input.fill('thanks');
  await expect(characters).toContainText('6 tokens');
  await expect(words).toContainText('thanks');
  await expect(bpe).toContainText('5 tokens');

  await page.setViewportSize({ width: 390, height: 844 });
  const columnBoxes = await Promise.all([characters, words, bpe]
    .map((column) => column.boundingBox()));
  expect(columnBoxes.every((box) => box !== null)).toBe(true);
  expect(columnBoxes[1]!.y).toBeGreaterThan(columnBoxes[0]!.y);
  expect(columnBoxes[2]!.y).toBeGreaterThan(columnBoxes[1]!.y);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('labels spaces and follows the same edited input through all three tokenizers', async ({ page }) => {
  await page.goto('/');

  const comparison = page.getByRole('region', { name: 'Compare tokenizers' });
  const input = comparison.getByRole('textbox', { name: 'Text to tokenize' });
  await input.fill('hi hi!');

  const characters = comparison.getByRole('region', { name: 'Character tokens' });
  const words = comparison.getByRole('region', { name: 'Word tokens' });
  const bpe = comparison.getByRole('region', { name: 'BPE tokens' });
  const appliedMerges = comparison.getByRole('region', { name: 'Merges applied to this text' });

  expect(await characters.getByRole('listitem').allTextContents()).toEqual([
    '1h', '2i', '3␠space', '4h', '5i', '6!',
  ]);
  expect(await words.getByRole('listitem').allTextContents()).toEqual([
    '1hi', '2␠hi!starts with a space',
  ]);
  await expect(characters.locator('.tokenizer-explanation'))
    .toContainText(/^What counts as one piece in the character method\?/);
  await expect(characters.locator('.tokenizer-explanation'))
    .toContainText(/vocabulary ID, not its place in this list/i);
  await expect(bpe.getByRole('list')).toBeVisible();
  await expect(bpe.getByRole('listitem').filter({ hasText: /space/ })).toHaveCount(1);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  await input.fill('user:');
  expect(await characters.getByRole('listitem').allTextContents()).toEqual([
    '1u', '2s', '3e', '4r', '5:',
  ]);
  expect(await words.getByRole('listitem').allTextContents()).toEqual(['1user:']);
  await expect(bpe.getByRole('listitem')).toHaveCount(1);
  await expect(bpe.getByRole('listitem').first()).toHaveText('1user:');
  expect(await appliedMerges.getByRole('listitem').allTextContents()).toEqual([
    '1u+s→us1 occurrence in entered text',
    '2us+e→use1 occurrence in entered text',
    '3use+r→user1 occurrence in entered text',
    '4user+:→user:1 occurrence in entered text',
  ]);
  await expect(appliedMerges).toContainText(/neighboring pieces before the merge/i);

  await input.fill('!');
  await expect(bpe.getByRole('listitem')).toHaveCount(1);
  await expect(bpe.getByRole('listitem').first()).toContainText('!');
  await expect(appliedMerges).toContainText('No learned merges apply to this input.');
  await expect(appliedMerges.getByRole('listitem')).toHaveCount(0);
});

test('explains each tokenizer and preserves the edited input and results when switching levels', async ({ page }) => {
  await page.goto('/');
  const comparison = page.getByRole('region', { name: 'Compare tokenizers' });
  const input = comparison.getByRole('textbox', { name: 'Text to tokenize' });
  const characters = comparison.getByRole('region', { name: 'Character tokens' });
  const words = comparison.getByRole('region', { name: 'Word tokens' });
  const bpe = comparison.getByRole('region', { name: 'BPE tokens' });
  const appliedMerges = comparison.getByRole('region', { name: 'Merges applied to this text' });

  await expect(page.getByRole('radio', { name: 'Beginner' })).toBeChecked();
  await input.fill('user:');

  const visibleResults = async () => Promise.all(
    [characters, words, bpe, appliedMerges].map((column) => column.getByRole('list').allTextContents()),
  );
  const resultsBeforeSwitch = await visibleResults();
  const firstAppliedMerge = appliedMerges.getByRole('listitem').first();
  await expect(firstAppliedMerge).toHaveAttribute(
    'aria-label',
    /^Rank \d+: .+ → .+, \d+ occurrences? in entered text$/,
  );
  expect(await appliedMerges.getByRole('listitem').allTextContents()).toEqual([
    '1u+s→us1 occurrence in entered text',
    '2us+e→use1 occurrence in entered text',
    '3use+r→user1 occurrence in entered text',
    '4user+:→user:1 occurrence in entered text',
  ]);
  await expect(bpe.getByRole('list')).toContainText('user:');
  await expect(appliedMerges).toContainText('user:');

  await expect(characters.locator('.tokenizer-explanation'))
    .toContainText(/including a space shown as ␠/i);
  await expect(words.locator('.tokenizer-explanation'))
    .toContainText(/^What stays together in a word piece\?/);
  await expect(words.locator('.tokenizer-explanation'))
    .toContainText(/spaces before a word stay with that word/i);
  await expect(bpe.locator('.tokenizer-explanation'))
    .toContainText(/^How does byte-pair encoding \(BPE\) make larger pieces\?/);
  await expect(bpe.locator('.tokenizer-explanation'))
    .toContainText(/before and after for rules used on this text/i);
  await expect(comparison.locator('.bpe-merges > .tokenizer-explanation'))
    .toContainText(/^How were these rules learned\?/);

  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(characters).toContainText(/chat lowercases first/i);
  await expect(words).toContainText(/leading Unicode whitespace/i);
  await expect(bpe).toContainText(/ascending rank/i);
  await expect(appliedMerges).toContainText(/entered text/i);
  expect(await input.inputValue()).toBe('user:');
  expect(await visibleResults()).toEqual(resultsBeforeSwitch);

  await input.fill('!');
  await expect(characters).toContainText('1 token');
  await expect(words).toContainText('1 token');
  await expect(bpe).toContainText('1 token');
  await expect(appliedMerges).toContainText('No learned merges apply to this input.');
  await expect(appliedMerges.getByRole('listitem')).toHaveCount(0);
  await expect(appliedMerges).toContainText('Input text');
});

test('the tokenizer tour stop explains the live comparison at both levels', async ({ page }) => {
  await page.goto('/');

  const tour = await openStationTour(page);
  for (let index = 0; index < 6; index += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }

  await expect(tour.getByRole('heading', { level: 2 })).toHaveText('Compare tokenizers');
  await expect(tour).toContainText(/numbered boxes show token boundaries/i);
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(tour).toContainText(/corpus frequencies/i);
  await expect(tour).toContainText(/character-level tokenizer/i);

  const input = page.getByRole('textbox', { name: 'Text to tokenize' });
  await input.fill('user:');
  await expect(page.getByRole('region', { name: 'Merges applied to this text' }))
    .toContainText('user:');
});
