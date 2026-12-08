import { expect, test } from '@playwright/test';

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
  await expect(comparison.getByRole('listitem', { name: /␠ \+ i → ␠i/ })).toBeVisible();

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
