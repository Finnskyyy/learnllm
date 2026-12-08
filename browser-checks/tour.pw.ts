import { expect, test } from '@playwright/test';

const steps = [
  ['chat', 'Start with a conversation'],
  ['input-embedding', 'Input becomes embeddings'],
  ['attention', 'Attention reads the context'],
  ['probabilities-selection', 'Probabilities drive selection'],
  ['slow-motion', 'Watch one weight learn'],
  ['worker', 'Train with the worker'],
  ['tokenizer', 'Compare tokenizers'],
] as const;

test('opens each real station target and remembers a completed tour', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  const title = tour.getByRole('heading', { level: 2 });
  await expect(title).toHaveText(steps[0][1]);
  const tourBounds = await tour.boundingBox();
  expect(tourBounds).not.toBeNull();
  expect(tourBounds!.x + tourBounds!.width).toBeLessThanOrEqual(390);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  for (const [index, [targetName, stepTitle]] of steps.entries()) {
    const target = page.locator(`[data-tour-target="${targetName}"]`);
    await expect(title).toHaveText(stepTitle);
    await expect(target).toBeVisible();
    await expect.poll(() => target.evaluate((element) => element === document.activeElement))
      .toBe(true);

    if (targetName === 'input-embedding' || targetName === 'attention'
      || targetName === 'probabilities-selection') {
      await expect(target).toHaveAttribute('aria-pressed', 'true');
      const expectedStation = targetName === 'input-embedding'
        ? 'Embeddings'
        : targetName === 'attention' ? 'Layer 1' : 'Probabilities';
      await expect(page.getByTestId('station-detail').getByRole('heading', { level: 3 }))
        .toHaveText(expectedStation);
    }

    if (index < steps.length - 1) {
      await tour.getByRole('button', { name: 'Next' }).click();
    } else {
      await tour.getByRole('button', { name: 'Finish tour' }).click();
    }
  }

  await expect(tour).toBeHidden();
  await page.reload();
  await expect(page.getByRole('region', { name: 'First-visit tour' })).toBeHidden();
  await expect(page.getByRole('textbox', { name: 'Your message' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('early dismissal leaves the app usable and stays dismissed on return', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await expect(tour).toBeVisible();
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await expect(tour).toBeHidden();

  await page.getByRole('textbox', { name: 'Your message' }).fill('thanks');
  await page.getByRole('button', { name: 'Send message' }).click();
  const next = page.getByRole('button', { name: 'Next character' });
  await expect(next).toBeVisible();
  await next.click();
  const activeTurn = page.getByTestId('chat-turn').last();
  await expect(activeTurn.getByRole('article', { name: 'user message' })).toContainText('thanks');
  await expect(activeTurn.getByRole('article', { name: 'bot message' })
    .getByRole('paragraph').first()).not.toHaveText('');

  await page.reload();
  await expect(page.getByRole('region', { name: 'First-visit tour' })).toBeHidden();
  await expect(page.getByRole('article', { name: 'bot message' }).first()).toContainText('hi!');
});
