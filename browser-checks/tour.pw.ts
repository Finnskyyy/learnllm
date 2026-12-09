import { expect, test } from '@playwright/test';

test('a first visit follows Hi hi! from readable pieces into a live prediction', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await expect(tour.getByRole('heading', { level: 2 }))
    .toHaveText('What does a language model learn?');
  await expect.poll(() => tour.evaluate((element) => element === document.activeElement)).toBe(true);
  const introduction = tour.locator('.first-visit-tour-description');
  await expect(introduction).toHaveCSS('font-size', '16px');
  await expect(introduction).toHaveCSS('color', 'rgb(77, 91, 84)');
  await expect(page.getByRole('region', { name: 'Start a conversation' })).toBeHidden();
  await expect(tour).toContainText('Hi hi!');

  const next = tour.getByRole('button', { name: 'Next' });
  await next.focus();
  await next.press('Enter');
  await expect(tour.getByRole('heading', { level: 2 }))
    .toHaveText('Split the same message into pieces');
  await expect(tour).toContainText('tokenizer');
  await expect(tour).toContainText('token');
  await expect(tour.getByText('hi hi!', { exact: true })).toBeVisible();
  await expect(tour.getByRole('table', { name: 'Pieces and token IDs for hi hi!' }))
    .toBeVisible();
  const pieceTable = tour.getByRole('table', { name: 'Pieces and token IDs for hi hi!' });
  await expect(pieceTable.getByRole('row').nth(0).getByRole('cell'))
    .toHaveText(['h', 'i', '␠space', 'h', 'i', '!']);
  await expect(pieceTable
    .getByRole('row').nth(1).getByRole('cell'))
    .toHaveText(['7', '8', '26', '7', '8', '29']);

  await next.press('Enter');
  await expect(tour.getByRole('heading', { level: 2 })).toHaveText('Look up the piece numbers');
  await expect(tour).toContainText('vocabulary');
  await expect(tour).toContainText('7, 8, 26, 7, 8, 29');
  await expect(tour).toContainText('hi hi!');

  await next.press('Enter');
  await expect(tour.getByRole('heading', { level: 2 }))
    .toHaveText('Another model can group characters');
  await expect(tour).toContainText('hi!');

  await next.press('Enter');
  await expect(tour.getByRole('heading', { level: 2 }))
    .toHaveText('How does a model choose what comes next?');
  await expect(tour).toContainText('patterns learned during training');
  await expect(tour).toContainText('context');
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  const introBounds = await tour.boundingBox();
  expect(introBounds).not.toBeNull();
  expect(introBounds!.x + introBounds!.width).toBeLessThanOrEqual(390);

  await tour.getByRole('button', { name: 'Try the same message in chat' }).click();
  await expect(page.getByRole('article', { name: 'user message' }).last()).toContainText('Hi hi!');
  const reply = page.getByRole('article', { name: 'bot message' }).last();
  await expect(reply.getByRole('paragraph').first()).toHaveText('');

  const reveal = page.getByRole('button', { name: 'Next character' });
  await reveal.click();
  await expect(reply.getByRole('region', { name: 'Next character prediction' })).toBeVisible();
  const firstCharacter = (await reply.locator('.prediction-selected span').nth(1).innerText())
    .replace(/^Chosen:\s*/, '')
    .trim();
  await expect(reply.getByRole('region', { name: 'Chat learning explanation' }))
    .toContainText('For the next step, it joins the text the model can read');
  await reveal.click();
  const contextEnd = page.getByTestId('context-sequence').getByRole('button').last();
  await expect(contextEnd).toHaveAttribute('aria-label', new RegExp(firstCharacter));

  await tour.getByRole('button', { name: 'Continue to station tour' }).click();
  await expect(tour.getByRole('heading', { level: 2 })).toHaveText('Start with a conversation');
  await expect(tour.boundingBox()).resolves.not.toBeNull();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('backtracking resumes the same guided chat before and after its first prediction', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  for (let index = 0; index < 4; index += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }
  await tour.getByRole('button', { name: 'Try the same message in chat' }).click();

  const turns = page.getByTestId('chat-turn');
  await expect(turns).toHaveCount(2);
  await tour.getByRole('button', { name: 'Previous' }).click();
  const resume = tour.getByRole('button', { name: 'Resume the same chat example' });
  await expect(resume).toBeEnabled();
  await resume.click();
  await expect(turns).toHaveCount(2);
  const reply = page.getByRole('article', { name: 'bot message' }).last();
  await expect(page.getByRole('button', { name: 'Next character' })).toBeVisible();

  await page.getByRole('button', { name: 'Next character' }).click();
  const firstCharacter = await reply.getByRole('paragraph').first().textContent();
  await expect(firstCharacter ?? '').not.toBe('');
  await expect(tour).toContainText('The model chose');
  await tour.getByRole('button', { name: 'Previous' }).click();
  await resume.click();
  await expect(turns).toHaveCount(2);
  await expect(reply.getByRole('paragraph').first()).toHaveText(firstCharacter ?? '');
  await expect(page.getByRole('button', { name: 'Next character' })).toBeVisible();
});

test('a dismissed reading can be reopened without clearing the current chat', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await expect(tour).toBeHidden();
  await page.getByRole('textbox', { name: 'Your message' }).fill('thanks');
  await page.getByRole('button', { name: 'Send message' }).click();
  const currentTurn = page.getByTestId('chat-turn').last();
  await expect(currentTurn.getByRole('article', { name: 'user message' })).toContainText('thanks');

  await page.getByRole('button', { name: 'Read the introduction' }).click();
  await expect(tour.getByRole('heading', { level: 2 }))
    .toHaveText('What does a language model learn?');
  await expect(page.getByRole('region', { name: 'Start a conversation' })).toBeVisible();
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await expect(currentTurn.getByRole('article', { name: 'user message' })).toContainText('thanks');

  await page.reload();
  await expect(page.getByRole('region', { name: 'First-visit tour' })).toBeHidden();
  await page.getByRole('button', { name: 'Read the introduction' }).click();
  await expect(page.getByRole('region', { name: 'First-visit tour' })).toBeVisible();
});

test('reopening during another reply explains how to resume that reply first', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('region', { name: 'First-visit tour' })
    .getByRole('button', { name: 'Dismiss tour' }).click();
  await page.getByRole('textbox', { name: 'Your message' }).fill('hello');
  await page.getByRole('button', { name: 'Send message' }).click();
  const nextCharacter = page.getByRole('button', { name: 'Next character' });
  await expect(nextCharacter).toBeVisible();

  await page.getByRole('button', { name: 'Read the introduction' }).click();
  const tour = page.getByRole('region', { name: 'First-visit tour' });
  for (let index = 0; index < 4; index += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }

  await expect(tour).toContainText('A reply is already in progress below.');
  await expect(tour.getByRole('button', { name: 'Try the same message in chat' })).toBeDisabled();
  await expect(nextCharacter).toBeVisible();
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await expect(nextCharacter).toBeVisible();
});

test('starting the guided example keeps an unsent chat draft', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('region', { name: 'First-visit tour' })
    .getByRole('button', { name: 'Dismiss tour' }).click();
  const input = page.getByRole('textbox', { name: 'Your message' });
  await input.fill('keep this draft');
  await page.getByRole('button', { name: 'Read the introduction' }).click();
  const tour = page.getByRole('region', { name: 'First-visit tour' });
  for (let index = 0; index < 4; index += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }
  await tour.getByRole('button', { name: 'Try the same message in chat' }).click();

  const nextCharacter = page.getByRole('button', { name: 'Next character' });
  for (let index = 0; index < 64 && await nextCharacter.isVisible(); index += 1) {
    await nextCharacter.click();
  }
  await expect(input).toBeVisible();
  await expect(input).toHaveValue('keep this draft');
});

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
  for (let index = 0; index < 4; index += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }
  await expect(title).toHaveText('How does a model choose what comes next?');
  await tour.getByRole('button', { name: 'Try the same message in chat' }).click();
  await page.getByRole('button', { name: 'Next character' }).click();
  await tour.getByRole('button', { name: 'Continue to station tour' }).click();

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
  await page.getByRole('button', { name: 'Read the introduction' }).click();
  await expect(page.getByRole('region', { name: 'First-visit tour' })
    .getByRole('heading', { level: 2 })).toHaveText('What does a language model learn?');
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
