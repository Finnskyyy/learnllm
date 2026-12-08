import { expect, test } from '@playwright/test';

test('opens with a generated example, its next-character prediction, and a prompt box', async ({ page }) => {
  const pageErrors: string[] = [];
  page.on('pageerror', (error) => pageErrors.push(error.message));
  await page.goto('/');

  const userMessage = page.getByRole('article', { name: 'user message' }).first();
  const botMessage = page.getByRole('article', { name: 'bot message' }).first();
  await expect(userMessage).toContainText('user:');
  await expect(userMessage).toContainText('hello');
  await expect(botMessage).toContainText('bot:');
  await expect(botMessage).toContainText('hi!');
  await expect(page.getByRole('region', { name: 'Next character prediction' })).toContainText('h');
  await expect(page.getByRole('textbox', { name: 'Your message' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Step through reply' })).toBeVisible();
  expect(pageErrors).toEqual([]);
});

test('a known prompt reveals one generated character at a time through newline', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('textbox', { name: 'Your message' }).fill('hello');
  await page.getByRole('button', { name: 'Send message' }).click();

  await expect(page.getByRole('article', { name: 'user message' }).last()).toContainText('hello');
  const reply = page.getByRole('article', { name: 'bot message' }).last();
  await expect(reply).toContainText('bot:');
  const advance = page.getByRole('button', { name: 'Next character' });
  for (const partialReply of ['h', 'hi', 'hi!']) {
    await advance.click();
    await expect(reply.getByRole('paragraph').first()).toContainText(partialReply);
  }

  await advance.click();
  await expect(reply.getByLabel(/chose newline to end this reply/)).toBeVisible();
  await expect(advance).toBeHidden();
});

test('an unfamiliar prompt is identified as a memorized-pattern continuation', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('textbox', { name: 'Your message' }).fill('tell me a story');
  await page.getByRole('button', { name: 'Send message' }).click();

  await expect(page.getByText(/memorized 8 conversations/)).toBeVisible();
  await page.getByRole('button', { name: 'Next character' }).click();
  await expect(page.getByRole('article', { name: 'bot message' }).last()
    .getByRole('region', { name: 'Next character prediction' })).toBeVisible();
});

test('distinguishes the most likely character from the character chosen by sampling', async ({ page }) => {
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await inspector.getByLabel('Decoding strategy').selectOption('sample');
  await inspector.getByLabel('Temperature').fill('1');
  await inspector.getByLabel('Sampling seed').fill('1');
  await inspector.getByRole('button', { name: 'Replay with these settings' }).click();
  await page.getByRole('button', { name: 'Next character' }).click();

  const prediction = page.getByRole('region', { name: 'Next character prediction' });
  await expect(prediction).toContainText('Most likely: h');
  await expect(prediction).toContainText('Chosen: b');
});

test('the chat and model details stack without horizontal scrolling on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');

  const chat = page.getByRole('region', { name: 'Start a conversation' });
  const modelDetails = page.getByRole('complementary', { name: 'Small enough to explore' });
  const chatBox = await chat.boundingBox();
  const detailsBox = await modelDetails.boundingBox();
  const documentWidth = await page.evaluate(() => document.documentElement.scrollWidth);

  expect(chatBox).not.toBeNull();
  expect(detailsBox).not.toBeNull();
  expect(detailsBox!.y).toBeGreaterThan(chatBox!.y);
  expect(documentWidth).toBeLessThanOrEqual(390);
});
