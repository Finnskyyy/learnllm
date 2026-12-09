import { expect, test } from './fixtures.js';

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

test('switches chat explanations without changing the reply and shares the level with the tour', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');

  const levelControl = page.getByRole('group', { name: 'Explanation level' });
  const beginner = levelControl.getByRole('radio', { name: 'Beginner' });
  const advanced = levelControl.getByRole('radio', { name: 'Advanced' });
  const tour = page.getByRole('region', { name: 'First-visit tour' });

  await expect(beginner).toBeChecked();
  await expect(tour).toBeHidden();
  await page.getByRole('button', { name: 'Read the introduction' }).click();
  const exampleReply = page.getByRole('article', { name: 'bot message' }).first();
  const exampleExplanation = exampleReply.getByRole('region', { name: 'Chat learning explanation' });
  const examplePrediction = exampleReply.getByRole('region', { name: 'Next character prediction' });
  const examplePredictionBeforeSwitch = await examplePrediction.innerText();
  await expect(exampleExplanation).toContainText('The prediction panel shows the choices for this step');
  await expect(tour.getByText(/A language model practices on examples of text/)).toBeVisible();
  await beginner.focus();
  await beginner.press('ArrowRight');
  await expect(advanced).toBeChecked();
  await expect(exampleExplanation).toContainText('softmax converts those scores to probabilities');
  await expect.poll(() => examplePrediction.innerText()).toBe(examplePredictionBeforeSwitch);
  await expect(tour.getByText(/A language model learns patterns by training/)).toBeVisible();

  for (const viewport of [{ width: 390, height: 844 }, { width: 1280, height: 900 }]) {
    await page.setViewportSize(viewport);
    await page.getByRole('region', { name: 'Trace inspector' }).scrollIntoViewIfNeeded();
    const levelBounds = await levelControl.boundingBox();
    const tourBounds = await tour.boundingBox();
    expect(levelBounds).not.toBeNull();
    expect(tourBounds).not.toBeNull();
    expect(levelBounds!.y).toBeGreaterThanOrEqual(0);
    expect(levelBounds!.y + levelBounds!.height).toBeLessThan(viewport.height);
    expect(tourBounds!.y).toBeGreaterThan(levelBounds!.y + levelBounds!.height);
  }

  await page.evaluate(() => window.scrollTo(0, 0));
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await beginner.check();
  await page.getByRole('textbox', { name: 'Your message' }).fill('hello');
  await page.getByRole('button', { name: 'Send message' }).click();

  const reply = page.getByRole('article', { name: 'bot message' }).last();
  const explanation = reply.getByRole('region', { name: 'Chat learning explanation' });
  const advance = page.getByRole('button', { name: 'Next character' });
  await expect(advance).toBeVisible();
  await expect(reply.getByRole('paragraph').first()).toHaveText('');
  await expect(explanation).toContainText('No character has been emitted yet');

  await beginner.focus();
  await beginner.press('ArrowRight');
  await expect(advanced).toBeChecked();
  await expect(reply.getByRole('paragraph').first()).toHaveText('');
  await expect(explanation).toContainText('34-character vocabulary');

  await advance.click();
  await expect(reply.getByRole('paragraph').first()).toHaveText('h');
  const prediction = reply.getByRole('region', { name: 'Next character prediction' });
  const predictionBeforeSwitch = await prediction.innerText();
  await expect(explanation).toContainText('chosen character');

  await beginner.check();
  await expect(reply.getByRole('paragraph').first()).toHaveText('h');
  await expect.poll(() => prediction.innerText()).toBe(predictionBeforeSwitch);
  await expect(explanation).toContainText('For the next step, it joins the text the model can read');

  await advance.click();
  await expect(reply.getByRole('paragraph').first()).toHaveText('hi');
  await advance.click();
  await expect(reply.getByRole('paragraph').first()).toHaveText('hi!');
  await advance.click();
  await expect(reply.getByLabel(/chose newline to end this reply/)).toBeVisible();
  await expect(explanation).toContainText('chose the end-of-reply newline');
  await expect(advance).toBeHidden();

  await reply.getByRole('button', { name: 'Step through reply' }).click();
  const replay = page.getByRole('article', { name: 'bot message' }).last();
  await expect(replay.getByRole('paragraph').first()).toHaveText('');
  await expect(replay.getByRole('region', { name: 'Chat learning explanation' }))
    .toContainText('No character has been emitted yet');
  await expect(beginner).toBeChecked();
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

test('keeps chat explanations with the inspected turn and states the real context and logits path', async ({ page }) => {
  await page.goto('/');

  const firstReply = page.getByRole('article', { name: 'bot message' }).first();
  await expect(firstReply.getByRole('region', { name: 'Chat learning explanation' })).toBeVisible();

  await page.getByRole('textbox', { name: 'Your message' }).fill('a'.repeat(70));
  await page.getByRole('button', { name: 'Send message' }).click();

  await expect(firstReply.getByRole('region', { name: 'Chat learning explanation' })).toHaveCount(0);
  await expect(firstReply).toContainText('Select an Inspect prediction control');

  const secondReply = page.getByRole('article', { name: 'bot message' }).last();
  const explanation = secondReply.getByRole('region', { name: 'Chat learning explanation' });
  await expect(explanation).toContainText('No character has been emitted yet');
  await page.getByRole('button', { name: 'Next character' }).click();
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(explanation).toContainText('latest 64 supported characters');
  await expect(explanation).toContainText('final normalization');
  await expect(explanation).toContainText('learned output projection');
  await expect(explanation).not.toContainText('transformer blocks assign a logit');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Logits' }).click();
  const detail = inspector.getByTestId('station-detail');
  await expect(detail.getByTestId('final-context-position')).toHaveText('Final context position 64');
  await expect(detail.getByText('The learned output projection applies its weights to this vector, then adds a learned bias to produce each logit.'))
    .toBeVisible();

  await firstReply.getByRole('button', { name: 'Inspect prediction 1' }).click();
  await expect(firstReply.getByRole('region', { name: 'Next character prediction' })).toBeVisible();
  await expect(firstReply.getByRole('region', { name: 'Chat learning explanation' }))
    .toContainText('latest 64 supported characters');
  await expect(secondReply).toContainText('Select an Inspect prediction control');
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
