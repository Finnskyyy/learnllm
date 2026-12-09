import { expect, test } from './fixtures.js';

test('explains selection before and after the first emitted character in both levels', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('textbox', { name: 'Your message' }).fill('hello');
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Selection' }).click();
  const detail = inspector.getByTestId('station-detail');
  const explanation = detail.getByTestId('station-explanation');
  const selection = detail.getByTestId('selected-output-value');
  await expect(explanation).toContainText(/^How does the model pick its next character\?/);
  await expect(selection).toContainText('No character has been emitted');
  await expect(explanation).toContainText('“Most likely” shows the character with the highest chance, not an emitted choice');
  const selectionBeforeSwitch = await selection.textContent();
  const methodBeforeSwitch = await detail.locator('.selection-method').textContent();

  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(explanation).toContainText('No token has been selected yet');
  await expect(selection).toHaveText(selectionBeforeSwitch ?? '');
  await expect(detail.locator('.selection-method')).toHaveText(methodBeforeSwitch ?? '');

  await page.getByRole('button', { name: 'Next character' }).click();
  await expect(selection).toContainText('Generated next character: h');
  await expect(explanation).toContainText('The recorded step selected “h”');
  const emittedSelection = await selection.textContent();
  await page.getByRole('radio', { name: 'Beginner' }).check();
  await expect(explanation).toContainText(/^How does the model pick its next character\?/);
  await expect(explanation).toContainText('The recorded prediction chose “h”');
  await expect(selection).toHaveText(emittedSelection ?? '');
});

test('follows the recorded choice from its last-position score through its chance', async ({ page }) => {
  await page.goto('/');

  const firstTurn = page.getByTestId('chat-turn').first();
  await firstTurn.getByRole('button', { name: 'Inspect prediction 1' }).click();
  const chatExplanation = firstTurn.getByRole('region', { name: 'Chat learning explanation' });

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const detail = inspector.getByTestId('station-detail');
  await inspector.getByRole('button', { name: 'Selection' }).click();
  const selection = detail.getByTestId('selected-output-value');
  const tokenId = await selection.getAttribute('data-token-id');
  expect(tokenId).not.toBeNull();
  const trace = detail.getByTestId('candidate-trace');

  await inspector.getByRole('button', { name: 'Logits' }).click();
  const logitRow = detail.locator('[data-testid="trace-distribution-value"][data-candidate="traced"]');
  await expect(logitRow).toHaveAttribute('data-token-id', tokenId!);
  const logit = await logitRow.getByLabel(`Logit for token ID ${tokenId}`, { exact: true }).textContent();
  await expect(trace).toContainText(`score before chances (logit) ${logit}`);
  await expect(chatExplanation).toContainText(`score before chances (logit) of ${logit}`);

  await inspector.getByRole('button', { name: 'Probabilities' }).click();
  const probabilityRow = detail.locator('[data-testid="trace-distribution-value"][data-candidate="traced"]');
  await expect(probabilityRow).toHaveAttribute('data-token-id', tokenId!);
  const probability = await probabilityRow.getByLabel(`Probability for token ID ${tokenId}`, { exact: true }).textContent();
  await expect(trace).toContainText(`chance ${probability}`);
  await expect(chatExplanation).toContainText(`chance of ${probability}`);

  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(selection).toContainText(`score before chances (logit) ${logit}`);
  await expect(selection).toContainText(`Probability ${probability}`);
});

test('shows a lower-chance sampled choice in chat and adds it to the next context', async ({ page }) => {
  await page.goto('/');
  const tour = page.getByRole('region', { name: 'First-visit tour' });
  if (await tour.isVisible()) await tour.getByRole('button', { name: 'Dismiss tour' }).click();

  const firstTurn = page.getByTestId('chat-turn').first();
  const currentExplanation = firstTurn.getByRole('region', { name: 'Chat learning explanation' });
  await expect(currentExplanation).toContainText('score before chances (logit)');
  await expect(currentExplanation).toContainText('chance');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await inspector.getByLabel('Decoding strategy').selectOption('sample');
  await inspector.getByLabel('Temperature').fill('1');
  await inspector.getByLabel('Sampling seed').fill('1');
  await inspector.getByRole('button', { name: 'Replay with these settings' }).click();
  await page.getByRole('button', { name: 'Next character' }).click();

  const replay = page.getByTestId('chat-turn').last();
  const replayExplanation = replay.getByRole('region', { name: 'Chat learning explanation' });
  await expect(replayExplanation).toContainText('“b” (token ID 1)');
  await expect(replayExplanation).toContainText('chose a lower-probability character');
  const sampledCandidate = replay.locator('[data-testid="prediction-candidate"][data-token-id="1"]');
  await expect(sampledCandidate).toHaveCount(1);

  const detail = inspector.getByTestId('station-detail');
  const selectedOutput = detail.getByTestId('selected-output-value');
  const firstChoiceId = await selectedOutput.getAttribute('data-token-id');
  await expect(firstChoiceId).toBe('1');

  await inspector.getByRole('button', { name: 'Logits' }).click();
  const logitRow = detail.locator('[data-testid="trace-distribution-value"][data-candidate="traced"]');
  await expect(logitRow).toHaveAttribute('data-token-id', firstChoiceId!);
  const logit = await logitRow.getByLabel(`Logit for token ID ${firstChoiceId}`, { exact: true }).textContent();
  await expect(replayExplanation).toContainText(`score before chances (logit) of ${logit}`);

  await inspector.getByRole('button', { name: 'Probabilities' }).click();
  const probabilityRow = detail.locator('[data-testid="trace-distribution-value"][data-candidate="traced"]');
  await expect(probabilityRow).toHaveAttribute('data-token-id', firstChoiceId!);
  const probability = await probabilityRow.getByLabel(`Probability for token ID ${firstChoiceId}`, { exact: true }).textContent();
  await expect(replayExplanation).toContainText(`chance of ${probability}`);

  await inspector.getByRole('button', { name: 'Selection' }).click();
  const candidateTrace = detail.getByTestId('candidate-trace');
  await expect(candidateTrace).toContainText('chose a lower-probability character');
  await expect(selectedOutput).toContainText(`score before chances (logit) ${logit}`);
  await expect(selectedOutput).toContainText(`Probability ${probability}`);

  await page.getByRole('button', { name: 'Next character' }).click();
  const context = inspector.getByTestId('context-sequence');
  await expect(context.getByRole('button').last()).toHaveAttribute('data-token-id', firstChoiceId!);

  await page.goto('/');
  const repeatTour = page.getByRole('region', { name: 'First-visit tour' });
  if (await repeatTour.isVisible()) await repeatTour.getByRole('button', { name: 'Dismiss tour' }).click();
  const repeatInspector = page.getByRole('region', { name: 'Trace inspector' });
  await repeatInspector.getByRole('button', { name: 'Selection' }).click();
  await repeatInspector.getByLabel('Decoding strategy').selectOption('sample');
  await repeatInspector.getByLabel('Temperature').fill('1');
  await repeatInspector.getByLabel('Sampling seed').fill('1');
  await repeatInspector.getByRole('button', { name: 'Replay with these settings' }).click();
  await page.getByRole('button', { name: 'Next character' }).click();
  await expect(repeatInspector.getByTestId('selected-output-value')).toHaveAttribute('data-token-id', '1');
});

test('replays an earlier prediction with its original model after reset', async ({ page }) => {
  await page.goto('/');

  const firstTurn = page.getByTestId('chat-turn').first();
  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const earlierStep = firstTurn.getByRole('button', { name: 'Inspect prediction 2' });

  await earlierStep.click();
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(inspector.locator('.inspector-model-info').getByText('shipped pretrained model')).toBeVisible();
  const originalSelection = await inspector.getByTestId('selected-output-value').textContent();
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(inspector.getByTestId('station-explanation'))
    .toContainText('saved model, context, and decoding settings for this inspected prediction');
  const originalMethod = await inspector.locator('.selection-method').textContent();
  const originalContext = await inspector.getByTestId('context-sequence').textContent();

  await page.getByRole('button', { name: 'Reset to seed 1337' }).click();
  await expect(inspector.locator('.inspector-model-info').getByText('seeded random · seed 1337')).toBeVisible();
  await earlierStep.click();
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(inspector.locator('.inspector-model-info').getByText('shipped pretrained model')).toBeVisible();
  await expect(inspector.getByTestId('context-sequence')).toHaveText(originalContext ?? '');
  await expect(inspector.getByTestId('selected-output-value')).toHaveText(originalSelection ?? '');
  await expect(inspector.locator('.selection-method')).toHaveText(originalMethod ?? '');
  await expect(inspector.getByTestId('station-explanation'))
    .toContainText('saved model, context, and decoding settings for this inspected prediction');

  await page.getByRole('button', { name: 'SGD update', exact: true }).click();
  await earlierStep.click();
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(inspector.getByTestId('selected-output-value')).toHaveText(originalSelection ?? '');
});

test('exposes the recorded softmax arithmetic and reproduces seeded sampling', async ({ page }) => {
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Probabilities' }).click();
  const detail = inspector.getByTestId('station-detail');
  await expect(detail.getByTestId('trace-distribution-value')).toHaveCount(34);

  const rawLogit = Number(await detail.getByLabel('Raw logit for token ID 7').textContent());
  const scaledLogit = Number(await detail.getByLabel('Scaled logit for token ID 7').textContent());
  const shiftedExponential = Number(await detail.getByLabel('Shifted exponential for token ID 7').textContent());
  const maximum = Number(await detail.getByLabel('Maximum scaled logit').textContent());
  const normalizationSum = Number(await detail.getByLabel('Sum of shifted exponentials').textContent());
  const probability = Number(await detail.getByLabel('Probability for token ID 7').textContent());
  const temperature = Number(await detail.getByLabel('Temperature used for this step').textContent());
  expect(rawLogit / temperature).toBeCloseTo(scaledLogit, 10);
  expect(Math.exp(scaledLogit - maximum)).toBeCloseTo(shiftedExponential, 10);
  expect(shiftedExponential / normalizationSum).toBeCloseTo(probability, 10);

  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(inspector.getByText('Greedy decoding · seed 1 · temperature 1')).toBeVisible();
  await inspector.getByLabel('Decoding strategy').selectOption('sample');
  await inspector.getByLabel('Temperature').fill('0.5');
  await inspector.getByLabel('Sampling seed').fill('2026');
  const replay = inspector.getByRole('button', { name: 'Replay with these settings' });

  async function completeSampledReply(): Promise<string[]> {
    await replay.click();
    const sampledTurn = page.getByTestId('chat-turn').last();
    const next = page.getByRole('button', { name: 'Next character' });
    for (let count = 0; count < 64 && await next.isVisible(); count += 1) {
      await next.click();
    }
    await expect(next).toBeHidden();
    return sampledTurn.getByRole('button', { name: /^Inspect prediction / }).evaluateAll((buttons) => (
      buttons.map((button) => button.getAttribute('aria-label') ?? '')
    ));
  }

  const firstSequence = await completeSampledReply();
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(inspector.getByText('Seeded sampling · seed 2026 · temperature 0.5')).toBeVisible();
  await inspector.getByRole('button', { name: 'Probabilities' }).click();
  const sampledRawLogit = Number(await detail.getByLabel('Raw logit for token ID 7').textContent());
  const sampledScaledLogit = Number(await detail.getByLabel('Scaled logit for token ID 7').textContent());
  const sampledShiftedExponential = Number(await detail.getByLabel('Shifted exponential for token ID 7').textContent());
  const sampledMaximum = Number(await detail.getByLabel('Maximum scaled logit').textContent());
  const sampledSum = Number(await detail.getByLabel('Sum of shifted exponentials').textContent());
  const sampledProbability = Number(await detail.getByLabel('Probability for token ID 7').textContent());
  const sampledTemperature = Number(await detail.getByLabel('Temperature used for this step').textContent());
  expect(sampledTemperature).toBe(0.5);
  expect(sampledRawLogit / sampledTemperature).toBeCloseTo(sampledScaledLogit, 10);
  expect(Math.exp(sampledScaledLogit - sampledMaximum)).toBeCloseTo(sampledShiftedExponential, 10);
  expect(sampledShiftedExponential / sampledSum).toBeCloseTo(sampledProbability, 10);
  await inspector.getByRole('button', { name: 'Selection' }).click();
  const secondSequence = await completeSampledReply();
  expect(firstSequence.length).toBeGreaterThan(0);
  expect(secondSequence).toEqual(firstSequence);
});
