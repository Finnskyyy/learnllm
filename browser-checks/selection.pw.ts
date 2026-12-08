import { expect, test } from '@playwright/test';

test('replays an earlier prediction with its original model after reset', async ({ page }) => {
  await page.goto('/');

  const firstTurn = page.getByTestId('chat-turn').first();
  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const earlierStep = firstTurn.getByRole('button', { name: 'Inspect prediction 2' });

  await earlierStep.click();
  await inspector.getByRole('button', { name: 'Selection' }).click();
  const originalSelection = await inspector.getByTestId('selected-output-value').textContent();
  const originalContext = await inspector.getByTestId('context-sequence').textContent();

  await page.getByRole('button', { name: 'Reset to seed 1337' }).click();
  await earlierStep.click();
  await inspector.getByRole('button', { name: 'Selection' }).click();
  await expect(inspector.getByTestId('context-sequence')).toHaveText(originalContext ?? '');
  await expect(inspector.getByTestId('selected-output-value')).toHaveText(originalSelection ?? '');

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

  const scaledLogit = Number(await detail.getByLabel('Scaled logit for token ID 7').textContent());
  const shiftedExponential = Number(await detail.getByLabel('Shifted exponential for token ID 7').textContent());
  const maximum = Number(await detail.getByLabel('Maximum scaled logit').textContent());
  const normalizationSum = Number(await detail.getByLabel('Sum of shifted exponentials').textContent());
  const probability = Number(await detail.getByLabel('Probability for token ID 7').textContent());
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
  const sampledScaledLogit = Number(await detail.getByLabel('Scaled logit for token ID 7').textContent());
  const sampledShiftedExponential = Number(await detail.getByLabel('Shifted exponential for token ID 7').textContent());
  const sampledMaximum = Number(await detail.getByLabel('Maximum scaled logit').textContent());
  const sampledSum = Number(await detail.getByLabel('Sum of shifted exponentials').textContent());
  const sampledProbability = Number(await detail.getByLabel('Probability for token ID 7').textContent());
  expect(await detail.getByLabel('Temperature used for this step').textContent()).toBe('0.500000000000');
  expect(Math.exp(sampledScaledLogit - sampledMaximum)).toBeCloseTo(sampledShiftedExponential, 10);
  expect(sampledShiftedExponential / sampledSum).toBeCloseTo(sampledProbability, 10);
  await inspector.getByRole('button', { name: 'Selection' }).click();
  const secondSequence = await completeSampledReply();
  expect(firstSequence.length).toBeGreaterThan(0);
  expect(secondSequence).toEqual(firstSequence);
});
