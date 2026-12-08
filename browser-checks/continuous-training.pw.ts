import { expect, test } from '@playwright/test';

test('worker training stays inspectable, stoppable, and reversible', async ({ page }) => {
  await page.goto('/');

  const training = page.getByRole('region', { name: 'Explore continuous training' });
  await expect(training).toBeVisible();
  await training.getByRole('button', { name: 'Start Adam training' }).click();

  const status = training.getByTestId('training-status');
  await expect(status).toContainText('Training');
  const slider = training.getByLabel('Training snapshot');
  await expect.poll(async () => Number(await slider.getAttribute('max')), {
    timeout: 30_000,
  }).toBeGreaterThanOrEqual(2);

  await training.getByLabel('Gradient matrix').selectOption({ label: 'Block 1 · Query weight' });
  await expect(training.getByRole('application', {
    name: 'Gradient for Block 1 · Query weight',
  })).toBeVisible();
  await expect(training.getByTestId('gradient-heatmap').getByTestId('layer-heatmap-cell-value'))
    .not.toHaveAttribute('data-value', '0');
  await expect(training.getByRole('img', { name: 'Training loss curve' })).toBeVisible();
  await expect(training.getByLabel('Current snapshot loss')).not.toHaveText('—');
  const largestChanges = training.getByRole('region', { name: 'Largest actual weight changes' });
  await expect(largestChanges.getByRole('listitem').first()).toContainText('→');
  await expect(page.getByRole('article', { name: 'bot message' })).toHaveCount(1);
  await expect(page.getByRole('article', { name: 'bot message' }).first()
    .getByRole('paragraph').first()).toHaveText('hi!');
  await expect(page.getByRole('region', { name: 'Trace inspector' }))
    .toContainText('shipped pretrained model');

  const attention = training.getByTestId('attention-heatmap');
  const attentionCanvas = attention.getByRole('application', {
    name: 'Attention weights for layer 1, head 1',
  });

  async function lastPromptAttentionValue() {
    await attentionCanvas.focus();
    for (let row = 0; row < 16; row += 1) await attentionCanvas.press('ArrowDown');
    return attention.getByTestId('layer-heatmap-cell-value').getAttribute('data-value');
  }

  await slider.press('Home');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText('0');
  const initialAttention = await lastPromptAttentionValue();

  await training.getByRole('button', { name: 'Stop Adam training' }).click();
  await expect(status).toContainText('Stopped at step');
  const stoppedStatus = await status.textContent();
  const stoppedStep = Number(stoppedStatus?.match(/Stopped at step (\d+)/)?.[1]);
  expect(Number.isInteger(stoppedStep)).toBe(true);
  await page.waitForTimeout(250);
  await expect(status).toHaveText(stoppedStatus ?? '');
  await expect(training.getByRole('button', { name: 'Start Adam training' })).toBeEnabled();

  await slider.press('End');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText(String(stoppedStep));
  const laterAttention = await lastPromptAttentionValue();
  expect(laterAttention).not.toBe(initialAttention);

  await slider.press('Home');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText('0');
  expect(await lastPromptAttentionValue()).toBe(initialAttention);
  await slider.press('End');
  expect(await lastPromptAttentionValue()).toBe(laterAttention);
});

test('model replacement cancels worker updates and keeps earlier snapshots inspectable', async ({ page }) => {
  await page.goto('/');

  const training = page.getByRole('region', { name: 'Explore continuous training' });
  const walkthrough = page.getByRole('region', { name: 'Watch one weight learn' });
  await training.getByRole('button', { name: 'Start Adam training' }).click();

  const slider = training.getByLabel('Training snapshot');
  await expect.poll(async () => Number(await slider.getAttribute('max')), {
    timeout: 15_000,
  }).toBeGreaterThanOrEqual(1);
  const activeModelStatus = walkthrough.getByRole('status');
  await expect(activeModelStatus).toHaveText(/Active chat model: Adam training · step \d+/);
  const activeDescription = (await activeModelStatus.textContent())?.replace('Active chat model: ', '');
  await expect(walkthrough.getByText(/^Walkthrough computes from:/)).toHaveText(
    `Walkthrough computes from: ${activeDescription}`,
  );

  await walkthrough.getByRole('button', { name: 'Reset to seed 1337' }).click();
  const status = training.getByTestId('training-status');
  await expect(status).toContainText('Training cancelled after step');
  const retainedSliderMaximum = await slider.getAttribute('max');
  expect(Number(retainedSliderMaximum)).toBeGreaterThanOrEqual(1);
  await expect(slider).toHaveAttribute('max', retainedSliderMaximum ?? '0');
  await expect(activeModelStatus).toHaveText('Active chat model: seeded random · seed 1337');
  await expect(walkthrough.getByText(/^Walkthrough computes from:/)).toHaveText(
    'Walkthrough computes from: seeded random · seed 1337',
  );
  await expect(page.getByRole('article', { name: 'bot message' }).first()
    .getByRole('paragraph').first()).toHaveText('hi!');

  const cancelledStatus = await status.textContent();
  await page.waitForTimeout(250);
  await expect(status).toHaveText(cancelledStatus ?? '');
  await expect(slider).toHaveAttribute('max', retainedSliderMaximum ?? '0');
});
