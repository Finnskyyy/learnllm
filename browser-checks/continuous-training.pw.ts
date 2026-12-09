import { expect, openStationTour, test } from './fixtures.js';

test('continuous training explains its tour and snapshot readouts at both levels', async ({ page }) => {
  await page.goto('/');

  const tour = await openStationTour(page);
  for (let step = 0; step < 5; step += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }
  await expect(tour).toContainText('What changes after repeated practice?');
  await expect(tour).toContainText('saves snapshots along the way');
  await expect(tour).toContainText('Step 0 starting copy');
  await expect(tour).toContainText('“user: hello / bot:”');

  const training = page.getByRole('region', { name: 'Explore continuous training' });
  const overview = training.getByTestId('continuous-overview-explanation');
  const snapshot = training.getByTestId('continuous-snapshot-explanation');
  const loss = training.getByTestId('continuous-loss-explanation');
  const gradients = training.getByTestId('continuous-gradient-explanation');
  const changes = training.getByTestId('continuous-changes-explanation');
  const attentionExplanation = training.getByTestId('continuous-attention-explanation');

  await expect(overview).toContainText('What does repeated practice change?');
  await expect(snapshot).toContainText('What can I inspect before practice starts?');
  await expect(loss).toContainText('What does loss tell me?');
  await expect(gradients).toContainText('What would one cell in this grid tell me?');
  await expect(changes).toContainText('What has training changed?');
  await expect(attentionExplanation).toContainText('What does this grid show about the saved model?');
  await expect(overview).toContainText('Adam (adaptive moment estimation)');
  await expect(snapshot).toContainText('No training snapshot exists yet');
  await expect(loss).toContainText('No loss has been measured yet');
  await expect(gradients).toContainText('No gradient matrix has been captured yet');
  await expect(changes).toContainText('No weight changes can be compared yet');
  await expect(attentionExplanation).toContainText('current active model');

  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(tour).toContainText('every 20 updates');
  await expect(tour).toContainText('per-weight derivatives');
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await expect(overview).toContainText('gradient moments');
  await expect(snapshot).toContainText('Step 0');
  await expect(loss).toContainText('276 shifted targets');
  await expect(gradients).toContainText('partial derivative');
  await expect(changes).toContainText('captured at worker start');
  await expect(attentionExplanation).toContainText('17 × 17');
});

test('worker training stays inspectable, stoppable, and reversible', async ({ page }) => {
  await page.goto('/');

  const training = page.getByRole('region', { name: 'Explore continuous training' });
  await expect(training).toBeVisible();
  const snapshot = training.getByTestId('continuous-snapshot-explanation');
  const loss = training.getByTestId('continuous-loss-explanation');
  const changes = training.getByTestId('continuous-changes-explanation');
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
    for (let column = 0; column < 16; column += 1) await attentionCanvas.press('ArrowRight');
    await expect(attention.getByTestId('layer-heatmap-cell-label'))
      .toHaveText('query token 17 · key token 17');
    const value = await attention.getByTestId('layer-heatmap-cell-value').getAttribute('data-value');
    expect(Number(value)).toBeGreaterThanOrEqual(0);
    expect(Number(value)).toBeLessThanOrEqual(1);
    return value;
  }

  await slider.press('Home');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText('0');
  const initialGradient = await training.getByTestId('gradient-heatmap')
    .getByTestId('layer-heatmap-cell-value').getAttribute('data-value');
  const initialAttention = await lastPromptAttentionValue();

  await training.getByRole('button', { name: 'Stop Adam training' }).click();
  await expect(status).toContainText('Stopped at step');
  const stoppedStatus = await status.textContent();
  const stoppedStep = Number(stoppedStatus?.match(/Stopped at step (\d+)/)?.[1]);
  expect(Number.isInteger(stoppedStep)).toBe(true);
  await page.waitForTimeout(250);
  await expect(status).toHaveText(stoppedStatus ?? '');
  await expect(training.getByRole('button', { name: 'Start Adam training' })).toBeEnabled();

  await slider.press('Home');
  const baselineLoss = await training.getByLabel('Current snapshot loss').textContent();
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText('0');
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(training.getByTestId('continuous-snapshot-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-loss-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-gradient-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-changes-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-attention-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText('0');
  await expect(training.getByLabel('Current snapshot loss')).toHaveText(baselineLoss ?? '');
  await expect(status).toHaveText(stoppedStatus ?? '');
  await expect(training.getByRole('button', { name: 'Start Adam training' })).toBeEnabled();
  await expect(training.getByRole('button', { name: 'Stop Adam training' })).toBeDisabled();
  await page.getByRole('radio', { name: 'Beginner' }).check();
  await expect(training.getByTestId('continuous-snapshot-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-loss-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-gradient-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-changes-explanation')).toContainText('Step 0');
  await expect(training.getByTestId('continuous-attention-explanation')).toContainText('Step 0');

  await slider.press('End');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText(String(stoppedStep));
  const latestLoss = await training.getByLabel('Current snapshot loss').textContent();
  const latestGradient = await training.getByTestId('gradient-heatmap')
    .getByTestId('layer-heatmap-cell-value').getAttribute('data-value');
  const latestChange = largestChanges.getByRole('listitem').first();
  const latestChangeName = (await latestChange.locator('span').textContent())?.replace(/^\d+\.\s*/, '');
  const latestChangeValues = (await latestChange.locator('code').textContent()) ?? '';
  const changeValues = latestChangeValues.match(/(-?\d+\.\d+) → (-?\d+\.\d+) \(([+-]?\d+\.\d+)\)/);
  expect(changeValues).not.toBeNull();
  expect(latestLoss).not.toBe(baselineLoss);
  expect(latestGradient).not.toBe(initialGradient);
  await expect(loss).toContainText(`At selected Step ${stoppedStep}`);
  await expect(loss).toContainText(baselineLoss ?? '');
  await expect(loss).toContainText(latestLoss ?? '');
  await expect(changes).toContainText(latestChangeName ?? '');
  for (const value of changeValues!.slice(1)) await expect(changes).toContainText(value!);
  await expect(snapshot).toContainText(`Step ${stoppedStep}`);
  const laterAttention = await lastPromptAttentionValue();
  expect(laterAttention).not.toBe(initialAttention);

  await slider.press('Home');
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText('0');
  expect(await lastPromptAttentionValue()).toBe(initialAttention);
  await slider.press('End');
  expect(await lastPromptAttentionValue()).toBe(laterAttention);

  await slider.press('ArrowLeft');
  const earlierStep = Number(await training.getByTestId('selected-snapshot-step').textContent());
  expect(earlierStep).toBeLessThan(stoppedStep);
  const earlierLoss = await training.getByLabel('Current snapshot loss').textContent();
  const earlierGradient = await training.getByTestId('gradient-heatmap')
    .getByTestId('layer-heatmap-cell-value').getAttribute('data-value');
  const earlierAttention = await lastPromptAttentionValue();
  const selectedMatrix = await training.getByLabel('Gradient matrix').inputValue();
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(training.getByTestId('continuous-snapshot-explanation'))
    .toContainText(`selected Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-loss-explanation'))
    .toContainText(`selected Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-gradient-explanation'))
    .toContainText(`selected Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-changes-explanation'))
    .toContainText(`Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-attention-explanation'))
    .toContainText(`Step ${earlierStep}`);
  await expect(training.getByTestId('selected-snapshot-step')).toHaveText(String(earlierStep));
  await expect(training.getByLabel('Current snapshot loss')).toHaveText(earlierLoss ?? '');
  await expect(training.getByLabel('Gradient matrix')).toHaveValue(selectedMatrix);
  await expect(training.getByTestId('gradient-heatmap').getByTestId('layer-heatmap-cell-value'))
    .toHaveAttribute('data-value', earlierGradient ?? '');
  expect(await lastPromptAttentionValue()).toBe(earlierAttention);
  await expect(status).toHaveText(stoppedStatus ?? '');
  await page.waitForTimeout(250);
  await expect(status).toHaveText(stoppedStatus ?? '');
  await expect(training.getByRole('button', { name: 'Start Adam training' })).toBeEnabled();
  await expect(training.getByRole('button', { name: 'Stop Adam training' })).toBeDisabled();
  await page.getByRole('radio', { name: 'Beginner' }).check();
  await expect(training.getByTestId('continuous-snapshot-explanation'))
    .toContainText(`Step ${earlierStep} is a saved model`);
  await expect(training.getByTestId('continuous-loss-explanation'))
    .toContainText(`At selected Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-gradient-explanation'))
    .toContainText(`At selected Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-changes-explanation'))
    .toContainText(`by Step ${earlierStep}`);
  await expect(training.getByTestId('continuous-attention-explanation'))
    .toContainText(`At Step ${earlierStep}`);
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
  const activeModelStatus = walkthrough.getByRole('status').first();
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
