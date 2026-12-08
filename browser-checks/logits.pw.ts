import { expect, test } from '@playwright/test';

test('explains logits and probabilities in both levels and guides the reader from the tour', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await tour.getByRole('button', { name: 'Next' }).click();
  await tour.getByRole('button', { name: 'Next' }).click();
  await tour.getByRole('button', { name: 'Next' }).click();
  await expect(tour.getByRole('heading', { level: 2 })).toHaveText('Probabilities drive selection');
  await expect(tour).toContainText('In Logits, 16 numbers representing the last character the model read');
  await expect(tour).toContainText('dividing that amount by the displayed total gives its chance');
  const advanced = page.getByRole('radio', { name: 'Advanced' });
  await advanced.check();
  await expect(tour).toContainText('p[k] = exp(z[k] / T - m) / S');
  await page.getByRole('radio', { name: 'Beginner' }).check();
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Select token position 2, s' }).click();
  await inspector.getByRole('button', { name: 'Logits' }).click();
  const detail = inspector.getByTestId('station-detail');
  await expect(detail.getByText('Position 1', { exact: true })).toBeVisible();
  await expect(detail.getByTestId('station-explanation'))
    .toContainText('a logit, a score before probabilities');
  const finalValue = detail.getByLabel('Final normalized value for dimension 1', { exact: true });
  const logit = detail.getByLabel('Logit for token ID 1', { exact: true });
  const valueBeforeSwitch = await finalValue.textContent();
  const logitBeforeSwitch = await logit.textContent();

  await advanced.check();
  await expect(detail.getByTestId('station-explanation'))
    .toContainText('W_out with 34 rows and 16 columns');
  await expect(detail.getByText('Position 1', { exact: true })).toBeVisible();
  await expect(finalValue).toHaveText(valueBeforeSwitch ?? '');
  await expect(logit).toHaveText(logitBeforeSwitch ?? '');

  await inspector.getByRole('button', { name: 'Probabilities' }).click();
  await expect(detail.getByText('Position 1', { exact: true })).toBeVisible();
  await expect(detail.getByTestId('station-explanation'))
    .toContainText('For each of 34 token IDs k, let z[k] be its raw logit and T the temperature');
  const probability = detail.getByLabel('Probability for token ID 7', { exact: true });
  const probabilityBeforeSwitch = await probability.textContent();
  await expect(detail.getByLabel('Temperature used for this step', { exact: true })).toHaveText('1.000000000000');

  await page.getByRole('radio', { name: 'Beginner' }).check();
  await expect(detail.getByTestId('station-explanation'))
    .toContainText('Probabilities turn the 34 scores on Logits into chances for the next character');
  await expect(detail.getByTestId('station-explanation'))
    .toContainText('the exponential function, a curve that turns a score into a positive amount');
  await expect(probability).toHaveText(probabilityBeforeSwitch ?? '');
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(detail.getByTestId('station-explanation'))
    .toContainText('p[k] = exp(z[k] / T - m) / S');
  await expect(probability).toHaveText(probabilityBeforeSwitch ?? '');
});

test('shows the final normalized context row that the output projection turns into logits', async ({ page }) => {
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Select token position 2, s' }).click();
  await inspector.getByRole('button', { name: 'Logits' }).click();

  const detail = inspector.getByTestId('station-detail');
  await expect(detail.getByTestId('final-context-position')).toHaveText('Final context position 17');
  await expect(detail.getByLabel('Final normalized value for dimension 1', { exact: true })).toHaveText('0.97629008');
  await expect(detail.getByLabel('Final normalized value for dimension 13', { exact: true })).toHaveText('2.94052658');
  await expect(detail.getByText('The learned output projection applies its weights to this vector, then adds a learned bias to produce each logit.'))
    .toBeVisible();
  await expect(detail.getByLabel('Logit for token ID 1', { exact: true })).toHaveText('2.32837672');
});
