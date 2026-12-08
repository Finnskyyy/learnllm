import { expect, test } from '@playwright/test';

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
