import { expect, test } from '@playwright/test';

const attentionStages = [
  'normalized-attention',
  'query',
  'key',
  'value',
  'attended-heads',
] as const;

test('a beginner can follow selected numbers through attention in both layers', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await page.getByRole('radio', { name: 'Beginner' }).check();

  for (const layer of ['Layer 1', 'Layer 2']) {
    await inspector.getByRole('button', { name: layer }).click();
    const introduction = inspector.getByTestId('layer-block-introduction');
    const stage = inspector.getByLabel('Layer computation step');
    const example = inspector.getByTestId('attention-stage-example');

    await expect(introduction).not.toBeEmpty();

    for (const stageId of attentionStages) {
      await stage.selectOption(stageId);
      const selectedCell = await inspector.getByTestId('layer-heatmap-cell-label').textContent();
      const selectedValue = await inspector.getByTestId('layer-heatmap-cell-value').textContent();

      await expect(example).toBeVisible();
      await expect(example).toContainText(selectedCell ?? '');
      await expect(example).toContainText(selectedValue ?? '');
    }
  }
});
