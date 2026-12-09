import { expect, test } from '@playwright/test';

const outputStages = [
  'attention-projection',
  'attention-residual',
  'normalized-mlp',
  'mlp-pre-activation',
  'mlp-activation',
  'mlp-projection',
  'layer-output',
] as const;

test('follows a selected position through each layer output step on direct entry', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  await page.getByRole('radio', { name: 'Beginner' }).check();

  const context = page.getByTestId('context-sequence');
  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const stage = inspector.getByLabel('Layer computation step');
  const question = inspector.getByTestId('layer-stage-question');
  const example = inspector.getByTestId('layer-stage-example');
  const cellLabel = inspector.getByTestId('layer-heatmap-cell-label');
  const cellValue = inspector.getByTestId('layer-heatmap-cell-value');

  for (const layer of ['Layer 1', 'Layer 2']) {
    await context.getByRole('button').nth(2).click();
    await inspector.getByRole('button', { name: layer }).click();

    for (const stageId of outputStages) {
      await stage.selectOption(stageId);
      await expect(question).toBeVisible();
      await expect(cellLabel).toContainText(/Context position 3/i);
      if (stageId === 'attention-residual' || stageId === 'layer-output') {
        const operands = inspector.getByTestId('layer-stage-operands');
        await expect(operands).toContainText(/context position 3/i);
        await expect(operands).toContainText(await cellValue.textContent() ?? '');
      } else {
        await expect(example).not.toBeEmpty();
        await expect(example).toContainText(/context position 3/i);
        await expect(example).toContainText(await cellValue.textContent() ?? '');
      }
    }

    await context.getByRole('button').nth(4).click();
    await expect(cellLabel).toContainText(/context position 5/i);
    await expect(inspector.getByTestId('layer-stage-operands')).toContainText(/context position 5/i);
    await expect(inspector.getByTestId('layer-stage-operands')).toContainText(await cellValue.textContent() ?? '');
  }
});
