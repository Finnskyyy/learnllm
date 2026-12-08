import { expect, test } from '@playwright/test';

const layerStages = [
  ['normalized-attention', 'Attention normalization'],
  ['query', 'Queries'],
  ['key', 'Keys'],
  ['value', 'Values'],
  ['query-key-products', 'Query · key products'],
  ['raw-scores', 'Raw Q · K sums'],
  ['scaled-scores', 'Scaled scores before masking'],
  ['masked-scores', 'Causal mask'],
  ['attention-weights', 'Attention weights'],
  ['attended-heads', 'Attended heads'],
  ['attention-projection', 'Attention projection'],
  ['attention-residual', 'Attention residual'],
  ['normalized-mlp', 'Feed-forward normalization'],
  ['mlp-pre-activation', 'Feed-forward before ReLU'],
  ['mlp-activation', 'Feed-forward after ReLU'],
  ['mlp-projection', 'Feed-forward projection'],
  ['layer-output', 'Layer output'],
] as const;

function numericValue(text: string | null): number {
  return Number(text);
}

test('inspects each layer intermediate and reconciles allowed and masked attention arithmetic', async ({ page }) => {
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  for (const layer of ['Layer 1', 'Layer 2']) {
    await inspector.getByRole('button', { name: layer }).click();

    const stage = inspector.getByLabel('Layer computation step');
    const heatmap = inspector.getByLabel('Layer value heatmap');
    const cellValue = inspector.getByTestId('layer-heatmap-cell-value');
    const explanation = inspector.getByTestId('layer-stage-explanation');

    for (const [stageId, stageTitle] of layerStages) {
      await stage.selectOption(stageId);
      await expect(inspector.getByTestId('layer-stage-title')).toHaveText(stageTitle);
      await expect(explanation).not.toBeEmpty();
      await expect(heatmap).toBeVisible();
      await expect(cellValue).toHaveText(/^-?\d+\.\d+$/);
    }

    await heatmap.scrollIntoViewIfNeeded();
    await heatmap.click();
    await expect(inspector.getByTestId('layer-heatmap-cell-label'))
      .toHaveText('Context position 9 · Dimension 9');
    await heatmap.focus();
    await heatmap.press('ArrowDown');
    await heatmap.press('ArrowRight');
    await expect(inspector.getByTestId('layer-heatmap-cell-label'))
      .toHaveText('Context position 10 · Dimension 10');
    await expect(cellValue).toHaveText(/^-?\d+\.\d+$/);

    await stage.selectOption('query-key-products');
    for (let head = 0; head < 4; head += 1) {
      await inspector.getByLabel('Attention head').selectOption(String(head));

      await inspector.getByLabel('Query position').selectOption('3');
      await inspector.getByLabel('Key position').selectOption('1');
      await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Allowed');

      const allowedProducts = await inspector.getByTestId('attention-product-component').allTextContents();
      const allowedQueries = await inspector.getByTestId('attention-query-component').allTextContents();
      const allowedKeys = await inspector.getByTestId('attention-key-component').allTextContents();
      expect(allowedProducts).toHaveLength(4);
      allowedProducts.forEach((product, index) => {
        expect(numericValue(allowedQueries[index]!) * numericValue(allowedKeys[index]!))
          .toBeCloseTo(numericValue(product), 6);
      });
      const allowedSum = allowedProducts.reduce((sum, product) => sum + numericValue(product), 0);
      const allowedRawScore = numericValue(await inspector.getByTestId('attention-raw-score').textContent());
      const allowedScaledScore = numericValue(await inspector.getByTestId('attention-scaled-score').textContent());
      expect(allowedSum).toBeCloseTo(allowedRawScore, 6);
      expect(allowedScaledScore).toBeCloseTo(allowedRawScore / 2, 6);
      await expect(inspector.getByTestId('attention-final-score')).toHaveText(/^-?\d+\.\d+$/);
      expect(numericValue(await inspector.getByTestId('attention-probability').textContent()))
        .toBeGreaterThan(0);

      await inspector.getByLabel('Query position').selectOption('1');
      await inspector.getByLabel('Key position').selectOption('2');
      await expect(inspector.getByTestId('attention-mask-status')).toContainText('Masked');
      const maskedProducts = await inspector.getByTestId('attention-product-component').allTextContents();
      const maskedQueries = await inspector.getByTestId('attention-query-component').allTextContents();
      const maskedKeys = await inspector.getByTestId('attention-key-component').allTextContents();
      maskedProducts.forEach((product, index) => {
        expect(numericValue(maskedQueries[index]!) * numericValue(maskedKeys[index]!))
          .toBeCloseTo(numericValue(product), 6);
      });
      const maskedSum = maskedProducts.reduce((sum, product) => sum + numericValue(product), 0);
      const maskedRawScore = numericValue(await inspector.getByTestId('attention-raw-score').textContent());
      const maskedScaledScore = numericValue(await inspector.getByTestId('attention-scaled-score').textContent());
      expect(maskedSum).toBeCloseTo(maskedRawScore, 6);
      expect(maskedScaledScore).toBeCloseTo(maskedRawScore / 2, 6);
      await expect(inspector.getByTestId('attention-final-score')).toHaveText('−∞');
      await expect(inspector.getByTestId('attention-probability')).toHaveText('0.00000000');
    }
  }
});
