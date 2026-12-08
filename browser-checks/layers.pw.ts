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

const attentionStages = layerStages.slice(0, 9);
const laterLayerStages = layerStages.slice(9);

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

test('explains the first nine operations at both levels and keeps the selected attention trace', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await expect(page.getByRole('radio', { name: 'Beginner' })).toBeChecked();

  for (const layer of ['Layer 1', 'Layer 2']) {
    await inspector.getByRole('button', { name: layer }).click();
    await page.getByRole('radio', { name: 'Beginner' }).check();
    await expect(inspector.getByRole('button', { name: layer })).toHaveAttribute('aria-pressed', 'true');
    const stage = inspector.getByLabel('Layer computation step');
    const explanation = inspector.getByTestId('layer-stage-explanation');
    const blockIntroduction = inspector.getByTestId('layer-block-introduction');
    const cellLabel = inspector.getByTestId('layer-heatmap-cell-label');
    const cellValue = inspector.getByTestId('layer-heatmap-cell-value');

    if (layer === 'Layer 1') {
      await expect(blockIntroduction).toContainText('token vector added to its learned position vector');
    } else {
      await expect(blockIntroduction).toContainText('outputs of Layer 1');
    }

    await inspector.getByLabel('Attention head').selectOption('1');
    await inspector.getByLabel('Query position').selectOption({ label: '3' });
    await inspector.getByLabel('Key position').selectOption({ label: '1' });

    for (const [stageId, stageTitle] of attentionStages) {
      await stage.selectOption(stageId);
      await expect(inspector.getByTestId('layer-stage-title')).toHaveText(stageTitle);
      await expect(explanation).not.toBeEmpty();
      await expect(inspector.getByTestId('layer-stage-cell-context')).toContainText(await cellLabel.textContent() ?? '');
      await expect(inspector.getByTestId('layer-stage-cell-context')).toContainText(await cellValue.textContent() ?? '');

      const beginnerCopy = await explanation.textContent();
      await page.getByRole('radio', { name: 'Advanced' }).check();
      const advancedCopy = await explanation.textContent();
      expect(advancedCopy, `${layer} ${stageId} advanced explanation`).not.toBe(beginnerCopy);
      await expect(advancedCopy ?? '').not.toBe('');
      if (stageId === 'normalized-attention') {
        if (layer === 'Layer 1') {
          await expect(blockIntroduction).toContainText('context-length × 16 embedding matrix');
        } else {
          await expect(blockIntroduction).toContainText('Layer 1’s context-length × 16 output matrix');
        }
      }
      await expect(inspector.getByLabel('Layer computation step')).toHaveValue(stageId);
      await expect(inspector.getByLabel('Attention head')).toHaveValue('1');
      await expect(inspector.getByLabel('Query position').locator('option:checked')).toHaveText('3');
      await expect(inspector.getByLabel('Key position').locator('option:checked')).toHaveText('1');
      await page.getByRole('radio', { name: 'Beginner' }).check();
    }

    await stage.selectOption('query-key-products');
    const products = await inspector.getByTestId('attention-product-component').allTextContents();
    const rawScore = await inspector.getByTestId('attention-raw-score').textContent();
    const scaledScore = await inspector.getByTestId('attention-scaled-score').textContent();
    await page.getByRole('radio', { name: 'Advanced' }).check();
    const productExplanation = await inspector.getByTestId('attention-stage-example').textContent() ?? '';
    for (const product of products) expect(productExplanation).toContain(product);
    expect(productExplanation).toContain(rawScore ?? '');
    expect(productExplanation).toContain(scaledScore ?? '');
    await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Allowed');
    await expect(inspector.getByTestId('attention-probability')).not.toHaveText('0.00000000');

    await stage.selectOption('masked-scores');
    await inspector.getByLabel('Query position').selectOption({ label: '1' });
    await inspector.getByLabel('Key position').selectOption({ label: '2' });
    await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Masked (future position)');
    await expect(inspector.getByTestId('attention-final-score')).toHaveText('−∞');
    await expect(inspector.getByTestId('attention-probability')).toHaveText('0.00000000');
    const heatmap = inspector.getByLabel('Layer value heatmap');
    await heatmap.focus();
    await heatmap.press('ArrowDown');
    await heatmap.press('ArrowRight');
    const maskedCellLabel = await cellLabel.textContent();
    const maskedCellValue = await cellValue.textContent();
    await expect(inspector.getByTestId('layer-stage-cell-context')).toContainText(maskedCellLabel ?? '');
    await expect(inspector.getByTestId('layer-stage-cell-context')).toContainText(maskedCellValue ?? '');
    await page.getByRole('radio', { name: 'Beginner' }).check();
    const beginnerMaskCopy = await inspector.locator('.layer-stage-summary').textContent() ?? '';
    expect(beginnerMaskCopy.toLowerCase()).toMatch(/future|later/);
    expect(beginnerMaskCopy.toLowerCase()).toMatch(/give away|answer/);
    await page.getByRole('radio', { name: 'Advanced' }).check();
    const advancedMaskCopy = await inspector.locator('.layer-stage-summary').textContent() ?? '';
    expect(advancedMaskCopy).toContain('−∞');
    expect(advancedMaskCopy).toContain('0.00000000');
    await expect(inspector.getByRole('button', { name: layer })).toHaveAttribute('aria-pressed', 'true');
    await expect(stage).toHaveValue('masked-scores');
    await expect(inspector.getByLabel('Attention head')).toHaveValue('1');
    await expect(inspector.getByLabel('Query position').locator('option:checked')).toHaveText('2');
    await expect(inspector.getByLabel('Key position').locator('option:checked')).toHaveText('3');
    await expect(cellLabel).toHaveText(maskedCellLabel ?? '');
    await expect(cellValue).toHaveText(maskedCellValue ?? '');
  }
});

test('explains every later layer operation in both blocks and preserves live residual operands', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();
  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const stage = inspector.getByLabel('Layer computation step');
  const explanation = inspector.getByTestId('layer-stage-explanation');
  const cellLabel = inspector.getByTestId('layer-heatmap-cell-label');
  const cellValue = inspector.getByTestId('layer-heatmap-cell-value');

  for (const layer of ['Layer 1', 'Layer 2']) {
    await inspector.getByRole('button', { name: layer }).click();
    for (const level of ['Beginner', 'Advanced']) {
      await page.getByRole('radio', { name: level }).check();
      for (const [stageId, stageTitle] of laterLayerStages) {
        await stage.selectOption(stageId);
        await expect(inspector.getByTestId('layer-stage-title')).toHaveText(stageTitle);
        await expect(explanation).not.toBeEmpty();
        await expect(inspector.getByTestId('layer-stage-cell-context'))
          .toContainText(await cellLabel.textContent() ?? '');
        await expect(inspector.getByTestId('layer-stage-cell-context'))
          .toContainText(await cellValue.textContent() ?? '');

        if (stageId === 'attention-residual' || stageId === 'layer-output') {
          const operands = inspector.getByTestId('layer-stage-operands');
          await expect(operands).toBeVisible();
          const equation = await operands.textContent() ?? '';
          if (stageId === 'attention-residual') {
            expect(equation).toMatch(/block input|blockInput/);
            expect(equation).toMatch(/attention projection|attentionProjection/);
          } else {
            expect(equation).toMatch(/attention residual|attentionResidual/);
            expect(equation).toMatch(/feed-forward projection|mlpProjection/);
          }
          const values = [...equation.matchAll(/-?\d+\.\d{8}/g)].map(([value]) => Number(value));
          expect(values, `${layer} ${level} ${stageId} shows both operands and its result`).toHaveLength(3);
          expect(values[0]! + values[1]!).toBeCloseTo(values[2]!, 7);
          expect(equation).toContain(await cellValue.textContent() ?? '');
        }
        if (stageId === 'layer-output') {
          const destination = inspector.getByTestId('layer-stage-destination');
          if (layer === 'Layer 1') await expect(destination).toContainText('Layer 2');
          else {
            await expect(destination).toContainText(/final (layer )?normalization/i);
            await expect(destination).toContainText(/next[- ]character/);
          }
        }

        const copyForLevel = await explanation.textContent();
        await expect(inspector.getByRole('button', { name: layer })).toHaveAttribute('aria-pressed', 'true');
        if (level === 'Advanced') {
          expect(copyForLevel).not.toBe('');
        } else {
          await page.getByRole('radio', { name: 'Advanced' }).check();
          expect(await explanation.textContent(), `${layer} ${stageId} has level-specific text`).not.toBe(copyForLevel);
          await page.getByRole('radio', { name: 'Beginner' }).check();
        }
      }
    }
  }

});

test('the attention tour opens the causal-mask example and explains where to inspect it', async ({ page }) => {
  await page.goto('/');

  const tour = page.getByRole('region', { name: 'First-visit tour' });
  const tourTitle = tour.getByRole('heading', { level: 2 });
  await expect(tourTitle).toHaveText('Start with a conversation');
  await tour.getByRole('button', { name: 'Next' }).click();
  await expect(tourTitle).toHaveText('Input becomes embeddings');
  await tour.getByRole('button', { name: 'Next' }).click();
  await expect(tourTitle).toHaveText('Attention reads the context');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await expect(tourTitle).toHaveText('Attention reads the context');
  await expect(tour.locator('.first-visit-tour-copy')).toContainText(/future|later/i);
  await expect(tour.locator('.first-visit-tour-copy')).toContainText('Attended heads');
  await expect(tour.locator('.first-visit-tour-copy')).toContainText('Layer 1');
  await expect(tour.locator('.first-visit-tour-copy')).toContainText('Layer 2');
  await expect(inspector.getByRole('button', { name: 'Layer 1' })).toHaveAttribute('aria-pressed', 'true');
  const stage = inspector.getByLabel('Layer computation step');
  await expect(stage).toHaveValue('normalized-attention');
  await stage.selectOption('masked-scores');
  await expect(inspector.getByTestId('layer-stage-explanation')).not.toBeEmpty();

  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(tour.locator('.first-visit-tour-copy')).toContainText(/scaled|softmax|score/i);
  await expect(tour.locator('.first-visit-tour-copy')).toContainText('W_Ozᵢ + b_O');
  await expect(tour.locator('.first-visit-tour-copy')).toContainText('context-length × 16');
  await expect(inspector.getByTestId('layer-stage-explanation')).not.toBeEmpty();
});

test('keeps q/k heatmap, arithmetic controls, and mask explanation on the same pair', async ({ page }) => {
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await page.getByRole('region', { name: 'First-visit tour' })
    .getByRole('button', { name: 'Dismiss tour' }).click();
  await inspector.getByRole('button', { name: 'Layer 1' }).click();
  const stage = inspector.getByLabel('Layer computation step');
  await stage.selectOption('masked-scores');
  const query = inspector.getByLabel('Query position');
  const key = inspector.getByLabel('Key position');
  const heatmap = inspector.getByLabel('Layer value heatmap');
  const arithmetic = inspector.getByTestId('attention-stage-example');

  await query.selectOption('0');
  await key.selectOption('0');
  const bounds = await heatmap.boundingBox();
  expect(bounds).not.toBeNull();
  await heatmap.click({
    position: {
      x: bounds!.width * 1.5 / 17,
      y: bounds!.height / 34,
    },
  });

  await expect(inspector.getByTestId('layer-heatmap-cell-label'))
    .toHaveText('Query position 1 · Key position 2');
  await expect(query.locator('option:checked')).toHaveText('1');
  await expect(key.locator('option:checked')).toHaveText('2');
  await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Masked (future position)');
  await expect(inspector.getByTestId('attention-final-score')).toHaveText('−∞');
  await expect(inspector.getByTestId('attention-probability')).toHaveText('0.00000000');
  await expect(arithmetic).toContainText('query position 1');
  await expect(arithmetic).toContainText('future key position 2');
  await expect(arithmetic).toContainText('becomes −∞');
  await expect(arithmetic).toContainText('attention weight 0.00000000');

  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(query.locator('option:checked')).toHaveText('1');
  await expect(key.locator('option:checked')).toHaveText('2');
  await expect(arithmetic).toContainText('query i=1');
  await expect(arithmetic).toContainText('key j=2');
  await expect(arithmetic).toContainText('S_masked=−∞');
  await expect(arithmetic).toContainText('a[h,i,j]=0.00000000');

  await query.selectOption('0');
  await key.selectOption('0');
  await heatmap.focus();
  await heatmap.press('ArrowRight');
  await expect(query.locator('option:checked')).toHaveText('1');
  await expect(key.locator('option:checked')).toHaveText('2');
  await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Masked (future position)');

  await heatmap.press('ArrowDown');
  await page.keyboard.press('ArrowRight');
  await expect(query.locator('option:checked')).toHaveText('2');
  await expect(key.locator('option:checked')).toHaveText('3');
  await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Masked (future position)');

  await query.selectOption({ value: '2' });
  await key.selectOption({ value: '1' });
  await expect(query).toHaveValue('2');
  await expect(key).toHaveValue('1');
  await expect(inspector.getByTestId('layer-heatmap-cell-label'))
    .toHaveText('Query position 3 · Key position 2');
  await expect(inspector.getByTestId('attention-mask-status')).toHaveText('Allowed');
  await expect(arithmetic).toContainText('query i=3');
  await expect(arithmetic).toContainText('key j=2');
});
