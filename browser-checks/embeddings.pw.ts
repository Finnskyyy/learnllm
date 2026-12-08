import { expect, test } from '@playwright/test';

test('follows the actual model input through tokens and embeddings', async ({ page }) => {
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await expect(inspector.getByTestId('inspector-original-text'))
    .toHaveText('user: hello\nbot: ');
  await expect(inspector.getByTestId('inspector-normalized-text'))
    .toHaveText('user: hello\nbot: ');
  await expect(inspector.getByTestId('inspector-discarded-characters')).toHaveText('None');
  await expect(inspector).toContainText('Model seed 1337');
  await expect(inspector).toContainText('8,738 parameters');

  const sequence = inspector.getByTestId('context-sequence');
  const originalSequence = await sequence.evaluate((element) => element.textContent);
  await inspector.getByRole('button', { name: 'Tokens' }).click();
  await expect(sequence).toBeVisible();
  await expect(sequence).toHaveJSProperty('textContent', originalSequence);
  await expect(inspector.getByTestId('token-chip')).toHaveCount(17);
  await inspector.getByRole('button', { name: 'Token IDs' }).click();
  await expect(sequence).toHaveJSProperty('textContent', originalSequence);
  await expect(inspector.getByTestId('token-id-value')).toHaveCount(17);
  await expect(inspector.getByTestId('token-id-value').nth(6)).toHaveText('7');

  await inspector.getByRole('button', { name: 'Select token position 7, h' }).click();
  await inspector.getByRole('button', { name: 'Embeddings' }).click();
  const heatmap = inspector.getByLabel('Embedding heatmap');
  const bounds = await heatmap.boundingBox();
  expect(bounds).not.toBeNull();
  await heatmap.click({ position: { x: bounds!.width / 32, y: bounds!.height / 6 } });

  await expect(inspector.getByTestId('embedding-cell-value'))
    .toHaveText('-0.0264144875');
  await expect(inspector).toContainText('Token ID 7 selects the learned token row');
  await expect(inspector).toContainText('Position 6 selects a learned position vector');

  for (const station of ['Layer 1', 'Layer 2', 'Logits', 'Probabilities', 'Selection']) {
    await inspector.getByRole('button', { name: station }).click();
    const detail = inspector.getByTestId('station-detail');
    await expect(detail.getByRole('heading', { level: 3 }))
      .toHaveText(station);
    await expect(sequence).toHaveJSProperty('textContent', originalSequence);
    if (station === 'Layer 1' || station === 'Layer 2') {
      await expect(detail.getByLabel('Layer computation step')).toHaveValue('normalized-attention');
      await expect(detail.getByLabel('Layer value heatmap')).toBeVisible();
      await expect(detail.getByTestId('layer-heatmap-cell-value')).toHaveText(/^-?\d+\.\d+$/);
    } else if (station === 'Logits' || station === 'Probabilities') {
      await expect(detail.getByTestId('trace-distribution-value')).toHaveCount(34);
    } else {
      await expect(detail).toContainText('Generated next character');
    }
  }
});

test('preserves prompt whitespace and shows dropped characters in the inspected input', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('textbox', { name: 'Your message' }).fill('  HELLO ☺  ');
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await expect(inspector.getByTestId('inspector-original-text'))
    .toHaveJSProperty('textContent', 'user:   HELLO ☺  \nbot: ');
  await expect(inspector.getByTestId('inspector-normalized-text'))
    .toHaveJSProperty('textContent', 'user:   hello ☺  \nbot: ');
  await expect(inspector.getByTestId('inspector-discarded-characters')).toHaveText('☺');
  await expect(inspector.getByRole('button', { name: 'Select token position 9, h' })).toBeVisible();
  await expect(inspector.getByRole('button', { name: 'Select token position 13, o' })).toBeVisible();
  await expect(page.getByRole('article', { name: 'user message' }).last())
    .toContainText('  HELLO ☺  ');
});

test('stacks the station navigation and selected detail on a phone', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const stations = inspector.getByRole('navigation', { name: 'Stations' });
  const detail = inspector.getByTestId('station-detail');
  const stationsBox = await stations.boundingBox();
  const detailBox = await detail.boundingBox();
  const documentWidth = await page.evaluate(() => document.documentElement.scrollWidth);

  expect(stationsBox).not.toBeNull();
  expect(detailBox).not.toBeNull();
  expect(detailBox!.y).toBeGreaterThan(stationsBox!.y);
  expect(documentWidth).toBeLessThanOrEqual(390);
});
