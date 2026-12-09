import { expect, openStationTour, test } from './fixtures.js';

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

test('explains the entered text, token IDs, positions, and embedding sum at both levels', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('textbox', { name: 'Your message' }).fill('HELLO ☺');
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const detail = inspector.getByTestId('station-detail');
  const explanation = detail.getByTestId('station-explanation');
  const levels = page.getByRole('group', { name: 'Explanation level' });
  const beginner = levels.getByRole('radio', { name: 'Beginner' });
  const advanced = levels.getByRole('radio', { name: 'Advanced' });

  await expect(inspector.getByTestId('inspector-normalized-text'))
    .toHaveText('user: hello ☺\nbot: ');
  await expect(inspector.getByTestId('inspector-discarded-characters')).toHaveText('☺');
  await expect(explanation).toHaveText(/^What happens to the text I sent\?/);
  await expect(explanation).toContainText('34-character vocabulary');

  await advanced.check();
  await expect(explanation).toContainText('maps retained characters through the 34-entry vocabulary');
  await expect(inspector.getByTestId('inspector-original-text'))
    .toHaveText('user: HELLO ☺\nbot: ');
  await expect(inspector.getByTestId('inspector-normalized-text'))
    .toHaveText('user: hello ☺\nbot: ');
  await expect(inspector.getByTestId('inspector-discarded-characters')).toHaveText('☺');

  await inspector.getByRole('button', { name: 'Tokens' }).click();
  await expect(explanation).toContainText('preserving sequence order');
  await expect(inspector.getByTestId('token-chip').nth(6)).toContainText('h');
  await beginner.check();
  await expect(explanation).toHaveText(/^What is one token here\?/);

  await inspector.getByRole('button', { name: 'Token IDs' }).click();
  await expect(explanation).toHaveText(/^What does the number under each piece do\?/);
  await expect(inspector.getByTestId('token-id-value').nth(6)).toHaveText('7');
  await expect(inspector.getByTestId('token-id-value').nth(8))
    .toHaveText(await inspector.getByTestId('token-id-value').nth(9).textContent() ?? '');
  await advanced.check();
  await expect(explanation).toContainText('Forward inference keeps at most the last 64 tokens');
  await expect(inspector.getByTestId('token-id-value').nth(6)).toHaveText('7');

  await inspector.getByRole('button', { name: 'Select token position 7, h' }).click();
  await inspector.getByRole('button', { name: 'Embeddings' }).click();
  await expect(explanation).toContainText('16-value token-embedding row');
  await expect(detail.getByTestId('embedding-selected-token')).toContainText('token ID 7 · position 6');

  const heatmap = inspector.getByLabel('Embedding heatmap');
  const bounds = await heatmap.boundingBox();
  expect(bounds).not.toBeNull();
  await heatmap.click({ position: { x: bounds!.width * 1.5 / 16, y: bounds!.height / 6 } });
  const equation = detail.getByTestId('embedding-column-equation');
  await expect(equation).toBeVisible();
  const equationBeforeSwitch = await equation.textContent();
  await expect(equation).toContainText('Token vector');
  await expect(equation).toContainText('Position vector');
  await expect(equation).toContainText('Added vectors');
  const equationValues = equationBeforeSwitch?.match(/Token vector (-?\d+\.\d{10}) \+ Position vector (-?\d+\.\d{10}) = Added vectors (-?\d+\.\d{10})/);
  expect(equationValues).not.toBeNull();
  expect(Number(equationValues![1]) + Number(equationValues![2])).toBeCloseTo(Number(equationValues![3]), 9);
  await expect(detail.getByTestId('embedding-cell-value')).toHaveText(equationValues![1]!);
  await beginner.check();
  await expect(explanation).toHaveText(/^How does the model use the same character in two places\?/);
  await expect.poll(() => equation.textContent()).toBe(equationBeforeSwitch);
  await expect(inspector.getByRole('button', { name: 'Select token position 7, h' }))
    .toHaveAttribute('aria-pressed', 'true');
});

test('the input tour stop sends the visitor into the embedding explanation', async ({ page }) => {
  await page.goto('/');

  const tour = await openStationTour(page);
  await tour.getByRole('button', { name: 'Next' }).click();
  await expect(tour.getByRole('heading', { level: 2 })).toHaveText('Input becomes embeddings');
  await expect(tour).toContainText('character’s ID looks up learned values');
  await expect(tour).toContainText('place in the context');

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await expect(inspector.getByRole('button', { name: 'Embeddings' })).toHaveAttribute('aria-pressed', 'true');
  const explanation = inspector.getByTestId('station-detail').getByTestId('station-explanation');
  await expect(explanation)
    .toHaveText(/^How does the model use the same character in two places\?/);

  await page.getByRole('group', { name: 'Explanation level' }).getByRole('radio', { name: 'Advanced' }).check();
  await expect(tour).toContainText('element-wise sum');
  await expect(explanation).toContainText('16-value token-embedding row');
});

test('distinguishes the full formatted turn from the model context window', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('textbox', { name: 'Your message' }).fill('A'.repeat(80));
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const detail = inspector.getByTestId('station-detail');
  const explanation = detail.getByTestId('station-explanation');
  await expect(inspector.getByTestId('inspector-original-text'))
    .toHaveText(`user: ${'A'.repeat(80)}\nbot: `);
  await expect(explanation).toHaveText(/^What happens to the text I sent\?/);
  await expect(inspector.getByTestId('station-worked-example')).toContainText('at most the latest 64');

  await inspector.getByRole('button', { name: 'Token IDs' }).click();
  await expect(inspector.getByTestId('token-id-value')).toHaveCount(92);
  await expect(inspector.getByTestId('context-sequence').getByRole('button')).toHaveCount(64);
  await expect(explanation).toHaveText(/^What does the number under each piece do\?/);

  await page.getByRole('group', { name: 'Explanation level' }).getByRole('radio', { name: 'Advanced' }).check();
  await expect(explanation).toContainText('position embeddings from 0 at the start of that effective context');
  await expect(inspector.getByTestId('token-id-value')).toHaveCount(92);
  await expect(inspector.getByTestId('context-sequence').getByRole('button')).toHaveCount(64);
});

test('traces repeated input characters through their IDs and position-specific embeddings', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('textbox', { name: 'Your message' }).fill('Hh☺\nbot: x');
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const detail = inspector.getByTestId('station-detail');
  const workedExample = detail.getByTestId('station-worked-example');
  const sequence = inspector.getByTestId('context-sequence');

  await expect(inspector.getByTestId('inspector-original-text'))
    .toHaveText('user: Hh☺\nbot: x\nbot: ');
  await expect(inspector.getByTestId('inspector-normalized-text'))
    .toHaveText('user: hh☺\nbot: x\nbot: ');
  await expect(inspector.getByTestId('inspector-discarded-characters')).toHaveText('☺');
  await expect(workedExample).toContainText('Your message “Hh☺');
  await expect(workedExample).toContainText('lowercased to “hh☺');
  await expect(workedExample).toContainText('bot: x”');
  await expect(workedExample).toContainText('☺');
  await inspector.getByRole('button', { name: 'Tokens' }).click();
  await expect(inspector.getByTestId('token-chip')).toHaveCount(21);
  await expect(sequence).not.toContainText('☺');
  await expect(sequence.getByRole('button').nth(6)).toHaveAttribute('data-token-id', '7');
  await expect(sequence.getByRole('button').nth(7)).toHaveAttribute('data-token-id', '7');

  await expect(workedExample).toContainText('Both h pieces use token ID 7');
  await expect(inspector.getByTestId('token-chip').nth(6)).toContainText('h');
  await expect(inspector.getByTestId('token-chip').nth(6)).toContainText('7');
  await expect(inspector.getByTestId('token-chip').nth(7)).toContainText('h');
  await expect(inspector.getByTestId('token-chip').nth(7)).toContainText('7');
  await expect(sequence.getByRole('button').nth(6)).toHaveAttribute('data-token-id', '7');
  await expect(sequence.getByRole('button').nth(7)).toHaveAttribute('data-token-id', '7');

  await inspector.getByRole('button', { name: 'Token IDs' }).click();
  await expect(workedExample).toContainText('Both h pieces use token ID 7, at full-turn positions 7 and 8');
  await expect(inspector.getByTestId('token-id-value').nth(6)).toHaveText('7');
  await expect(inspector.getByTestId('token-id-value').nth(7)).toHaveText('7');

  await inspector.getByRole('button', { name: 'Select token position 7, h' }).click();
  await inspector.getByRole('button', { name: 'Embeddings' }).click();
  await expect(workedExample).toContainText('selected character is “h” at context position 6');
  await expect(workedExample).toContainText('same learned token row');
  await expect(workedExample).toContainText('input to layer 1');

  const heatmap = detail.getByLabel('Embedding heatmap');
  const bounds = await heatmap.boundingBox();
  expect(bounds).not.toBeNull();
  const equation = detail.getByTestId('embedding-column-equation');
  const readSecondDimension = async () => {
    await heatmap.click({
      position: { x: bounds!.width * 1.5 / 16, y: bounds!.height / 2 },
    });
    const text = await equation.textContent();
    const values = text?.match(/Token vector (-?\d+\.\d{10}) \+ Position vector (-?\d+\.\d{10}) = Added vectors (-?\d+\.\d{10})/);
    expect(values).not.toBeNull();
    return { token: values![1]!, position: values![2]!, sum: values![3]! };
  };
  const firstPosition = await readSecondDimension();

  await inspector.getByRole('button', { name: 'Select token position 8, h' }).click();
  await expect(workedExample).toContainText('selected character is “h” at context position 7');
  await expect(workedExample).toContainText('same learned token row');
  const secondPosition = await readSecondDimension();

  expect(secondPosition.token).toBe(firstPosition.token);
  expect(secondPosition.position).not.toBe(firstPosition.position);
  expect(secondPosition.sum).not.toBe(firstPosition.sum);
});

test('keeps the selected message example concise when it contains labels and many repeats', async ({ page }) => {
  await page.goto('/');
  const message = 'H'.repeat(100);
  await page.getByRole('textbox', { name: 'Your message' }).fill(message);
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  const workedExample = inspector.getByTestId('station-worked-example');
  await expect(inspector.getByTestId('inspector-original-text'))
    .toHaveText(`user: ${message}\nbot: `);
  await expect(workedExample).toContainText('Your message “HH');
  await expect(workedExample).toContainText('is lowercased to “hh');

  await inspector.getByRole('button', { name: 'Tokens' }).click();
  await expect(workedExample).toContainText('The first two h pieces use token ID 7, at full-turn positions 7 and 8');
  expect((await workedExample.textContent())?.length ?? 0).toBeLessThan(500);

  await inspector.getByRole('button', { name: 'Token IDs' }).click();
  await expect(workedExample).toContainText('The first two h pieces use token ID 7, at full-turn positions 7 and 8');
  await expect(inspector.getByTestId('token-id-value')).toHaveCount(112);
  await expect(inspector.getByTestId('context-sequence').getByRole('button')).toHaveCount(64);
});

test('names repeated spaces in the token ID example', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('textbox', { name: 'Your message' }).fill('x y z');
  await page.getByRole('button', { name: 'Send message' }).click();

  const inspector = page.getByRole('region', { name: 'Trace inspector' });
  await inspector.getByRole('button', { name: 'Token IDs' }).click();
  await expect(inspector.getByTestId('station-worked-example'))
    .toContainText('Both spaces use token ID 26, at full-turn positions 8 and 10');
  await expect(inspector.getByTestId('token-id-value').nth(7)).toHaveText('26');
  await expect(inspector.getByTestId('token-id-value').nth(9)).toHaveText('26');
});
