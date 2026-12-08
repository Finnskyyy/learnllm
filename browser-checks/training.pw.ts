import { expect, test } from '@playwright/test';

test('slow motion training explains one real SGD update and preserves earlier chat turns', async ({ page }) => {
  await page.goto('/');

  const training = page.getByRole('region', { name: 'Watch one weight learn' });
  await expect(training).toBeVisible();
  for (const phase of ['Prediction', 'Loss', 'Backward pass', 'SGD update', 'New prediction']) {
    await expect(training.getByRole('button', { name: phase, exact: true })).toBeVisible();
  }
  await expect(training.getByRole('button', { name: 'Loss', exact: true })).toBeDisabled();

  const initialReply = page.getByRole('article', { name: 'bot message' }).first()
    .getByRole('paragraph').first();
  await expect(initialReply).toHaveText('hi!');
  await training.getByRole('button', { name: 'Reset to seed 1337' }).click();
  await expect(training).toContainText('Active chat model: seeded random · seed 1337');
  await expect(training.getByRole('button', { name: 'Loss', exact: true })).toBeEnabled();
  const activeReply = page.getByTestId('chat-turn').last()
    .getByRole('article', { name: 'bot message' }).getByRole('paragraph').first();
  const seededReply = await activeReply.textContent();
  expect(seededReply).not.toBe('hi!');
  await expect(page.getByTestId('chat-turn').first()
    .getByRole('article', { name: 'bot message' }).getByRole('paragraph').first()).toHaveText('hi!');

  await training.getByRole('button', { name: 'Loss', exact: true }).click();
  await expect(training.getByLabel('Example loss')).toContainText('Cross-entropy');
  await expect(training).toContainText('20 shifted next-character targets');
  await training.getByRole('button', { name: 'Backward pass', exact: true }).click();
  await expect(training.getByLabel('Selected weight gradient')).toContainText('∂L/∂w');
  await training.getByRole('button', { name: 'SGD update', exact: true }).click();
  await training.getByLabel('Output character').selectOption({ label: 'h' });
  await training.getByLabel('Hidden component').selectOption('0');

  const arithmetic = training.getByLabel('Weight update arithmetic');
  await expect(arithmetic).toBeVisible();
  const formula = (await arithmetic.textContent()) ?? '';
  const match = formula.match(/(-?\d+\.\d+) − (\d+\.\d+) × (-?\d+\.\d+) = (-?\d+\.\d+)/);
  expect(match, `Expected a visible SGD equation, received: ${formula}`).not.toBeNull();
  const [, beforeText, rateText, gradientText, afterText] = match!;
  expect(Number(gradientText)).not.toBe(0);
  expect(Number(afterText)).toBeCloseTo(
    Number(beforeText) - Number(rateText) * Number(gradientText),
    10,
  );
  await expect(training.getByLabel('Selected weight in updated model')).toHaveText(afterText!);
  await expect(training).toContainText('Active chat model: seeded random · 1 SGD update');

  await training.getByRole('button', { name: 'New prediction', exact: true }).click();
  const updatedPrediction = training.getByLabel('Updated prediction');
  await expect(updatedPrediction).toBeVisible();
  await expect(updatedPrediction).not.toHaveText('—');
  await expect(training).toContainText('New prediction');
  const chatPrediction = page.getByRole('region', { name: 'Next character prediction' }).last();
  await expect(chatPrediction.getByText(/Most likely:/))
    .toContainText(await updatedPrediction.textContent() ?? '');
  await expect(chatPrediction.getByText(/Chosen:/))
    .toContainText(await updatedPrediction.textContent() ?? '');

  await training.getByRole('button', { name: 'Reset to seed 1337' }).click();
  await expect(page.getByTestId('chat-turn').last()
    .getByRole('article', { name: 'bot message' }).getByRole('paragraph').first()).toHaveText(seededReply ?? '');
  await expect(training).toContainText('Active chat model: seeded random · seed 1337');

  await training.getByRole('button', { name: 'SGD update', exact: true }).click();
  await expect(training).toContainText('Active chat model: seeded random · 1 SGD update');
  await page.reload();
  await expect(page.getByRole('article', { name: 'bot message' }).first()
    .getByRole('paragraph').first()).toHaveText('hi!');
});
