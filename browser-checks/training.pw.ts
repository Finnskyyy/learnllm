import { expect, openStationTour, test } from './fixtures.js';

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
  const knownChanceBefore = training.getByLabel('Chance for known next character');
  await expect(knownChanceBefore).toHaveText(/^\d+\.\d{8}%$/);
  const knownChanceBeforeText = await knownChanceBefore.textContent();
  const knownProbability = Number(knownChanceBeforeText?.replace('%', '')) / 100;
  const activeReply = page.getByTestId('chat-turn').last()
    .getByRole('article', { name: 'bot message' }).getByRole('paragraph').first();
  const seededReply = await activeReply.textContent();
  expect(seededReply).not.toBe('hi!');
  await expect(page.getByTestId('chat-turn').first()
    .getByRole('article', { name: 'bot message' }).getByRole('paragraph').first()).toHaveText('hi!');

  await training.getByRole('button', { name: 'Loss', exact: true }).click();
  await expect(training.getByLabel('Example loss')).toContainText('Cross-entropy');
  await expect(training).toContainText('20 shifted next-character targets');
  const knownPenalty = await training.getByLabel('Penalty on known next character').textContent();
  expect(knownPenalty).toContain('Cross-entropy for “h”:');
  const penaltyValue = Number(knownPenalty?.match(/(-?\d+\.\d+)$/)?.[1]);
  expect(penaltyValue).toBeCloseTo(-Math.log(knownProbability), 3);
  await training.getByRole('button', { name: 'Backward pass', exact: true }).click();
  await expect(training.getByLabel('Selected weight gradient')).toContainText('∂L/∂w');
  await training.getByRole('button', { name: 'SGD update', exact: true }).click();
  await training.getByLabel('Output character').selectOption({ label: 'h' });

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
  const knownChanceAfter = training.getByLabel('Chance for known next character after update');
  await expect(knownChanceAfter).toHaveText(/^\d+\.\d{8}%$/);
  expect(await knownChanceAfter.textContent()).not.toBe(knownChanceBeforeText);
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

test('slow motion tour and all five training phases explain the selected level without changing training state', async ({ page }) => {
  await page.goto('/');

  const tour = await openStationTour(page);
  for (let step = 0; step < 4; step += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }
  await expect(tour.getByRole('heading', { name: 'Watch one weight learn' })).toBeVisible();
  const tourDescription = tour.locator('.first-visit-tour-copy p').last();
  await expect(tourDescription).toContainText('How does one example change a guess?');
  await expect(tourDescription).toContainText('known next character');
  await expect(tourDescription).toContainText('“user: hello / bot:”');
  await page.getByRole('radio', { name: 'Advanced' }).check();
  await expect(tourDescription).toContainText('mean loss over 20 shifted targets');
  await page.getByRole('radio', { name: 'Beginner' }).check();
  await expect(tourDescription).toContainText('known next character');
  await tour.getByRole('button', { name: 'Dismiss tour' }).click();

  const training = page.getByRole('region', { name: 'Watch one weight learn' });
  const explanation = training.getByText(/What character is the model about to type/, { exact: false });
  await expect(explanation).toBeVisible();
  await training.getByRole('button', { name: 'Reset to seed 1337' }).click();

  const phaseCopy = [
    ['Prediction', /What character is the model about to type/],
    ['Loss', /How far was the model from the example/],
    ['Backward pass', /Which learned number could lower the example’s penalty/],
    ['SGD update', /What does one weight change look like/],
    ['New prediction', /Did one update change the guess/],
  ] as const;
  const advancedCopy = [
    ['Prediction', /34 logits/],
    ['Loss', /mean negative log probability/],
    ['Backward pass', /Differentiate the scalar mean loss/],
    ['SGD update', /w_new = w_old − 0\.01 × ∂L\/∂w/],
    ['New prediction', /same prompt/],
  ] as const;

  for (let index = 0; index < phaseCopy.length; index += 1) {
    const [phase, beginnerText] = phaseCopy[index]!;
    await training.getByRole('button', { name: phase, exact: true }).click();
    await expect(training.getByRole('button', { name: phase, exact: true }))
      .toHaveAttribute('aria-pressed', 'true');
    await expect(training.getByText(beginnerText)).toBeVisible();
    if (phase === 'Backward pass') {
      await expect(training.getByText(/Stochastic gradient descent \(SGD\)/)).toBeVisible();
    }
    if (phase === 'SGD update') {
      await expect(training.getByText(/SGD \(stochastic gradient descent\)/)).toBeVisible();
    }
    if (phase === 'New prediction') {
      await expect(training.getByText(/known next “h”/)).toBeVisible();
    }

    if (phase === 'SGD update') {
      await training.getByLabel('Output character').selectOption({ label: 'h' });
      await training.getByLabel('Hidden component').selectOption('0');
    }

    const weightArithmetic = phase === 'SGD update'
      ? await training.getByLabel('Weight update arithmetic').textContent()
      : null;
    const chatModelStatus = await training.getByRole('status').first().textContent();
    const selectedCharacter = phase === 'SGD update'
      ? await training.getByLabel('Output character').inputValue()
      : null;
    const selectedComponent = phase === 'SGD update'
      ? await training.getByLabel('Hidden component').inputValue()
      : null;

    await page.getByRole('radio', { name: 'Advanced' }).check();
    await expect(training.getByRole('button', { name: phase, exact: true }))
      .toHaveAttribute('aria-pressed', 'true');
    await expect(training.getByText(advancedCopy[index]![1])).toBeVisible();
    await page.getByRole('radio', { name: 'Beginner' }).check();
    await expect(training.getByText(beginnerText)).toBeVisible();

    if (phase === 'SGD update') {
      await expect(training.getByLabel('Weight update arithmetic')).toHaveText(weightArithmetic ?? '');
      await expect(training.getByLabel('Output character')).toHaveValue(selectedCharacter ?? '');
      await expect(training.getByLabel('Hidden component')).toHaveValue(selectedComponent ?? '');
      await expect(training.getByRole('status').first())
        .toHaveText(chatModelStatus ?? '');
    }
  }

  await expect(training.getByLabel('Updated prediction')).not.toHaveText('—');
});
