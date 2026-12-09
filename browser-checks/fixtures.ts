import { expect, test as base, type Page } from '@playwright/test';

export const test = base.extend({
  page: async ({ page }, use) => {
    await page.addInitScript(() => {
      window.localStorage.setItem('learnllm.first-visit-tour', 'done');
    });
    await use(page);
  },
});

export async function openStationTour(page: Page) {
  await page.getByRole('button', { name: 'Read the introduction' }).click();
  const tour = page.getByRole('region', { name: 'First-visit tour' });
  for (let index = 0; index < 4; index += 1) {
    await tour.getByRole('button', { name: 'Next' }).click();
  }
  await tour.getByRole('button', { name: 'Try the same message in chat' }).click();
  await page.getByRole('button', { name: 'Next character' }).click();
  await tour.getByRole('button', { name: 'Continue to station tour' }).click();
  return tour;
}

export { expect };
