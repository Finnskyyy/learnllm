import { chromium, expect } from '@playwright/test';

const rawUrl = process.argv[2];
if (!rawUrl) {
  throw new Error('Usage: node scripts/check-live-demo.mjs https://finnskyyy.github.io/learnllm/');
}

const appUrl = new URL(rawUrl);
if (!appUrl.pathname.endsWith('/learnllm/')) {
  throw new Error(`Open the app directly at its /learnllm/ path. Received ${appUrl.pathname}`);
}
const assetPrefix = new URL('./assets/', appUrl).pathname;
const browser = await chromium.launch();
const page = await browser.newPage();
const errors = [];
const assetResponses = [];

page.on('console', (message) => {
  if (message.type() === 'error') errors.push(`console: ${message.text()}`);
});
page.on('pageerror', (error) => errors.push(`page: ${error.message}`));
page.on('requestfailed', (request) => errors.push(`request: ${request.url()} (${request.failure()?.errorText})`));
page.on('response', (response) => {
  const type = response.request().resourceType();
  if (type === 'script' || type === 'stylesheet') {
    assetResponses.push({ url: response.url(), status: response.status(), type });
  }
});

try {
  const response = await page.goto(appUrl.href, { waitUntil: 'networkidle' });
  if (!response?.ok()) throw new Error(`App page request failed with HTTP ${response?.status() ?? 'no response'}.`);

  const faviconHref = await page.locator('link[rel="icon"]').getAttribute('href');
  if (faviconHref !== './favicon.svg') throw new Error(`Expected a base-relative favicon, received ${faviconHref}.`);
  const faviconUrl = new URL(faviconHref, appUrl);
  const faviconResponse = await page.request.get(faviconUrl.href);
  if (!faviconResponse.ok()) throw new Error(`Favicon request failed with HTTP ${faviconResponse.status()}.`);

  await expect(page.getByRole('heading', { name: 'Say hello to your first language model.' })).toBeVisible();
  const firstVisitTour = page.getByRole('region', { name: 'First-visit tour' });
  await expect(firstVisitTour.getByRole('heading', { level: 2 }))
    .toHaveText('What does a language model learn?');
  await expect(page.getByRole('region', { name: 'Start a conversation' })).toBeHidden();

  const scriptResponses = assetResponses.filter((item) => item.type === 'script');
  if (scriptResponses.length === 0) throw new Error('No JavaScript bundle was requested.');
  const badAssets = assetResponses.filter((item) => !item.url.startsWith(new URL(assetPrefix, appUrl).href)
    || item.status < 200
    || item.status >= 300);
  if (badAssets.length > 0) throw new Error(`Base-relative asset requests failed: ${JSON.stringify(badAssets)}`);

  await firstVisitTour.getByRole('button', { name: 'Dismiss tour' }).click();
  await expect(page.getByText('8,738', { exact: true })).toBeVisible();
  await expect(page.getByRole('article', { name: 'bot message' }).first()).toContainText('hi!');

  await page.getByRole('textbox', { name: 'Your message' }).fill('hello');
  await page.getByRole('button', { name: 'Send message' }).click();
  const reply = page.getByRole('article', { name: 'bot message' }).last();
  for (const expected of ['h', 'hi', 'hi!']) {
    await page.getByRole('button', { name: 'Next character' }).click();
    await expect(reply.getByRole('paragraph').first()).toHaveText(expected);
  }
  await page.getByRole('button', { name: 'Next character' }).click();
  await expect(reply.getByLabel('The model chose newline to end this reply.')).toBeVisible();

  if (errors.length > 0) throw new Error(`Browser errors:\n${errors.join('\n')}`);
  process.stdout.write(`PASS ${appUrl.href}\n`);
  process.stdout.write(`Loaded ${scriptResponses.length} base-relative JavaScript bundle(s) and the relative favicon; model reports 8,738 parameters.\n`);
  process.stdout.write('Known prompt "hello" produced "hi!" and ended on newline; no console, page, or request errors.\n');
} finally {
  await browser.close();
}
