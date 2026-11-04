// End-to-end check of a running site in real Chromium: engine boot, sample load, experiment,
// refresh, statistics/SHAP, a study + compare, history, and phone-width layout (no horizontal overflow).
// Usage: node scripts/e2e.mjs [base-url] [screenshot-dir]
//   e.g. npm run build && npx vite preview  →  node scripts/e2e.mjs http://localhost:4173
// Needs a Chromium: `npx playwright install chromium`, or set CHROMIUM_PATH.
import { chromium } from "playwright-core";
import fs from "node:fs";
const BASE = process.argv[2] || "http://localhost:4173";
const OUT = process.argv[3] || "e2e-shots";
fs.mkdirSync(OUT, { recursive: true });
const tag = process.argv[4] || "local";
const t0 = Date.now();
const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1)}s]`, ...a);
const browser = await chromium.launch(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {});
const ctx = await browser.newContext({ viewport: { width: 1366, height: 900 } });
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push("pageerror: " + e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push("console: " + m.text()); });
await page.goto(BASE + "/", { waitUntil: "networkidle" });
await page.screenshot({ path: `${OUT}/${tag}-01-overview-loading.png`, fullPage: false });
await page.waitForSelector("text=Python engine · in browser", { timeout: 180000 });
log("engine ready");
const netlifyBadge = await page.evaluate(() => /netlify/i.test(document.body.innerText) || !!document.querySelector("[class*=netlify i], [id*=netlify i]"));
log("netlify badge/text on page:", netlifyBadge);
await page.screenshot({ path: `${OUT}/${tag}-02-overview.png`, fullPage: true });
await page.goto(BASE + "/datasets");
await page.waitForSelector("text=Breast Cancer");
await page.locator("li", { hasText: "Breast Cancer" }).getByRole("button", { name: "Load" }).click();
await page.waitForURL(/\/datasets\/[0-9a-f-]+$/, { timeout: 60000 });
await page.waitForSelector("text=is ready for classification", { timeout: 60000 });
await page.waitForSelector("text=Numeric features", { timeout: 60000 });
log("dataset loaded + profiled", page.url());
await page.screenshot({ path: `${OUT}/${tag}-03-dataset.png`, fullPage: true });
await page.getByRole("tab", { name: "Data quality" }).click();
await page.waitForTimeout(400);
await page.screenshot({ path: `${OUT}/${tag}-04-quality.png`, fullPage: true });
await page.getByRole("link", { name: "Configure experiment" }).first().click();
await page.waitForSelector("text=1 · Data quality issue");
await page.getByRole("radio", { name: /Missing values/ }).click();
await page.getByRole("radio", { name: /^High/ }).click();
await page.getByRole("radio", { name: /Median imputation/ }).click();
await page.getByRole("radio", { name: /Logistic Regression/ }).click();
await page.getByRole("button", { name: "Preview" }).click();
await page.waitForSelector("text=Preview on the first split", { timeout: 60000 });
await page.screenshot({ path: `${OUT}/${tag}-05-configure.png`, fullPage: true });
log("preview ok");
await page.getByRole("button", { name: "Run experiment" }).click();
await page.waitForURL(/\/experiments\/[0-9a-f-]+$/, { timeout: 240000 });
await page.waitForSelector("text=All metrics", { timeout: 60000 });
const expUrl = page.url();
log("experiment done", expUrl);
await page.waitForTimeout(600);
await page.screenshot({ path: `${OUT}/${tag}-06-results.png`, fullPage: true });
const headline = await page.locator(".card").first().innerText();
log("first card:", headline.replace(/\n/g, " | "));
await page.reload();
await page.waitForSelector("text=All metrics", { timeout: 180000 });
log("result page survives refresh");
await page.goto(expUrl + "/analysis");
await page.waitForSelector("text=McNemar's test on paired predictions", { timeout: 180000 });
await page.waitForSelector("text=Mean |SHAP| per feature", { timeout: 60000 });
await page.waitForTimeout(600);
await page.screenshot({ path: `${OUT}/${tag}-07-analysis.png`, fullPage: true });
log("analysis ok");
// a second experiment as a study (all remediation methods) -> compare
await page.goto(BASE + "/experiment/new");
await page.waitForSelector("text=Dataset");
const opt = await page.locator("#ds option").nth(1).getAttribute("value");
await page.selectOption("#ds", opt);
await page.waitForSelector("text=1 · Data quality issue");
await page.getByRole("radio", { name: /Class imbalance/ }).click();
await page.getByRole("radio", { name: /All remediation methods/ }).click();
await page.locator("label:has-text('Repeats') + input, label:has-text('Repeats') ~ input").first().fill("3").catch(() => {});
await page.getByRole("button", { name: "Run study" }).click();
await page.waitForURL(/\/compare\?ids=/, { timeout: 300000 });
await page.waitForSelector("text=Comparison table", { timeout: 120000 });
await page.waitForTimeout(600);
await page.screenshot({ path: `${OUT}/${tag}-08-compare.png`, fullPage: true });
log("study + compare ok");
await page.goto(BASE + "/history");
await page.waitForSelector("text=Experiment history");
await page.waitForTimeout(800);
await page.screenshot({ path: `${OUT}/${tag}-09-history.png`, fullPage: true });
// mobile
// same browser context (the history lives in this context's IndexedDB), phone-sized page
await page.close();
const mp = await ctx.newPage();
await mp.setViewportSize({ width: 390, height: 844 });
mp.on("pageerror", (e) => errors.push("mobile pageerror: " + e.message));
for (const [path, wait, name] of [["/", "text=Python engine", "m-overview"], [new URL(expUrl).pathname, "text=All metrics", "m-results"], [new URL(expUrl).pathname + "/analysis", "text=Mean |SHAP|", "m-analysis"], ["/history", "text=Experiment history", "m-history"]]) {
  await mp.goto(BASE + path);
  await mp.waitForSelector(wait, { timeout: 60000 }).catch((e) => errors.push(`mobile ${path}: ${e.message.split("\n")[0]}`));
  await mp.waitForTimeout(800);
  const ov = await mp.evaluate(() => {
    const vw = document.documentElement.clientWidth;
    const out = [];
    const scrollable = (el) => { for (let p = el.parentElement; p; p = p.parentElement) { const s = getComputedStyle(p).overflowX; if (s === "auto" || s === "scroll" || s === "hidden") return true; } return false; };
    for (const el of document.querySelectorAll("body *")) {
      const r = el.getBoundingClientRect();
      if (r.right > vw + 1 && r.width > 0 && !scrollable(el)) out.push(`${el.tagName.toLowerCase()}.${String(el.className).slice(0, 60)} w=${Math.round(r.width)} right=${Math.round(r.right)}`);
    }
    return { scrollWidth: document.documentElement.scrollWidth, vw, overflowers: out.slice(0, 8) };
  });
  console.log(`overflow ${path}:`, JSON.stringify(ov));
  if (ov.scrollWidth > ov.vw) errors.push(`horizontal overflow at 390px on ${path}`);
  await mp.screenshot({ path: `${OUT}/${tag}-${name}.png`, fullPage: true });
}
log("mobile screenshots done");
console.log("ERRORS:", errors.length ? errors.join("\n") : "none");
await browser.close();
process.exit(errors.length ? 1 : 0);
