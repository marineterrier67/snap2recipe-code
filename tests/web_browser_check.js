// Test the browser demo in Chromium with one photo and print the results as JSON.
//   node tests/web_browser_check.js <site dir> <photo> <onnxruntime-web dist dir> [screenshot.png]
const http = require("http");
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

const [site, photo, ortDist, screenshot] = process.argv.slice(2);
const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
                ".json": "application/json", ".wasm": "application/wasm" };

const server = http.createServer((req, res) => {
  const file = path.join(site, decodeURIComponent(req.url.split("?")[0]) === "/" ? "index.html" : req.url.split("?")[0]);
  fs.readFile(file, (err, data) => {
    if (err) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { "Content-Type": types[path.extname(file)] || "application/octet-stream" });
    res.end(data);
  });
});

(async () => {
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const url = `http://127.0.0.1:${server.address().port}/`;
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.route("https://cdn.jsdelivr.net/**", (route) => {
    const name = route.request().url().split("/dist/")[1];
    route.fulfill({ path: path.join(ortDist, name), contentType: types[path.extname(name)] });
  });
  await page.goto(url);
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Ready")
    || document.getElementById("status").classList.contains("error"), null, { timeout: 120000 });
  const t0 = Date.now();
  await page.setInputFiles("#file", photo);
  await page.waitForFunction(() => /^(Done|Error)/.test(document.getElementById("status").textContent)
    || document.getElementById("status").classList.contains("error"), null, { timeout: 120000 });
  const seconds = (Date.now() - t0) / 1000;

  // remove one ingredient, add one, generate again
  const before = await page.$$eval("#steps li", (els) => els.map((e) => e.textContent));
  await page.click("#chips .chip button");
  await page.fill("#add-input", "2 boneless chicken breasts");
  await page.click("#add-form button");
  await page.click("#generate");
  await page.waitForFunction(() => /^(Done|Error)/.test(document.getElementById("status").textContent), null,
    { timeout: 120000 });

  const result = await page.evaluate(() => ({
    status: document.getElementById("status").textContent,
    dishes: [...document.querySelectorAll("#dishes .bar")].map((b) => b.textContent),
    protein: document.getElementById("protein").textContent,
    chips: [...document.querySelectorAll("#chips .chip")].map((c) => c.firstChild.textContent),
    steps: [...document.querySelectorAll("#steps li")].map((e) => e.textContent),
    ignored: document.getElementById("ignored").textContent,
    real: document.querySelector("#real h3")?.textContent || null,
  }));
  result.steps_first_run = before;
  result.seconds_first_photo = seconds;
  result.errors = errors;
  if (screenshot) await page.screenshot({ path: screenshot, fullPage: true });
  console.log(JSON.stringify(result));
  await browser.close();
  server.close();
})().catch((e) => { console.error(e); process.exit(1); });
