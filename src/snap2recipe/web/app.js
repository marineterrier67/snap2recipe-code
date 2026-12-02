// Snap2Recipe in the browser: the ONNX models run with onnxruntime-web.
// Same steps as the Gradio demo: dish, ingredients, recipe, attention map.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { meta: null, sessions: {}, recipes: null, idf: null, image: null, features: null,
                tensor: null, dish: "", chips: [], custom: null, own: null };

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

// ------------------------------------------------------------------ loading

async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    onProgress(value.length, total);
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) { out.set(c, offset); offset += c.length; }
  return out;
}

async function loadJsonMaybeGzip(url) {
  const bytes = await fetchBytes(url, () => {});
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {  // gzip magic number
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(stream).text());
  }
  return JSON.parse(new TextDecoder().decode(bytes));
}

async function init() {
  try {
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    state.meta = await (await fetch("meta.json")).json();
    const names = ["classifier", "ingredients", "recipe_encoder", "recipe_step"];
    if (!state.meta.recipe.shares_backbone) names.push("recipe_backbone");
    let loaded = 0;
    const buffers = await Promise.all(names.map((n) => fetchBytes(`models/${n}.onnx`, (bytes) => {
      loaded += bytes;
      setStatus(`Downloading the models (first visit only): ${(loaded / 2 ** 20).toFixed(0)} MB…`);
    })));
    setStatus("Preparing the models…");
    for (let i = 0; i < names.length; i++) {
      state.sessions[names[i]] = await ort.InferenceSession.create(buffers[i], { executionProviders: ["wasm"] });
    }
    $("vocab").replaceChildren(...state.meta.ingredients.vocab.map((v) => new Option(v)));
    setStatus("Ready. Choose a photo.");
    if (state.meta.custom_dishes) {  // your own dishes
      fetch("custom_dishes.json").then((r) => r.json())
        .then((c) => { state.custom = c.dishes.length ? c : null; }).catch(() => {});
    }
    loadJsonMaybeGzip("recipes_index.json.gz").then((recipes) => {
      state.recipes = recipes;
      state.idf = buildIdf(recipes);
    }).catch(() => { state.recipes = null; });
  } catch (err) {
    console.error(err);
    setStatus(`Could not load the models: ${err.message}`, true);
  }
}

// ------------------------------------------------------------------ image

function loadImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = URL.createObjectURL(file);
  });
}

// Resize, crop and normalize the photo (same as torchvision).
function cropCanvas(img) {
  const { resize, image_size: size } = state.meta;
  const scale = resize / Math.min(img.naturalWidth, img.naturalHeight);
  const w = Math.round(img.naturalWidth * scale), h = Math.round(img.naturalHeight * scale);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, -Math.round((w - size) / 2), -Math.round((h - size) / 2), w, h);
  return canvas;
}

function toTensor(canvas) {
  const { mean, std, image_size: size } = state.meta;
  const pixels = canvas.getContext("2d").getImageData(0, 0, size, size).data;
  const data = new Float32Array(3 * size * size);
  for (let i = 0; i < size * size; i++) {
    for (let c = 0; c < 3; c++) data[c * size * size + i] = (pixels[i * 4 + c] / 255 - mean[c]) / std[c];
  }
  return new ort.Tensor("float32", data, [1, 3, size, size]);
}

// ------------------------------------------------------------------ ingredient names (same rules as Python)

function singularize(w) {
  if (w.length <= 3 || /(ss|us|is)$/.test(w)) return w;
  if (w.endsWith("ies")) return w.slice(0, -3) + "y";
  if (w.endsWith("oes")) return w.slice(0, -2);
  if (w.endsWith("s")) return w.slice(0, -1);
  return w;
}

function normalizeIngredient(line) {
  const t = state.meta.text;
  const units = new Set(t.units), descriptors = new Set(t.descriptors);
  const s = line.toLowerCase().replace(/\(.*?\)/g, " ");
  const numbers = new RegExp(`[\\d${t.fractions}/.\\-–]+`, "g");
  for (let part of s.split(/[,;]/)) {
    part = part.replace(numbers, " ").replace(/[^a-z\s']/g, " ");
    const words = part.split(/\s+/).map((w) => w.replace(/^'+|'+$/g, ""))
      .filter((w) => w && !units.has(w) && !descriptors.has(w));
    if (words.length) return words.slice(-3).map(singularize).join(" ");
  }
  return "";
}

function mergeMeatCuts(name) {
  const t = state.meta.text, words = name.split(" ");
  if (words.some((w) => t.not_meat.includes(w))) return name;
  for (const w of words) if (t.merge_cuts.includes(w)) return w === "veal" ? "beef" : w;
  return name;
}

function toVocab(name) {
  const vocab = state.meta.ingredients.vocab;
  if (vocab.includes(name)) return name;
  const words = mergeMeatCuts(normalizeIngredient(name)).split(" ").filter(Boolean);
  for (let k = words.length; k > 0; k--) {
    const cand = words.slice(-k).join(" ");
    if (vocab.includes(cand)) return cand;
  }
  return null;
}

// ------------------------------------------------------------------ stage 1 + 2

const prettify = (name) => { const s = name.replace(/_/g, " "); return s.charAt(0).toUpperCase() + s.slice(1); };

function bar(label, p) {
  const row = document.createElement("div");
  row.className = "bar";
  const name = document.createElement("span");
  name.textContent = label;
  const track = document.createElement("div");
  track.className = "track";
  const fill = document.createElement("div");
  fill.className = "fill";
  fill.style.width = `${(p * 100).toFixed(1)}%`;
  track.append(fill);
  const pct = document.createElement("span");
  pct.textContent = `${Math.round(p * 100)}%`;
  row.append(name, track, pct);
  return row;
}

function topK(values, k) {
  return Array.from(values.keys()).sort((a, b) => values[b] - values[a]).slice(0, k);
}

// Your own dishes (same rule as custom_dishes.py): compare the Food-101 profile of the photo
// with the profile of each dish.
function matchCustom(probs) {
  const n = probs.length;
  const v = Array.from(probs, (p) => Math.max(Math.log(Math.max(p, 1e-30)), -60));
  const mean = v.reduce((a, b) => a + b, 0) / n;
  let norm = 0;
  for (let i = 0; i < n; i++) { v[i] -= mean; norm += v[i] * v[i]; }
  norm = Math.sqrt(norm) + 1e-8;
  for (let i = 0; i < n; i++) v[i] /= norm;
  let best = null, bestSim = -2;
  for (const d of state.custom.dishes) {
    let dot = 0, pn = 0;
    for (let i = 0; i < n; i++) { dot += v[i] * d.prototype[i]; pn += d.prototype[i] * d.prototype[i]; }
    const sim = dot / (Math.sqrt(pn) + 1e-8);
    if (sim > bestSim) { bestSim = sim; best = d; }
  }
  const food = Math.max(...v) / Math.sqrt(1 - 1 / n);
  const margin = bestSim - Math.max(food, state.custom.threshold);
  return { dish: best, score: 1 / (1 + Math.exp(-margin / state.custom.softness)) };
}

async function analyse(file) {
  const img = await loadImage(file);
  $("preview").src = img.src;
  $("drop").classList.add("has-image");
  setStatus("Analysing the photo…");
  const canvas = cropCanvas(img);
  state.image = canvas;
  state.tensor = toTensor(canvas);

  const cls = await state.sessions.classifier.run({ image: state.tensor });
  state.features = cls.features;
  const probs = cls.probs.data;
  let list = topK(probs, 3).map((i) => [prettify(state.meta.classes[i]), probs[i]]);
  state.own = null;
  if (state.custom) {
    const { dish, score } = matchCustom(probs);
    if (score >= 0.01) {
      list = [[dish.name, score], ...list.map(([name, p]) => [name, p * (1 - score)])]
        .sort((a, b) => b[1] - a[1]).slice(0, 3);
      if (list[0][0] === dish.name) state.own = dish.recipe;
    }
  }
  state.dish = list[0][0];
  $("dishes").replaceChildren(...list.map(([name, p]) => bar(name, p)));

  const ing = (await state.sessions.ingredients.run({ image: state.tensor })).probs.data;
  const { vocab, threshold, families } = state.meta.ingredients;
  const above = Array.from(ing).filter((p) => p >= threshold).length;
  state.chips = topK(ing, Math.min(Math.max(3, above), 15)).map((i) => vocab[i]);
  const known = state.own || (state.recipes || []).find((r) => r.title.toLowerCase() === state.dish.toLowerCase());
  if (known) state.chips = [...new Set([...known.ingredients, ...state.chips])].slice(0, 15);

  const scores = {};
  for (const [i, family] of Object.entries(families)) scores[family] = Math.max(scores[family] || 0, ing[i]);
  const ranked = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const protein = $("protein");
  protein.replaceChildren();
  if (ranked.length) {
    const [family, p] = ranked[0];
    const strong = document.createElement("strong");
    strong.textContent = "Main protein: ";
    const others = ranked.slice(1, 4).map(([f, q]) => `${f} ${Math.round(q * 100)}%`).join(", ");
    protein.append(strong, p < threshold
      ? `no meat or fish detected (most likely: ${family} ${Math.round(p * 100)}%)`
      : `${prettify(family)} (${Math.round(p * 100)}%)` + (others ? ` · other candidates: ${others}` : ""));
  }
  renderChips();
  $("analysis-card").hidden = false;
  setStatus("Check the ingredients, then generate the recipe.");
  await generate();
}

function renderChips() {
  $("chips").replaceChildren(...state.chips.map((name, i) => {
    const chip = document.createElement("span");
    const known = toVocab(name) !== null;
    chip.className = known ? "chip" : "chip unknown";
    chip.title = known ? "" : "Not in the model's ingredient list: it will be ignored";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Remove ${name}`);
    remove.onclick = () => { state.chips.splice(i, 1); renderChips(); };
    chip.append(name, remove);
    return chip;
  }));
}

// ------------------------------------------------------------------ stage 3

function blockRepeatedNgrams(logits, seq, n = 3) {
  if (seq.length < n) return;
  const prefix = seq.slice(-(n - 1)).join(",");
  for (let i = 0; i + n - 1 < seq.length; i++) {
    if (seq.slice(i, i + n - 1).join(",") === prefix) logits[seq[i + n - 1]] = -Infinity;
  }
}

function pick(logits, temperature) {
  if (!temperature) {
    let best = 0;
    for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const weights = Array.from(logits, (v) => Math.exp((v - max) / temperature));
  let r = Math.random() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < weights.length; i++) { r -= weights[i]; if (r <= 0) return i; }
  return weights.length - 1;
}

function detokenize(words) {  // join the words into normal text
  const out = [];
  let glue = true, capitalize = true;
  for (const w of words) {
    if (".,;:!?)%".includes(w) || w === "°" || w === "-") {
      out.push(w);
      glue = w === "°" || w === "-";
    } else if (glue && out.length && out[out.length - 1] === "°" && (w === "f" || w === "c")) {
      out.push(w.toUpperCase());
      glue = false;
      continue;
    } else {
      const word = capitalize ? w.charAt(0).toUpperCase() + w.slice(1) : w;
      out.push(glue || !out.length ? word : " " + word);
      glue = w === "(";
    }
    if (".!?".includes(w)) capitalize = true;
    else if (w !== "(" && w !== '"') capitalize = false;
  }
  return out.join("").trim();
}

async function generate() {
  const button = $("generate");
  button.disabled = true;
  setStatus("Writing the recipe…");
  await new Promise((r) => setTimeout(r, 20));  // let the page repaint
  try {
    const { recipe, ingredients } = state.meta;
    const known = [...new Set(state.chips.map(toVocab).filter(Boolean))];
    const ignored = state.chips.filter((c) => toVocab(c) === null);
    const ids = known.map((n) => BigInt(ingredients.vocab.indexOf(n) + 1));
    const ingrTensor = new ort.Tensor("int64", BigInt64Array.from(ids.length ? ids : [0n]), [1, Math.max(ids.length, 1)]);
    const features = recipe.shares_backbone ? state.features
      : (await state.sessions.recipe_backbone.run({ image: state.tensor })).features;
    const enc = await state.sessions.recipe_encoder.run({ features, ingredients: ingrTensor });

    const temperature = $("creative").checked ? 0.8 : 0;
    const seq = [recipe.bos];
    const attention = new Float32Array(recipe.n_regions);
    let steps = 0;
    for (let t = 0; t < recipe.max_len - 1; t++) {
      const tokens = new ort.Tensor("int64", BigInt64Array.from(seq.map(BigInt)), [1, seq.length]);
      const out = await state.sessions.recipe_step.run({ tokens, memory: enc.memory, mem_pad: enc.mem_pad });
      const logits = Float32Array.from(out.logits.data);
      logits[recipe.pad] = -Infinity;
      blockRepeatedNgrams(logits, seq);
      const next = pick(logits, temperature);
      const att = out.attention.data;
      for (let r = 0; r < att.length; r++) attention[r] += att[r];
      steps++;
      if (next === recipe.eos) break;
      seq.push(next);
    }
    const text = detokenize(seq.slice(1).map((i) => recipe.itos[i]));
    const sentences = text.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter((s) => s.length > 2);
    $("steps").replaceChildren(...sentences.map((s) => { const li = document.createElement("li"); li.textContent = s; return li; }));
    $("ignored").textContent = ignored.length ? `Not in the model's ingredient list (ignored): ${ignored.join(", ")}` : "";
    drawAttention(attention.map((v) => v / Math.max(steps, 1)));
    $("recipe-card").hidden = false;
    showRealRecipe(known);
    setStatus("Done. Edit the ingredients and generate again if you like.");
  } catch (err) {
    console.error(err);
    setStatus(`Error while writing the recipe: ${err.message}`, true);
  } finally {
    button.disabled = false;
  }
}

function jet(v) {  // jet colormap (blue -> red)
  const c = (x) => Math.round(255 * Math.min(1, Math.max(0, x)));
  return [c(1.5 - Math.abs(4 * v - 3)), c(1.5 - Math.abs(4 * v - 2)), c(1.5 - Math.abs(4 * v - 1))];
}

function drawAttention(weights) {
  const canvas = $("attention"), ctx = canvas.getContext("2d");
  const side = Math.round(Math.sqrt(weights.length));
  const min = Math.min(...weights), max = Math.max(...weights);
  const small = document.createElement("canvas");
  small.width = small.height = side;
  const sctx = small.getContext("2d");
  const pixels = sctx.createImageData(side, side);
  weights.forEach((w, i) => {
    const [r, g, b] = jet((w - min) / (max - min + 1e-8));
    pixels.data.set([r, g, b, 255], i * 4);
  });
  sctx.putImageData(pixels, 0, 0);
  ctx.globalAlpha = 1;
  ctx.drawImage(state.image, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = 0.45;
  ctx.imageSmoothingEnabled = true;  // smooth the 7x7 grid
  ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = 1;
}

// ------------------------------------------------------------------ closest real recipe

function buildIdf(recipes) {
  const df = {};
  for (const r of recipes) for (const n of new Set(r.ingredients)) df[n] = (df[n] || 0) + 1;
  const idf = {};
  for (const [n, c] of Object.entries(df)) idf[n] = Math.log(recipes.length / c) + 1;
  return idf;
}

function showRealRecipe(known) {
  if (state.own) { renderRecipe(state.own, "your dish"); return; }
  if (!state.recipes) { $("real-card").hidden = true; return; }
  const query = new Set(known);
  const dishWords = (state.dish.toLowerCase().match(/[a-z]+/g) || []).filter((w) => w.length > 2);
  let best = null, bestScore = -1;
  for (const r of state.recipes) {
    const have = new Set(r.ingredients);
    let inter = 0, union = 0;
    for (const n of new Set([...query, ...have])) {
      const w = state.idf[n] || 1;
      union += w;
      if (query.has(n) && have.has(n)) inter += w;
    }
    let score = union ? inter / union : 0;
    const title = new Set(r.title.toLowerCase().match(/[a-z]+/g) || []);
    if (dishWords.length && dishWords.every((w) => title.has(w))) score += 0.3;
    if (r.title.toLowerCase() === state.dish.toLowerCase()) score += 1.0;  // the recipe of this exact dish
    if (score > bestScore) { bestScore = score; best = r; }
  }
  renderRecipe(best, `match score ${bestScore.toFixed(2)}`);
}

function renderRecipe(best, note) {
  const box = $("real");
  const h = document.createElement("h3");
  h.textContent = best.title;
  const score = document.createElement("p");
  score.className = "muted";
  score.textContent = note;
  const ul = document.createElement("ul");
  ul.replaceChildren(...best.raw_ingredients.map((line) => { const li = document.createElement("li"); li.textContent = line; return li; }));
  const paragraphs = best.instructions.split("\n").map((p) => p.trim()).filter(Boolean)
    .map((p) => { const el = document.createElement("p"); el.textContent = p; return el; });
  const ingTitle = document.createElement("strong");
  ingTitle.textContent = "Ingredients";
  const insTitle = document.createElement("strong");
  insTitle.textContent = "Instructions";
  box.replaceChildren(h, score, ingTitle, ul, insTitle, ...paragraphs);
  $("real-card").hidden = false;
}

// ------------------------------------------------------------------ events

function handleFile(file) {
  if (!file || !state.sessions.recipe_step) return;
  analyse(file).catch((err) => { console.error(err); setStatus(`Error: ${err.message}`, true); });
}

$("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handleFile(e.dataTransfer.files[0]); });
$("add-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const value = $("add-input").value.trim();
  if (value && !state.chips.includes(value)) { state.chips.push(value); renderChips(); }
  $("add-input").value = "";
});
$("generate").addEventListener("click", () => generate());
init();
