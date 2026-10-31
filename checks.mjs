#!/usr/bin/env node
// Dependency-free checks; run with `node checks.mjs` from any directory.
// --science-only omits asset/display checks while frontend files are being edited.
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { resolve, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import vm from 'node:vm';

const ROOT = dirname(fileURLToPath(import.meta.url));
// Expected SHA-256 fingerprints from the original upstream source archive.
// See REVIEW.txt for upstream provenance. No Git installation/history is needed.
const ORIGINAL_FILES = {
  'web/model_data.js': '6b6a98f32a41936f4b9809c2376b1eed38dc2e65a23dc605b50633ce6449dfb6',
  'web/wrong_model_data.js': 'b665c9325f77dd293aa6e3f6233d9944e3a6c94aa6f7b05be28d2cb79f301f69',
  'train_models.py': '9d590ed1c0a34b22a5da3c26409f2e6e9e6462c5524f2f00c149a02e2ac098a0',
  'train_wrong_rule.py': '1fb775819fd619592d577e9645cb052e78e66ef0cfbc894ff759a8af108461f3',
  'requirements-training.txt': '97ceb55a044fc256b35d34471b085acaa2db91f959b6494365c367ae6b120343',
  'checkpoints/model_info.json': '15660e1562dd16e0d3d7b1a98e2a0f2923db657da68fdb5e9654c3afd27b06f3',
  'checkpoints/data.pt': '454bd72f2b588745dbe180b51d3627faa9b8c75f398713d02d56a1e05636350d',
  'checkpoints/pinn.pt': '8f559f14621f39305627b7e1ef9a6b2f3df85d10d3b95ec755f3c3f455bccc6b',
  'checkpoints/strong.pt': 'fce15fc61fa9b7303e274bf42b0afbdd57030669eed7566402990e4f09040131',
  'checkpoints/wrong.pt': '3452cfde7c3c93f6e9c62a72e966958e6bd9f2fb04dc191f9880e42faaecb10c'
};
const ORIGINAL_FUNCTIONS = {
  evaluate: '75ce320ddce8193846e5911bd05fb58f9a4e76f5734b4ef320994b3c8e2ecbbe',
  differentiate: '2653d9e08e723b85103367a338c311545b1e37695edf370531849a1303cf36c7',
  analyticWave: '07392d75bacedf44db1d948a92554624841c56be09289c9f664f47e889112c83',
  updateExperiment: '09dc5f74d5e56b2c0ef18b0149ca56593be6db6b3dd7abb67539db7cf8fc094d',
  paintHeatmap: '18405e12ae7e8f582a5e724391f6c6ce03ce8b49fb5fafa663815f90e4538642'
};
const scienceOnly = process.argv.includes('--science-only');
const read = path => readFileSync(join(ROOT, path), 'utf8');
const digest = value => createHash('sha256').update(value).digest('hex');
const app = read('web/app.js');
let checks = 0;
const failures = [];
function check(name, fn) {
  try { fn(); checks++; console.log(`PASS ${name}`); }
  catch (error) { failures.push(name); console.error(`FAIL ${name}: ${error.message}`); }
}
function near(actual, expected, tolerance, message) {
  assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
    `${message}: ${actual} versus ${expected} (tolerance ${tolerance})`);
}

// Extract complete named function declarations without executing the DOM app.
// The selected scientific functions contain strings/comments but no regex
// literals or nested template literals. Braces in those strings are ignored.
function functionSource(source, name) {
  const match = new RegExp(`function\\s+${name}\\s*\\(`).exec(source);
  assert.ok(match, `Function ${name} is present`);
  const body = source.indexOf('{', match.index);
  let depth = 0, quote = null, lineComment = false, blockComment = false;
  for (let i = body; i < source.length; i++) {
    const char = source[i], next = source[i + 1];
    if (lineComment) { if (char === '\n') lineComment = false; continue; }
    if (blockComment) { if (char === '*' && next === '/') { blockComment = false; i++; } continue; }
    if (quote) {
      if (char === '\\') { i++; continue; }
      if (char === quote) quote = null;
      continue;
    }
    if (char === '/' && next === '/') { lineComment = true; i++; continue; }
    if (char === '/' && next === '*') { blockComment = true; i++; continue; }
    if (char === '"' || char === "'" || char === '`') { quote = char; continue; }
    if (char === '{') depth++;
    if (char === '}' && --depth === 0) return source.slice(match.index, i + 1);
  }
  throw new Error(`Unclosed function ${name}`);
}

const mathContext = vm.createContext({});
vm.runInContext(['analyticWave', 'evaluate', 'differentiate'].map(name => functionSource(app, name)).join('\n'), mathContext);
const math = vm.runInContext('({ analyticWave, evaluate, differentiate })', mathContext);
const modelsContext = vm.createContext({ window: {} });
vm.runInContext(read('web/model_data.js'), modelsContext, { filename: 'model_data.js' });
vm.runInContext(read('web/wrong_model_data.js'), modelsContext, { filename: 'wrong_model_data.js' });
const models = { ...modelsContext.window.PINN_MODELS.models, wrong: modelsContext.window.PINN_WRONG_MODEL };
const modelNames = ['data', 'pinn', 'strong', 'wrong'];
const testPoints = [[0.13, 0.24, 0.71], [0.51, 0.49, 0.37], [0.89, 0.76, 0.22], [0, 0.5, 0.5]];

check('original weights, logs, checkpoints and training sources are byte-identical', () => {
  for (const [path, expectedHash] of Object.entries(ORIGINAL_FILES)) {
    assert.equal(digest(readFileSync(join(ROOT, path))), expectedHash, path);
  }
});

check('original inference, AD, analytic reference and raw metric/heatmap math are preserved', () => {
  for (const [name, expectedHash] of Object.entries(ORIGINAL_FUNCTIONS)) {
    let currentFunction = functionSource(app, name);
    if (name === 'updateExperiment') {
      // Permit only the exact event notification used by the plot annotations.
      // Arithmetic, metric values and field arrays must remain unchanged.
      currentFunction = currentFunction.replace(" window.dispatchEvent(new CustomEvent('pinn:experiment-updated',{detail:{model:activeModel,time:t,fields:{reference:ref,prediction:pred,error:err}}}));\n", '');
    }
    assert.equal(digest(currentFunction), expectedHash, name);
  }
});

check('all four saved models retain the 3→48→48→48→1, 4,945-parameter architecture', () => {
  for (const name of modelNames) {
    const model = models[name];
    assert.ok(model, name);
    const widths = [3, 48, 48, 48, 1];
    assert.equal(model.layers.length, 4, name);
    let parameters = 0;
    model.layers.forEach((layer, index) => {
      assert.equal(layer.bias.length, widths[index + 1], name);
      assert.equal(layer.weights.length, widths[index + 1], name);
      for (const row of layer.weights) {
        assert.equal(row.length, widths[index], name);
        assert.ok(row.every(Number.isFinite), `${name} has finite weights`);
        parameters += row.length;
      }
      assert.ok(layer.bias.every(Number.isFinite), `${name} has finite biases`);
      parameters += layer.bias.length;
    });
    assert.equal(parameters, 4945, name);
  }
  assert.deepEqual(modelNames.map(name => models[name].lambda), [0, 0.3, 2, 0.3]);
  assert.equal(models.wrong.assumedWaveSpeed, 0.55);
});

check('AD values agree with inference and all 48 second derivatives agree with finite differences', () => {
  const h = 1e-4;
  for (const name of modelNames) for (const point of testPoints) {
    const model = models[name], result = math.differentiate(model, ...point);
    const center = math.evaluate(model, ...point);
    near(result.prediction, center, 1e-12, `${name} prediction`);
    for (const [axis, key] of ['dtt', 'dxx', 'dyy'].entries()) {
      const lower = [...point], upper = [...point]; lower[axis] -= h; upper[axis] += h;
      const finiteDifference = (math.evaluate(model, ...upper) - 2 * center + math.evaluate(model, ...lower)) / (h * h);
      near(result[key], finiteDifference, 2e-4 * Math.max(1, Math.abs(result[key])), `${name} ${key} at ${point}`);
    }
    near(result.residual, result.dtt - result.dxx - result.dyy, 1e-12, `${name} true c=1 residual`);
  }
});

check('analytic reference obeys zero boundary/initial velocity and the c=1 wave equation', () => {
  const h = 1e-4;
  for (const t of [0, 0.27, 0.83]) for (const p of [0, 0.25, 0.5, 0.75, 1]) {
    for (const [x, y] of [[0, p], [1, p], [p, 0], [p, 1]]) {
      near(math.analyticWave(t, x, y), 0, 1e-14, 'zero boundary');
    }
  }
  for (const [, x, y] of testPoints) {
    near((math.analyticWave(h, x, y) - math.analyticWave(-h, x, y)) / (2 * h), 0, 1e-12, 'zero initial velocity');
  }
  for (const point of testPoints) {
    const center = math.analyticWave(...point);
    const second = [0, 1, 2].map(axis => {
      const lower = [...point], upper = [...point]; lower[axis] -= h; upper[axis] += h;
      return (math.analyticWave(...upper) - 2 * center + math.analyticWave(...lower)) / (h * h);
    });
    near(second[0] - second[1] - second[2], 0, 1e-5, 'analytic PDE finite-difference residual');
  }
  near(math.analyticWave(0, 0.5, 0.5), 0.76, 1e-14, 'known reference value');
});

check('exact zero field has zero PDE residual but nine-probe initial mismatch 0.2823111111111112', () => {
  const zero = { layers: [{ weights: [[0, 0, 0]], bias: [0] }] };
  for (const point of testPoints) {
    const value = math.differentiate(zero, ...point);
    for (const key of ['prediction', 'dtt', 'dxx', 'dyy', 'residual']) assert.equal(value[key], 0, key);
  }
  let sum = 0, count = 0;
  for (const x of [0.25, 0.5, 0.75]) for (const y of [0.25, 0.5, 0.75]) {
    sum += math.analyticWave(0, x, y) ** 2; count++;
  }
  assert.equal(count, 9);
  near(sum / count, 0.2823111111111112, 1e-14, 'nine-probe initial displacement MSE');
});

if (!scienceOnly) {
  check('field colors saturate at ±1 and absolute-error colors at 1', () => {
    const colorContext = vm.createContext({});
    vm.runInContext(`const RGB={error:[243,134,109]};const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));\n` +
      ['lerp', 'interpColor', 'colorWave', 'colorError'].map(name => functionSource(app, name)).join('\n'), colorContext);
    const color = vm.runInContext('({colorWave,colorError})', colorContext);
    for (const sign of [-1, 1]) {
      assert.equal(JSON.stringify(color.colorWave(sign)), JSON.stringify(color.colorWave(sign * 2)), 'field saturation');
      assert.notEqual(JSON.stringify(color.colorWave(sign * 0.6)), JSON.stringify(color.colorWave(sign)), 'field range extends beyond old 0.6');
    }
    assert.equal(JSON.stringify(color.colorError(1)), JSON.stringify(color.colorError(2)), 'error saturation');
    assert.notEqual(JSON.stringify(color.colorError(0.55)), JSON.stringify(color.colorError(1)), 'error range extends beyond old 0.55');
  });

  check('all local HTML/CSS assets exist and all web JavaScript parses', () => {
    const html = read('web/index.html');
    let links = 0, scripts = 0;
    for (const match of html.matchAll(/\b(?:src|href)\s*=\s*["']([^"']+)["']/g)) {
      const value = match[1];
      if (/^(?:[a-z][a-z0-9+.-]*:|\/\/|#)/i.test(value)) continue;
      const path = resolve(ROOT, 'web', decodeURIComponent(value.split(/[?#]/)[0]));
      assert.ok(existsSync(path), `Missing HTML asset: ${value}`); links++;
    }
    for (const name of readdirSync(join(ROOT, 'web'))) {
      if (name.endsWith('.js')) { new vm.Script(read(`web/${name}`), { filename: name }); scripts++; }
      if (name.endsWith('.css')) for (const match of read(`web/${name}`).matchAll(/url\(\s*["']?([^\s"')]+)["']?\s*\)/g)) {
        if (/^(?:[a-z][a-z0-9+.-]*:|\/\/|#)/i.test(match[1])) continue;
        assert.ok(existsSync(resolve(ROOT, 'web', decodeURIComponent(match[1].split(/[?#]/)[0]))), `Missing CSS asset: ${match[1]}`);
      }
    }
    console.log(`  ${scripts} JavaScript files parsed; ${links} local HTML asset links checked.`);
  });
}

console.log(`${checks} checks passed${failures.length ? `; ${failures.length} failed` : ''}. Scope: saved-model/scientific preservation${scienceOnly ? ' only (asset/display checks skipped)' : ', fixed display ranges, local assets and JavaScript syntax'}.`);
console.log('No training or checkpoint replay performed. DOM interaction and visual layout require separate browser review.');
if (failures.length) process.exitCode = 1;
