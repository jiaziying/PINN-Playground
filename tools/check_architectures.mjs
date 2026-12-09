// Run with node tools/check_architectures.mjs [--json-output FILE].
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import {fileURLToPath} from 'node:url';

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = file => fs.readFileSync(path.join(project,file),'utf8');
const loadJSON = file => JSON.parse(read(file));
const context = vm.createContext({window:{}});
for (const file of ['architecture_models.js','architecture_runtime.js']) {
  vm.runInContext(read('web/'+file), context, {filename:file});
}
const models = context.window.PINN_ARCHITECTURES.models;
const runtime = context.window.PINN_ARCH_RUNTIME;
const points = loadJSON('architecture_runs/parity.json');
const grids = loadJSON('architecture_runs/grid_parity.json');
const absoluteTolerance = {reference:3e-6, prediction:1e-5, dt:2e-5, dx:2e-5, dy:2e-5,
  dtt:1e-4, dxx:1e-4, dyy:1e-4, residual:2e-4, trace:1e-5, gridL2:1e-5, gridRMS:2e-4};
const relativeTolerance = 2e-5;
const report = {
  convention:'abs(actual - expected) <= absoluteTolerance[field] + relativeTolerance * abs(expected)',
  absoluteTolerance, relativeTolerance, models:{}
};
function near(field, actual, expected, maxErrors, details) {
  assert.ok(Number.isFinite(expected) && Number.isFinite(actual), details+' contains a nonfinite '+field);
  const error = Math.abs(actual - expected);
  const limit = absoluteTolerance[field] + relativeTolerance * Math.abs(expected);
  assert.ok(error<=limit, details+' '+field+' error '+error+' exceeds '+limit+' (JS '+actual+', PyTorch '+expected+')');
  maxErrors[field] = Math.max(maxErrors[field] ?? 0, error);
}

for (const [id,model] of Object.entries(models)) {
  const fixtures = points[id], gridFixtures = grids[id];
  assert.ok(fixtures?.length >= 3 && gridFixtures?.length >= 2, 'Missing independent verification fixtures for '+id);
  const maxErrors={}; let traceValues=0;
  for (const fixture of fixtures) {
    const {t,x,y} = fixture;
    const args = [model,t,x,y];
    const result = runtime.differentiate(...args);
    for (const field of ['prediction','dtt','dxx','dyy','residual']) {
      near(field,result[field],fixture[field],maxErrors,id+' at '+[t,x,y].join(', '));
    }
    for (const field of ['dt','dx','dy']) {
      if (field in fixture) near(field,result[field],fixture[field],maxErrors,id);
    }
    near('reference',runtime.analyticWave(t,x,y),fixture.reference,maxErrors,id);
    const trace = runtime.trace(...args);
    assert.deepEqual(Array.from(trace[0]), [t,x,y]);
    assert.equal(trace.length,model.inputEncoding.type === 'fourier' ? 6 : 5);
    assert.equal(trace.at(-1)[0],result.prediction);
    assert.equal(runtime.evaluate(...args),result.prediction);
    if (fixture.hidden && fixture.encoded) {
      const expectedTrace = model.inputEncoding.type === 'fourier'
        ? [[t,x,y], fixture.encoded, ...fixture.hidden, [fixture.prediction]]
        : [fixture.encoded, ...fixture.hidden, [fixture.prediction]];
      assert.equal(trace.length,expectedTrace.length);
      for (const [index,row] of trace.entries()) {
        const expected=expectedTrace[index];
        assert.equal(row.length,expected.length);
        for (let i=0; i<row.length; i++) {
          near('trace',row[i],expected[i],maxErrors,id+' layer '+index+' neuron '+i);
          traceValues++;
        }
      }
    }
  }
  assert.ok(traceValues>0, 'Missing activation fixtures for '+id);
  for (const fixture of gridFixtures) {
    const {t} = fixture;
    const slice = runtime.slice(model,t);
    near('gridL2',slice.l2,fixture.l2,maxErrors,id+' map at '+t);
    near('gridRMS',slice.rms,fixture.rms,maxErrors,id+' probes at '+t);
    assert.equal(slice.side,43);
    for (const values of [slice.reference,slice.prediction,slice.error]) assert.equal(values.length,43*43);
    for (const [i,j] of [[0,42],[16,28],[31,4],[12,36]]) {
      const x=i/42, y=j/42, index=j*43+i;
      const expected=runtime.evaluate(model,t,x,y), ref=runtime.analyticWave(t,x,y);
      assert.equal(slice.prediction[index],Math.fround(expected));
      assert.equal(slice.reference[index],Math.fround(ref));
      assert.equal(slice.error[index],Math.fround(Math.abs(expected-ref)));
    }
    assert.equal(runtime.slice(model,t),slice);
  }
  report.models[id]={autogradPoints:fixtures.length, traceValues, gridTimes:gridFixtures.map(g=>g.t),maxAbsoluteError:maxErrors};
}

for (const id of ['tanh','fourier','siren']) assert.ok(report.models[id], 'Missing architecture '+id);
console.log(JSON.stringify(report,null,2));
if (process.argv[2] === '--json-output' && process.argv[3]) {
  fs.writeFileSync(process.argv[3],JSON.stringify(report,null,2)+'\n');
}
