// Portable numeric regression for the three final wave-model teaching tracks.
// Run with node tools/check_wave_models.mjs from any directory.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const root = new URL('../', import.meta.url);
const read = path => fs.readFileSync(fileURLToPath(new URL(path, root)), 'utf8');
const json = path => JSON.parse(read(path));
function csv(path) {
  // Both training tables contain numbers and short enum names without quoting.
  const [first, ...lines] = read(path).trim().split(/\r?\n/);
  const headers = first.split(',');
  return lines.map(line => {
    const cells = line.split(',');
    assert.equal(cells.length, headers.length);
    return Object.fromEntries(headers.map((key, i) => [key, cells[i]]));
  });
}
function close(a, b, tolerance, label) {
  assert.ok(Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= tolerance,
    label + ': ' + a + ' vs ' + b + ' (tolerance ' + tolerance + ')');
  return Math.abs(a - b);
}
const mean = a => a.reduce((s,v) => s+v, 0)/a.length;
function sd(values) {
  const m = mean(values);
  return Math.sqrt(values.reduce((s,v) => s + (v-m)**2, 0)/(values.length-1));
}
const window = {};
const sandbox = vm.createContext({window});
for (const name of ['architecture_runtime','representation_data','representation_runtime',
                     'inverse_models','operator_data','operator_lab']) {
  vm.runInContext(read('web/'+name+'.js'), sandbox, {filename:name+'.js'});
}

function checkRepresentations() {
  const data = window.REPRESENTATION_DATA;
  const runtime = window.WaveRepresentationRuntime;
  const fixtures = json('representation_runs/parity.json');
  const rows = csv('representation_runs/results.csv');
  assert.equal(rows.length, 30);
  assert.equal(new Set(rows.map(r=>[r.case,r.architecture,r.seed].join('/'))).size, 30);
  let probes = 0, maxError = 0, intermediate = 0;
  for (const [caseId, mode] of [['smooth',2],['higher',6]]) {
    const problem = data.cases[caseId];
    assert.equal(problem.secondaryMode,mode);
    assert.equal(Object.keys(problem.models).length,5);
    for (const id of ['tanh','fourier','siren','gated','rbf']) {
      const model = problem.models[id];
      const net = model.network;
      const runs = rows.filter(r=>r.case===caseId && r.architecture===id);
      assert.deepEqual(runs.map(r=>Number(r.seed)),[52,53,54]);
      for (const key of Object.keys(model.metrics)) {
        const values = runs.map(r=>Number(r[key]));
        for (let i=0; i<runs.length; i++) {
          assert.equal(model.runs[i].seed, Number(runs[i].seed));
          assert.equal(model.parameters, Number(runs[i].parameters));
          close(model.runs[i].metrics[key], values[i], 1e-11, caseId+'/'+id+'/'+key);
        }
        close(model.metrics[key], values[0], 1e-11, 'representative seed '+key);
        close(model.summary[key].mean, mean(values), 1e-11, 'seed mean '+key);
        close(model.summary[key].sampleSD, sd(values), 1e-11, 'sample deviation '+key);
      }
      for (const f of fixtures[caseId][id]) {
        const z = [f.t,f.x,f.y];
        const d = runtime.differentiate(net, ...z);
        for (const key of ['prediction','dtt','dxx','dyy','residual'])
          maxError = Math.max(maxError, close(d[key],f[key],2e-7,id+'/'+key));
        close(runtime.evaluate(net,...z), f.prediction, 2e-7, 'forward-only path');
        const ref = runtime.exact(mode,...z);
        for (const [key,target] of [['prediction','reference'],['dtt','trueDtt'],['dxx','trueDxx'],['dyy','trueDyy']])
          close(ref[key],f[target],1e-9,'analytic '+key);
        if (f.individual) {
          for (const item of f.individual) {
            const unit = runtime.mechanism(id,net,...z,item.index);
            close(unit.response,item.phi,2e-7,'Gaussian response');
            close(unit.contribution,item.contribution,2e-7,'Gaussian contribution');
            intermediate += 2;
          }
        }
        if (f.gatedTrace) {
          for (let g=0;g<net.gates.length;g++) for(let i=0;i<net.u.bias.length;i++) {
            const unit = runtime.mechanism(id,net,...z,i,g);
            for (const [key,source] of [['u','u'],['v','v'],['g','g'+g],['h','h'+(g+1)]])
              close(unit[key],f.gatedTrace[source][i],2e-7,'gated '+source);
            intermediate += 4;
          }
        }
        probes++;
      }
      assert.equal(model.timeline.length,41);
      assert.equal(model.modeTrace.length,41);
      // PyTorch and JS use the same 6×6 residual probes at this time;
      // their independently sampled field grids are 25×25 and 43×43.
      const frame = 15, t = model.timeline[frame].t;
      const field = runtime.slice(net,mode,t);
      close(field.rms,model.timeline[frame].residualRms,2e-5,'slice residual');
      const ref = runtime.reference(mode,t);
      const n = runtime.gridSize;
      let squaredError = 0;
      for(let i=0;i<n*n;i++) {
        close(field.error[i],Math.abs(field.prediction[i]-ref.values[i]),2e-7,'map error');
        squaredError+=field.error[i]**2;
      }
      close(field.l2, Math.sqrt(squaredError/ref.norm2),2e-7,'slice L2');
    }
  }
  assert.equal(probes,120);
  console.log('PASS representations:',probes,'PyTorch probe rows,',intermediate,
    'hidden-unit and basis values, 30 formal runs, 10 field grids; max probe discrepancy',maxError.toExponential(3));
}

function checkInverse() {
  const d = window.PINN_INVERSE, fields=d.fields;
  const exact = window.WaveRepresentationRuntime.exact;
  const rows = csv('inverse_runs/results.csv');
  assert.equal(rows.length,18);
  assert.equal(new Set(rows.map(r=>[r.window,r.model,r.seed].join('/'))).size,18);
  const n=fields.size, frames=fields.frames, scale=fields.scale;
  assert.equal(frames,d.frameTimes.length);
  const decode = text => {
    const bytes = Buffer.from(text,'base64');
    assert.equal(bytes.length,2*n*n*frames,'int16 field payload');
    return (f,x,y) => bytes.readInt16LE(2*((f*n+y)*n+x))/scale;
  };
  const reference = decode(fields.reference);
  for(let f=0;f<frames;f++) for(let y=0;y<n;y++) for(let x=0;x<n;x++)
    close(reference(f,x,y),exact(2,d.frameTimes[f],x/(n-1),y/(n-1)).prediction,5.5e-5,'inverse reference grid');
  let grids=0,maxDiff=0;
  for (const w of ['short','long']) for(const type of ['correct','wrong','learned']) {
    const run=d.runs[w][type], group=rows.filter(r=>r.window===w && r.model===type);
    assert.deepEqual(group.map(r=>Number(r.seed)),[52,53,54]);
    for (const key of ['speed','relativeL2','lateL2']) {
      const values=group.map(r=>Number(r[key]));
      close(run.summary[key].mean,mean(values),1e-10,'inverse mean');
      close(run.summary[key].sd,sd(values),1e-10,'inverse sample deviation');
      const final=run.frames[d.meta.steps];
      close(final[{speed:'c',relativeL2:'error',lateL2:'lateError'}[key]],values[0],1e-7,'inverse representative seed');
    }
    for(const step of d.meta.snapshotSteps) {
      const snapshot=run.frames[step], field=decode(fields.runs[w][type][step]);
      assert.ok(snapshot.c>0 && Number.isFinite(snapshot.error) && Number.isFinite(snapshot.lateError));
      close(snapshot.c,run.speedHistory[step/d.meta.historyEvery],2e-6,'c history at saved update');
      for(let f=0;f<frames;f++) {
        const t=d.frameTimes[f], yi=(n-1)/2;
        const ti=d.times.findIndex(v=>Math.abs(v-t)<1e-8);
        assert.ok(ti>=0);
        maxDiff=Math.max(maxDiff,close(field(f,(n-1)/4,yi),snapshot.trace[ti],5.5e-5,'inverse temporal probe'));
        for(const x of [0,.5,1])
          maxDiff=Math.max(maxDiff,close(field(f,(n-1)*x,yi),snapshot.profile[f][(d.x.length-1)*x],5.5e-5,'inverse spatial probe'));
      }
      grids+=frames;
    }
  }
  console.log('PASS inverse:',rows.length,'formal runs;',grids,'recorded field grids; max sampled grid/trace difference',maxDiff.toExponential(3));
}

function checkOperators() {
  const data=window.WAVE_OPERATOR_DATA, runtime=window.WaveOperatorLab;
  const expected=json('operator_runs/metrics.json').methods;
  const splits=json('operator_runs/splits.json');
  const fixtures=data.cases.filter(c=>c.split==='held-out');
  assert.equal(fixtures.length,32);
  const training=new Set([...splits.train,...splits.validation].map(row=>row.join(',')));
  const methods=['fd','conv','deep'];
  const cases=fixtures.map((f,i)=>{
    assert.equal(f.a.join(','),splits.test[i].join(','));
    assert.ok(!training.has(f.a.join(',')),'held-out initial condition leakage');
    return {c:runtime.makeCase(f.a),scale:0,errors:{fd:0,conv:0,deep:0}};
  });
  // Frame outer loop reuses the coordinate trunk over all independent initial fields.
  for(let frame=0;frame<=data.config.steps;frame++) {
    for(const row of cases) {
      const fields=runtime.fieldsAt(row.c,frame);
      for(let i=0;i<fields.truth.length;i++) {
        const target=fields.truth[i];
        row.scale+=target**2;
        for(const method of methods) row.errors[method]+=(fields[method][i]-target)**2;
      }
    }
  }
  let maxError=0;
  for(const method of methods) {
    const values=[],lags=[];
    cases.forEach((row,i)=>{
      const error=Math.sqrt(row.errors[method]/row.scale);
      maxError=Math.max(maxError,close(error,expected[method].cases[i].relativeL2,3e-6,'held-out rollout '+method));
      values.push(error);
      const lag=runtime.crossingLags(row.c)[method], prior=expected[method].cases[i].crossingLag;
      if(prior===null) assert.equal(lag,null);
      else {close(lag,prior,1e-6,'crossing '+method);lags.push(Math.abs(lag));}
    });
    assert.equal(lags.length,data.summary[method].crossingCount);
    close(mean(values),data.summary[method].meanRelativeL2,3e-6,'operator mean L2');
    close(mean(lags),data.summary[method].meanAbsoluteCrossingLag,1e-6,'operator mean crossing lag');
  }
  console.log('PASS operators: three solvers on 32 held-out initial fields over',data.config.steps+1,'frames; max per-case space-time L2 discrepancy',maxError.toExponential(3));
}

checkRepresentations();
checkInverse();
checkOperators();
