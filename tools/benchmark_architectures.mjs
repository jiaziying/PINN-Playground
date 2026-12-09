/**
 * Benchmark the exported browser model engine on a JavaScript CPU runtime.
 * Run: node tools/benchmark_architectures.mjs
 * Measures field and residual calculation, without Canvas drawing or screen paint.
 */
import os from 'node:os';
import {performance} from 'node:perf_hooks';
globalThis.window=globalThis;
await import('../web/architecture_models.js');
await import('../web/architecture_runtime.js');
const runtime=window.PINN_ARCH_RUNTIME;
const models=window.PINN_ARCHITECTURES.models;
const modelIds=['tanh','fourier','siren'];
const sampleCount=30;
const values=Object.fromEntries(modelIds.map(id=>[id,[]]));
const warmTimes=[0.11,0.33,0.55,0.77,0.99];
for(const t of warmTimes)for(const id of modelIds)runtime.slice(models[id],t);
for(let sample=0;sample<sampleCount;sample++){
  // Rotate model order. Stagger times so no reference-field cache hit is shared across models.
  for(let k=0;k<modelIds.length;k++){
    const modelIndex=(k+sample)%modelIds.length;
    const id=modelIds[modelIndex];
    const t=(sample+0.25*(modelIndex+1))/sampleCount;
    const start=performance.now();
    const result=runtime.slice(models[id],t);
    const duration=performance.now()-start;
    if(!Number.isFinite(result.l2)||!Number.isFinite(result.rms))throw new Error('Invalid grid evaluation: '+id);
    values[id].push(duration);
  }
}
function rounded(n){return Math.round(n*100)/100;}
const modelsMs={};
for(const id of modelIds){
  const timed=values[id].sort((a,b)=>a-b);
  modelsMs[id]={
    median:rounded((timed[sampleCount/2-1]+timed[sampleCount/2])/2),
    p95:rounded(timed[Math.ceil(.95*sampleCount)-1]),
    min:rounded(timed[0]),max:rounded(timed.at(-1))
  };
}
console.log(JSON.stringify({
  runtime:process.version,engine:'V8 '+process.versions.v8,machine:os.cpus()[0]?.model,
  workload:'1 uncached 43 x 43 time slice and 36 residual probes, 1 model per call',
  units:'milliseconds',warmups:warmTimes.length,samplesPerModel:sampleCount,
  exclusions:'DOM, canvas painting, animation scheduling, screen refresh, network and warmup',
  modelsMs
},null,2));
