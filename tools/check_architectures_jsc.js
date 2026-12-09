// Execute the production evaluator in the Apple JavaScriptCore CLI, without a WebView.
var window = {};
load("web/architecture_models.js");
load("web/architecture_runtime.js");
const runtime = window.PINN_ARCH_RUNTIME;
const fixtures = JSON.parse(readFile("architecture_runs/parity.json"));
const grids = JSON.parse(readFile("architecture_runs/grid_parity.json"));
const result = {engine:"system JavaScriptCore CLI",scope:"Numerical evaluation only; no rendering", models:{}};
for (const [id,model] of Object.entries(window.PINN_ARCHITECTURES.models)) {
  let worstPrediction=0, worstSecond=0, worstResidual=0, worstGridL2=0, worstGridRMS=0;
  for (const row of fixtures[id]) {
    const actual = runtime.differentiate(model,row.t,row.x,row.y);
    worstPrediction = Math.max(worstPrediction,Math.abs(actual.prediction-row.prediction));
    for (const k of ["dtt","dxx","dyy"]) worstSecond=Math.max(worstSecond,Math.abs(actual[k]-row[k]));
    worstResidual=Math.max(worstResidual,Math.abs(actual.residual-row.residual));
  }
  for (const row of grids[id]) {
    const slice=runtime.slice(model,row.t);
    worstGridL2=Math.max(worstGridL2,Math.abs(slice.l2-row.l2));
    worstGridRMS=Math.max(worstGridRMS,Math.abs(slice.rms-row.rms));
  }
  if (!(worstPrediction<1e-5 && worstSecond<1e-4 && worstResidual<2e-4 && worstGridL2<1e-5 && worstGridRMS<2e-4)) throw Error('Failed '+id);
  result.models[id]={points:fixtures[id].length,times:grids[id].length,worstPrediction,worstSecond,worstResidual,worstGridL2,worstGridRMS};
}
print(JSON.stringify(result,null,2));
