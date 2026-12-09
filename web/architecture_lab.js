/* Controlled architecture experiment. The four original physics runs keep their own controls. */
(() => {
  'use strict';
  const bundle = window.PINN_ARCHITECTURES;
  const runtime = window.PINN_ARCH_RUNTIME;
  const experiment = document.getElementById('experiment');
  if (!bundle || !runtime || !experiment || document.getElementById('architecture-lab')) return;

  const ids = ['tanh','fourier','siren'];
  const sides = ['left','right'];
  const names = {tanh:'Tanh MLP',fourier:'Fourier-feature MLP',siren:'SIREN'};
  const descriptions = {
    tanh:'Three coordinates enter a network with three tanh hidden layers.',
    fourier:'Four fixed frequency vectors add four sine and four cosine features before the tanh layers.',
    siren:'The network takes raw coordinates and uses a sine activation inside each hidden layer.'
  };
  const state = {left:'tanh',right:'fourier',field:'error',t:0.76,x:0.47,y:0.54,layer:1,unit:1,mode:2,history:1};
  const cache = new Map();
  let opened = false;
  let scheduled = false;
  let timingEnabled = false;
  let timingRevision = 0;
  const timingSamples = new Map();
  const lab = document.createElement('section');
  lab.id = 'architecture-lab';
  lab.hidden = true;
  lab.setAttribute('aria-labelledby','arch-title');
  const switcher = document.createElement('div');
  switcher.className = 'arch-switch';
  switcher.setAttribute('role','group');
  switcher.setAttribute('aria-label','Choose an experiment');
  switcher.innerHTML = '<button type="button" data-arch-mode="physics" aria-pressed="true">Physics loss &amp; wave speed</button><button type="button" data-arch-mode="architectures" aria-pressed="false">Compare architectures</button>';
  const archive = document.getElementById('wave-legacy-body') || experiment;
  archive.prepend(switcher,lab);

  const options = ids.map(id=>'<option value="'+id+'">'+names[id]+'</option>').join('');
  function fieldMarkup(side) {
    return '<div class="arch-axes"><div class="arch-axis-y" aria-hidden="true"><span>1</span><span>y</span><span>0</span></div><div class="arch-plot-frame">'
      +'<canvas width="280" height="280" role="img" data-arch="field" data-map="'+side+'"></canvas><i class="arch-cross" aria-hidden="true"></i></div>'
      +'<div class="arch-axis-x" aria-hidden="true"><span>0</span><span>x</span><span>1</span></div></div>';
  }
  function modelCard(side) {
    return '<article class="arch-card arch-'+side+'" data-arch-card="'+side+'"><label class="arch-model-label" for="arch-'+side+'-model">'+(side==='left'?'First model':'Second model')+'</label>'
      +'<select id="arch-'+side+'-model">'+options+'</select><p class="arch-desc" data-arch="description"></p>'
      +'<dl class="arch-metrics"><div><dt>Relative L2 error</dt><dd data-arch="l2">—</dd></div><div><dt>Residual RMS</dt><dd data-arch="rms">—</dd></div></dl>'
      +fieldMarkup(side)+'<p class="arch-range" data-arch="range"></p></article>';
  }
  function slider(id,label,value) {
    return '<label class="arch-slider" for="arch-'+id+'"><span>'+label+' <output id="arch-'+id+'-value">'+value+'</output></span><input type="range" min="0" max="1" step="0.01" value="'+value+'" id="arch-'+id+'"></label>';
  }
  function pointCard(side) {
    return '<article class="arch-point-card arch-'+side+'" data-arch-point="'+side+'"><h4 data-arch="name"></h4><p class="arch-chain" data-arch="path"></p>'
      +'<details><summary>Input values entering the first layer</summary><p class="arch-input-values" data-arch="encoding"></p></details>'
      +'<dl class="arch-derivatives">'+[['Hidden activation','activation'],['Predicted height u','u'],['Time curvature uₜₜ','dtt'],['Spatial curvature uₓₓ','dxx'],['Spatial curvature uᵧᵧ','dyy'],['PDE residual r','residual']].map(([label,key])=>'<div><dt>'+label+'</dt><dd data-arch="'+key+'"></dd></div>').join('')+'</dl></article>';
  }
  lab.innerHTML = '<header class="arch-header"><h2 id="arch-title">How does the network represent a wave?</h2><p>Compare two architectures trained on the same measurements and the same two-dimensional wave equation.</p></header>'
    +'<section class="arch-panel" aria-label="Wave field comparison"><div class="arch-controls">'+slider('time','Evaluation time <i>t</i>',state.t.toFixed(2))
    +'<div class="arch-segments" role="group" aria-label="Quantity shown on both maps"><button type="button" data-arch-field="error" aria-pressed="true">Absolute error</button><button type="button" data-arch-field="prediction" aria-pressed="false">Predicted wave</button></div></div>'
    +'<button type="button" id="arch-timing-jump" hidden>Timing results ↓</button><p class="arch-conditions">Wave speed <b>c = 1</b> <span>·</span> Physics weight <b>λ = 0.3</b> <span>·</span> <b>1,250</b> Adam steps <span>·</span> Checkpoint seed <b>'+bundle.representativeSeed+'</b></p>'
    +'<div class="arch-columns">'+sides.map(modelCard).join('')+'</div>'
    +'<div class="arch-scale-row"><span data-arch="map-key">Absolute error |u − uref|</span><div class="arch-scale"><span id="arch-scale-min">0</span><i></i><span>1</span></div><span>Shared by both maps</span></div>'
    +'<p class="arch-help">Relative L2 compares the field to the exact solution on a 43 × 43 grid at this time. Residual RMS uses 36 spatial probes in the true wave equation. Map colors clip at the scale endpoints.</p>'
    +'<details id="arch-reference"><summary>Show the exact wave at this time</summary><div class="arch-reference-inner">'+fieldMarkup('reference')+'<div><h4>Analytical reference</h4><p>The exact solution is the sum of two standing waves on the unit square. Compare either prediction to this same field.</p><div class="arch-scale-row"><span>Wave height</span><div class="arch-scale arch-wave"><span>−1</span><i></i><span>1</span></div></div></div></div></details></section>'
    +'<section class="arch-panel" aria-labelledby="arch-point-title"><h3 id="arch-point-title">Follow one coordinate through both networks</h3>'
    +'<p class="arch-sub">Click either map or move the sliders. Both columns evaluate the same (t, x, y). Choose a hidden unit to see its actual activation.</p><p id="arch-coordinate"></p><button id="arch-return-learn" type="button" hidden>Return to the Learn point ↗</button>'
    +'<div class="arch-point-controls">'+slider('x','Position x',state.x)+slider('y','Position y',state.y)
    +'<label>Hidden layer<select id="arch-layer"><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></label><label>Neuron<select id="arch-unit">'+Array.from({length:48},(_,i)=>'<option value="'+(i+1)+'">'+(i+1)+'</option>').join('')+'</select></label></div>'
    +'<div class="arch-columns">'+sides.map(pointCard).join('')+'</div><p class="arch-help">For this benchmark, r = uₜₜ − uₓₓ − uᵧᵧ. The derivatives describe local curvature of the prediction. Neuron numbers identify positions within each model; separately trained neurons can represent different features.</p></section>'
    +'<section class="arch-panel" aria-labelledby="arch-modes-title"><div class="arch-panel-head"><div><h3 id="arch-modes-title">Which part of the wave does each model recover?</h3><p class="arch-sub">The field contains a strong first spatial mode and a weaker second one. A projected amplitude measures how much of that shape appears in a predicted field.</p></div>'
    +'<label>Spatial mode<select id="arch-mode-choice"><option value="1">First mode</option><option value="2" selected>Second mode</option></select></label></div>'
    +'<p class="arch-math" id="arch-mode-formula"></p><div class="arch-legend" id="arch-mode-legend"></div><div class="arch-chart" id="arch-mode-chart"></div><p class="arch-help" id="arch-mode-reading"></p></section>'
    +'<section class="arch-panel" aria-labelledby="arch-history-title"><div class="arch-panel-head"><div><h3 id="arch-history-title">How did training progress?</h3><p class="arch-sub">These are recorded training losses for the two displayed checkpoints. The evaluation-time slider selects a physical time after training.</p></div>'
    +'<label>Loss term<select id="arch-history-choice"><option value="1">Weighted total</option><option value="2">Observation MSE</option><option value="3">Unweighted PDE MSE</option></select></label></div>'
    +'<div class="arch-legend" id="arch-history-legend"></div><div class="arch-chart" id="arch-history-chart"></div><label class="arch-slider arch-history-slider">Recorded optimization step <output id="arch-history-step-value"></output><input id="arch-history-step" type="range" min="0" max="50" step="1" value="50"></label><p class="arch-help" id="arch-history-reading"></p></section>'
    +'<section class="arch-panel" id="arch-results" aria-labelledby="arch-results-title"><h3 id="arch-results-title">Does the comparison hold across initializations?</h3><p class="arch-sub" id="arch-results-note"></p>'
    +'<div class="arch-table-wrap"><table><caption>Held-out space–time diagnostics · mean ± sample standard deviation</caption><thead><tr><th scope="col">Architecture</th><th scope="col">Parameters</th><th scope="col">Relative L2</th><th scope="col">Residual RMS</th><th scope="col">L2, t &lt; 0.67</th><th scope="col">L2, t ≥ 0.67</th><th scope="col">Mode 2 MAE</th></tr></thead><tbody id="arch-table-body"></tbody></table></div>'
    +'<p class="arch-help">Relative L2 uses 1,200 fixed space–time points; residual RMS uses 180 fixed probes. The later interval has no labeled interior wave heights. PDE constraints still cover the full time domain. Mode 2 MAE averages absolute amplitude error across the 41 sampled times.</p></section>'
    +'<details class="arch-panel" id="arch-timing-panel"><summary>Measure update time on this device</summary><p class="arch-help">Start recording, then move the evaluation-time slider in separate steps. Each sample runs from the slider input event to the second animation-frame callback, including scheduling and field updates. The browser’s screen-paint time is outside this measurement. Revisited times can use cached fields.</p>'
    +'<div class="arch-timing-actions"><button type="button" id="arch-timing-toggle" aria-pressed="false">Start recording</button><button type="button" id="arch-timing-reset">Reset this pair</button></div>'
    +'<p id="arch-timing-status" class="arch-help" role="status"></p></details>';

  const byId=id=>document.getElementById(id);
  const node=(container,key)=>container.querySelector('[data-arch="'+key+'"]');
  const getModel=side=>bundle.models[state[side]];
  const timingKey=()=>ids.filter(id=>id===state.left||id===state.right).join('/');
  function showTiming(){
    const samples=timingSamples.get(timingKey())||[];
    const n=samples.length;
    const start=byId('arch-timing-toggle'),jump=byId('arch-timing-jump');
    start.textContent=timingEnabled?'Stop recording':'Start recording';
    start.setAttribute('aria-pressed',String(timingEnabled));
    jump.hidden=!timingEnabled;
    jump.textContent='Timing results · n = '+n+' ↓';
    const leading=(timingEnabled?'Recording':'Stopped')+' · '+names[state.left]+' / '+names[state.right]+' · n = '+n+'. ';
    if(n<3){byId('arch-timing-status').textContent=leading+'Median and p95 appear after 3 separate updates.';return;}
    const sorted=[...samples].sort((a,b)=>a-b);
    const median=(sorted[Math.floor((n-1)/2)]+sorted[Math.floor(n/2)])/2;
    const p95=sorted[Math.ceil(n*0.95)-1];
    byId('arch-timing-status').textContent=leading+'Median '+median.toFixed(1)+' ms · p95 '+p95.toFixed(1)+' ms. Summary uses the latest 50 or fewer updates for this pair.';
  }
  function stopTiming(){
    timingEnabled=false;
    timingRevision++;
    showTiming();
  }
  function canSample(){
    return timingEnabled && opened && experiment.classList.contains('active') && !document.hidden;
  }
  const cards=sides.map(side=>lab.querySelector('[data-arch-card="'+side+'"]'));
  const points=sides.map(side=>lab.querySelector('[data-arch-point="'+side+'"]'));
  const signed = number => Math.abs(number)>=0.0001 || number===0 ? number.toFixed(4) : number.toExponential(2);
  const percent = x => (100*x).toFixed(1)+'%';
  function markMap() {
    for (const cross of lab.querySelectorAll('.arch-cross')) {
      cross.style.left=(100*state.x)+'%';
      cross.style.top=(100*(1-state.y))+'%';
    }
  }
  function showPoint() {
    byId('arch-coordinate').textContent='(t, x, y) = ('+[state.t,state.x,state.y].map(v=>v.toFixed(2)).join(', ')+')';
    for (const key of ['x','y']) {
      byId('arch-'+key).value=String(state[key]);
      byId('arch-'+key+'-value').textContent=state[key].toFixed(2);
    }
    markMap();
    for (const [i,side] of sides.entries()) {
      const model=getModel(side);
      const d=runtime.differentiate(model,state.t,state.x,state.y);
      const trace=runtime.trace(model,state.t,state.x,state.y);
      const fourier=model.inputEncoding.type==='fourier';
      const input=trace[fourier?1:0];
      const preFirst=fourier?'11 input features: t, x, y, sin₁…sin₄, cos₁…cos₄':'3 input coordinates: t, x, y';
      node(points[i],'name').textContent=names[model.id];
      node(points[i],'path').textContent=fourier?'Coordinates → Fourier encoding → tanh layers → wave height':model.id==='siren'?'Coordinates → sine layers → wave height':'Coordinates → tanh layers → wave height';
      node(points[i],'encoding').textContent=preFirst+' = ['+Array.from(input,x=>signed(x)).join(', ')+']';
      const activation=trace[state.layer+(fourier?1:0)][state.unit-1];
      node(points[i],'activation').textContent=signed(activation);
      for (const [key,v] of Object.entries({u:d.prediction,dtt:d.dtt,dxx:d.dxx,dyy:d.dyy,residual:d.residual})) node(points[i],key).textContent=signed(v);
    }
  }
  function getSlice(id) {
    const key=id+'@'+state.t.toFixed(2);
    if (cache.has(key)) return cache.get(key);
    const result=runtime.slice(bundle.models[id],state.t);
    if(cache.size>=9) cache.delete(cache.keys().next().value);
    cache.set(key,result);
    return result;
  }
  function mapSummary(values) {
    let low=Infinity, high=-Infinity;
    for(const x of values){low=Math.min(low,x);high=Math.max(high,x);}
    return signed(low)+' to '+signed(high);
  }
  function paintFields(){
    const error=state.field==='error', title=error?'Absolute error':'Predicted wave height';
    lab.dataset.quantity=state.field;
    for(const b of lab.querySelectorAll('[data-arch-field]'))b.setAttribute('aria-pressed',String(b.dataset.archField===state.field));
    node(lab,'map-key').textContent=error?'Absolute error |u − uref|':'Predicted wave height';
    byId('arch-scale-min').textContent=error?'0':'−1';
    for(const [i,side] of sides.entries()){
      const id=state[side], slice=getSlice(id), card=cards[i], canvas=node(card,'field');
      node(card,'description').textContent=descriptions[id];
      node(card,'l2').textContent=percent(slice.l2);
      node(card,'rms').textContent=slice.rms.toFixed(3);
      paintHeatmap(canvas,slice[state.field],slice.side,error);
      canvas.setAttribute('aria-label',names[id]+' '+title+', time '+state.t.toFixed(2)+', x and y in [0,1].');
      node(card,'range').textContent='Sampled range: '+mapSummary(slice[state.field]);
    }
    if(byId('arch-reference').open){
      const exact=lab.querySelector('[data-map="reference"]'), slice=getSlice(state.left);
      paintHeatmap(exact,slice.reference,slice.side,false);
      exact.setAttribute('aria-label','Exact wave height at t = '+state.t.toFixed(2));
    }
  }
  const palette={reference:'#e0edf4',left:'#66e3cb',right:'#c2a4fc'};
  function chartLegend(id,series){
    const legend=byId(id);legend.replaceChildren();
    for(const line of series){
      const item=document.createElement('span'),mark=document.createElement('i');
      mark.style.borderColor=palette[line.key];mark.className='arch-line-'+line.key;
      item.append(mark,document.createTextNode(line.name));legend.append(item);
    }
  }
  function lineChart(host,series,config){
    const W=680,H=160, L=62,R=15,T=12,B=29;
    const seriesValues=series.flatMap(line=>line.data.map(p=>p[1])).filter(Number.isFinite);
    const low=config.low??Math.floor(Math.min(...seriesValues)), high=config.high??Math.ceil(Math.max(...seriesValues));
    const dx=W-L-R,dy=H-T-B;
    const X=x=>L+dx*(x-config.xMin)/(config.xMax-config.xMin);
    const Y=y=>T+dy*(high-y)/Math.max(1e-8,high-low);
    const ys=config.yTicks??Array.from({length:Math.max(2,high-low+1)},(_,i)=>low+i);
    const number=n=>Number(n.toFixed(2));
    let markup='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+config.title+'"><title>'+config.title+'</title>';
    for(const y of ys) {
      markup+='<line class="arch-gridline" x1="'+L+'" y1="'+Y(y)+'" x2="'+(W-R)+'" y2="'+Y(y)+'"/><text x="'+(L-8)+'" y="'+(Y(y)+4)+'" text-anchor="end">'+config.yLabel(y)+'</text>';
    }
    for(const x of config.xTicks){
      markup+='<text x="'+X(x)+'" y="'+(H-8)+'" text-anchor="middle">'+number(x)+'</text>';
    }
    for(const line of series){
      const pts=line.data.filter(p=>Number.isFinite(p[1])).map(p=>number(X(p[0]))+','+number(Y(p[1]))).join(' ');
      markup+='<polyline points="'+pts+'" fill="none" stroke="'+palette[line.key]+'" stroke-width="2.3" vector-effect="non-scaling-stroke" stroke-dasharray="'+(line.key==='reference'?'4 4':line.key==='right'?'8 3':'none')+'"/>';
    }
    if(config.at!==undefined)markup+='<line class="arch-cursor" x1="'+X(config.at)+'" x2="'+X(config.at)+'" y1="'+T+'" y2="'+(H-B)+'"/>';
    host.innerHTML=markup+'</svg>';
  }
  function showModes(){
    const k=state.mode, points=getModel('left').modeTrace;
    const series=[{key:'reference',name:'Exact',data:points.map(p=>[p.t,p['reference'+k]])},...sides.map(side=>({key:side,name:names[state[side]],data:getModel(side).modeTrace.map(p=>[p.t,p['predicted'+k]])}))];
    byId('arch-mode-formula').textContent=k===1?'First-mode shape: sin(πx) sin(πy)':'Second-mode shape: sin(2πx) sin(πy)';
    chartLegend('arch-mode-legend',series);
    const a=Math.max(...series.flatMap(s=>s.data.map(p=>Math.abs(p[1]))));
    const span=Math.max(0.2,Math.ceil(a*10)/10);
    lineChart(byId('arch-mode-chart'),series,{title:'Projected modal amplitude versus time',xMin:0,xMax:1,xTicks:[0,.25,.5,.75,1],low:-span,high:span,yTicks:[-span,0,span],yLabel:y=>y.toFixed(1),at:state.t});
    const near=points.reduce((best,p,i)=>Math.abs(p.t-state.t)<Math.abs(points[best].t-state.t)?i:best,0);
    byId('arch-mode-reading').textContent='Horizontal axis: physical time t. Vertical axis: signed mode amplitude. Nearest saved sample at t = '+points[near].t.toFixed(3)+' — '+series.map(s=>s.name+' '+signed(s.data[near][1])).join(' · ')+'.';
  }
  const logLoss=v=>Math.log10(Math.max(v,1e-12));
  function showHistory(){
    const k=state.history, logIndex=byId('arch-history-step');
    const length=Math.min(...sides.map(side=>getModel(side).history.length));
    logIndex.max=String(length-1);
    const selected=Math.min(length-1,Number(logIndex.value));
    const series=sides.map(side=>({key:side,name:names[state[side]],data:getModel(side).history.map(r=>[r[0],logLoss(r[k])])}));
    const step=getModel('left').history[selected][0];
    chartLegend('arch-history-legend',series);
    lineChart(byId('arch-history-chart'),series,{title:'Recorded training loss versus Adam step, logarithmic loss axis',xMin:0,xMax:1250,xTicks:[0,250,500,750,1000,1250],yLabel:y=>'10^'+y,at:step});
    byId('arch-history-step-value').textContent=String(step);
    byId('arch-history-reading').textContent='Horizontal axis: Adam step. Vertical axis: loss on a logarithmic scale. Recorded step '+step+' — '+sides.map(side=>names[state[side]]+' '+signed(getModel(side).history[selected][k])).join(' · ')+'.';
  }
  function aggregate(runs,metric,asPercent){
    const values=runs.map(run=>run.metrics[metric]), mean=values.reduce((a,b)=>a+b,0)/values.length;
    const sd=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/(values.length-1));
    return asPercent?(mean*100).toFixed(2)+' ± '+(sd*100).toFixed(2)+'%':mean.toFixed(3)+' ± '+sd.toFixed(3);
  }
  function showResults(){
    byId('arch-results-note').textContent='Each row combines seeds '+bundle.seeds.join(', ')+'. The interactive fields above use seed '+bundle.representativeSeed+'. All architectures use 56 labeled interior observations, shared training constraints and collocation points, and 1,250 Adam steps at learning rate '+bundle.models.tanh.training.learningRate+'.';
    const body=byId('arch-table-body');
    body.innerHTML=ids.map(id=>{
      const model=bundle.models[id],metrics=[['relativeL2',true],['residualRms',false],['earlyL2',true],['lateL2',true],['mode2MAE',false]];
      return '<tr><th scope="row">'+names[id]+'</th><td>'+model.parameters.toLocaleString('en-US')+'</td>'+metrics.map(([key,pct])=>'<td>'+aggregate(model.runs,key,pct)+'</td>').join('')+'</tr>';
    }).join('');
  }
  function setMode(on){
    opened=on;
    if(!on && timingEnabled)stopTiming();
    archive.classList.toggle('arch-open',on);
    lab.hidden=!on;
    for(const b of switcher.querySelectorAll('button'))b.setAttribute('aria-pressed',String((b.dataset.archMode==='architectures')===on));
    if(on){paintFields();showPoint();showModes();showHistory();}
  }
  for(const b of switcher.querySelectorAll('button'))b.addEventListener('click',()=>setMode(b.dataset.archMode==='architectures'));
  for(const [i,side] of sides.entries()){
    const select=byId('arch-'+side+'-model');
    select.value=state[side];
    select.addEventListener('change',()=>{
      timingRevision++;
      const other=sides[1-i], previous=state[side];
      state[side]=select.value;
      if(state[side]===state[other]){state[other]=previous;byId('arch-'+other+'-model').value=previous;}
      paintFields();showPoint();showModes();showHistory();showTiming();
    });
  }
  for(const button of lab.querySelectorAll('[data-arch-field]'))button.addEventListener('click',()=>{timingRevision++;state.field=button.dataset.archField;paintFields();});
  byId('arch-time').addEventListener('input',event=>{
    const start=canSample()?performance.now():null;
    const t=Number(event.target.value);
    if(t===state.t)return;
    const revision=++timingRevision;
    state.t=t;
    byId('arch-time-value').textContent=state.t.toFixed(2);
    if(scheduled)return;
    scheduled=true;
    requestAnimationFrame(()=>{
      scheduled=false;
      if(opened){paintFields();showPoint();showModes();}
      if(start===null||revision!==timingRevision||!canSample())return;
      requestAnimationFrame(()=>{
        if(revision!==timingRevision||!canSample())return;
        const key=timingKey(), samples=timingSamples.get(key)||[];
        samples.push(performance.now()-start);
        if(samples.length>50)samples.shift();
        timingSamples.set(key,samples);
        showTiming();
      });
    });
  });
  byId('arch-timing-toggle').addEventListener('click',()=>{
    if(timingEnabled){stopTiming();return;}
    timingEnabled=true;timingRevision++;showTiming();
    byId('arch-time').focus({preventScroll:true});
    byId('arch-time').scrollIntoView({block:'center',behavior:'auto'});
  });
  byId('arch-timing-reset').addEventListener('click',()=>{
    timingRevision++;timingSamples.delete(timingKey());showTiming();
  });
  byId('arch-timing-jump').addEventListener('click',()=>{
    const toggle=byId('arch-timing-toggle');
    toggle.focus({preventScroll:true});toggle.scrollIntoView({block:'center',behavior:'auto'});
  });
  byId('arch-timing-panel').addEventListener('toggle',()=>{
    if(timingEnabled&&!byId('arch-timing-panel').open)stopTiming();
  });
  document.addEventListener('visibilitychange',()=>{if(timingEnabled&&document.hidden)stopTiming();});
  for(const key of ['x','y','layer','unit']){
    const control=byId('arch-'+key);
    control.addEventListener(control.tagName==='SELECT'?'change':'input',()=>{state[key]=Number(control.value);showPoint();});
  }
  for(const canvas of lab.querySelectorAll('[data-map]'))canvas.addEventListener('click',event=>{
    const box=canvas.getBoundingClientRect();
    if(!box.width||!box.height)return;
    const unit=v=>Math.round(Math.max(0,Math.min(1,v))*100)/100;
    state.x=unit((event.clientX-box.left)/box.width);state.y=unit(1-(event.clientY-box.top)/box.height);
    showPoint();
  });
  byId('arch-reference').addEventListener('toggle',()=>{if(opened && byId('arch-reference').open)paintFields();});
  byId('arch-mode-choice').addEventListener('change',e=>{state.mode=Number(e.target.value);showModes();});
  byId('arch-history-choice').addEventListener('change',e=>{state.history=Number(e.target.value);showHistory();});
  byId('arch-history-step').addEventListener('input',showHistory);
  // Existing cross-page links lead to the original checkpoint controls.
  document.addEventListener('click',event=>{
    const tab=event.target.closest?.('[data-view],[data-go]');
    if(timingEnabled && tab && (tab.dataset.view||tab.dataset.go)!=='experiment')stopTiming();
    if(opened && event.target.closest?.('#wp-inspect,[data-go="experiment"],#wlb-action') && !experiment.contains(event.target))setMode(false);
  },true);
  showResults();
  showTiming();
  const open=()=>{
    if(!experiment.classList.contains('active'))document.querySelector('.nav-link[data-view="experiment"]').click();
    setMode(true);
  };
  const lessonAction=byId('wp-inspect');
  if(lessonAction) {
    const jump=document.createElement('button');
    jump.id='arch-from-learn';
    jump.type='button';
    jump.textContent='Compare architectures at this point ↗';
    const lessonActions=document.createElement('div');
    lessonActions.className='arch-lesson-actions';
    lessonAction.before(lessonActions);
    lessonActions.append(lessonAction,jump);
    const returnButton=byId('arch-return-learn');
    const focusAfterTabNavigation=target=>requestAnimationFrame(()=>requestAnimationFrame(()=>{
      target.focus({preventScroll:true});
      target.scrollIntoView({block:'center',behavior:'auto'});
    }));
    jump.addEventListener('click',()=>{
      if (window.WaveExperiments) {
        window.WaveExperiments.fromLearn('representation');
        return;
      }
      for(const axis of ['t','x','y'])state[axis]=Number(byId('wp-'+axis).value);
      byId('arch-time').value=String(state.t);
      byId('arch-time-value').textContent=state.t.toFixed(2);
      returnButton.hidden=false;
      open();
      const title=byId('arch-point-title');
      title.tabIndex=-1;
      focusAfterTabNavigation(title);
    });
    returnButton.addEventListener('click',()=>{
      document.querySelector('.nav-link[data-view="learn"]').click();
      document.querySelector('.lesson-tab[data-lesson="residual"]').click();
      returnButton.hidden=true;
      focusAfterTabNavigation(jump);
    });
  }
  window.PINN_ARCH_LAB=Object.freeze({open, showPhysics:()=>setMode(false)});
  if(archive===experiment && window.location?.hash==='#architectures')open();
})();
