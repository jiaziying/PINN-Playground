/* The representation comparison owns its controls and reuses saved checkpoints. */
(() => {
  'use strict';
  const modelOrder=['tanh','fourier','siren','gated','rbf'];
  const names={tanh:'Tanh MLP',fourier:'Fourier-feature MLP',siren:'SIREN',gated:'Gated MLP',rbf:'Gaussian RBF'};
  const introductions = {
    tanh: 'A multilayer perceptron (MLP) combines smooth, S-shaped tanh responses. Together they can approximate the gradual changes in height of a long wave.',
    fourier: 'This MLP adds sine and cosine values at several fixed frequencies to its inputs. Those repeating patterns give it a starting point for representing different wavelengths.',
    siren: 'SIREN applies a sine inside every hidden layer. The network learns how quickly these responses oscillate in space and time to represent crests and troughs.',
    gated: 'Two branches learn different patterns from the same coordinates. A learned gate sets how much each pattern contributes at each position and time.',
    rbf: 'Each Gaussian radial basis function (RBF) responds most strongly near one learned point in space and time. Combining these local responses lets the network build up the shape of the wave.'
  };
  const colors={exact:'#e7eef5',a:'#6be7d5',b:'#d3a7ff'};
  const mounted=new WeakMap();
  const clamp=v=>Math.max(0,Math.min(1,v));
  const format=(v,places=3)=>Math.abs(v)<.5*10**-places?(0).toFixed(places):v.toFixed(places);
  const percent=v=>(100*v).toFixed(1)+'%';
  const options=modelOrder.map(id=>'<option value="'+id+'">'+names[id]+'</option>').join('');
  const axisSlider=(id,label,value)=>'<label class="rep-axis-input">'+label+' <output data-rep-out="'+id+'">'+value.toFixed(2)+'</output><input aria-label="'+label+'" data-rep-'+id+' type="range" min="0" max="1" step="0.01" value="'+value+'"></label>';
  const axisMap=id=>'<div class="rep-axes"><div class="rep-axis-y"><span>1</span><b>y</b><span>0</span></div><div class="rep-field"><canvas role="img" tabindex="0" data-rep-map="'+id+'" width="300" height="300"></canvas><i class="rep-center-guide" aria-hidden="true"></i><i class="rep-cross"></i></div><div class="rep-axis-x"><span>0</span><b>x</b><span>1</span></div></div>';
  const sides = ['a', 'b'];
  const caseLabels = {smooth:'1-cycle ripple', higher:'3-cycle ripple'};
  const rippleTime = .35;
  function rippleIcon(cycles) {
    const points = Array.from({length:73}, (_,i)=>{
      const x=i/72;
      return (2+42*x).toFixed(2)+','+(8-5.5*Math.sin(2*Math.PI*cycles*x)).toFixed(2);
    });
    return '<svg class="rep-ripple-icon" viewBox="0 0 46 16" aria-hidden="true" focusable="false"><line x1="2" x2="44" y1="8" y2="8"/><polyline points="'+points.join(' ')+'"/></svg>';
  }
  const modelSelect = (side, where) =>
    '<label class="rep-select-label rep-'+side+'">Model '+side.toUpperCase()+
    '<select data-rep-choice="'+side+'" id="rep-'+where+'-'+side+'">'+options+'</select></label>';

  function mapCard(id) {
    const title = id === 'exact' ? '<div class="rep-map-title">Exact solution</div>' : '<div class="rep-map-title" data-rep-map-title="'+id+'"></div>';
    return '<article class="rep-map-card rep-'+id+'">'+title+axisMap(id)+
      '<p data-rep-metrics="'+id+'"></p></article>';
  }

  function setupMarkup() {
    return `<header class="water-intro">
      <h2>Compare network architectures</h2>
      <p>In Learn with physics, you changed the loss. Here all five networks train with the same two-dimensional wave equation and physics-loss weight (λ = 0.3).</p>
    </header>
    <div class="water-path rep-path-nav" role="group" aria-label="Architecture comparison steps">
      <button type="button" data-rep-step="structure" aria-controls="rep-structure"><span>1</span>Compare the structures</button>
      <button type="button" data-rep-step="predictions" aria-controls="rep-predictions"><span>2</span>Compare the predictions</button>
    </div>
    <section class="water-investigation" id="rep-structure" data-rep-pane="structure" aria-labelledby="rep-structure-question">
      <div class="water-text rep-section-head">
        <h3 id="rep-structure-question" tabindex="-1">How does each network turn coordinates into a prediction?</h3>
        <p>All five networks take the same time <i>t</i> and position (<i>x</i>, <i>y</i>) and predict one wave height <i>u</i>. They differ in how they build that prediction.</p>
        <dl class="rep-model-guide">${modelOrder.map(id=>'<div><dt>'+names[id]+'</dt><dd>'+introductions[id]+'</dd></div>').join('')}</dl>
      </div>
      <div class="rep-read-guide">
        <h4>Read two networks side by side</h4>
        <p>Click a dot to see its output. Up to six incoming connections are highlighted, ranked by absolute weight among the visible neurons.</p>
        <div class="rn-legend"><span><i></i>Positive weight</span><span><i class="negative"></i>Negative weight</span><span>Thicker line = larger absolute weight</span></div>
      </div>
      <div class="rep-pair">${sides.map(id=>'<article class="rep-diagram-card rep-'+id+'">'+modelSelect(id,'diagram')+'<div data-rep-network="'+id+'"></div></article>').join('')}</div>
      <div class="rep-inputs" data-rep-point tabindex="-1">
        <h4>Change the input to get a new prediction</h4>
        <div class="rep-coords">${axisSlider('input-time','Time t',.76)}${axisSlider('x','Position x',.47)}${axisSlider('y','Position y',.54)}</div>
        <p class="rep-help" data-rep-input-case></p>
      </div>
    </section>
    <button class="water-next" type="button" data-rep-next>Next · Compare the predictions →</button>
    <section class="water-investigation" id="rep-predictions" data-rep-pane="predictions" aria-labelledby="rep-predictions-question" hidden>
      <div class="rep-shape-row"><span id="rep-shape-label">Ripple added at the start</span>
        <div class="water-switch" role="group" aria-labelledby="rep-shape-label">
          <button type="button" data-rep-case="smooth" aria-pressed="true">${rippleIcon(1)}${caseLabels.smooth}</button>
          <button type="button" data-rep-case="higher" aria-pressed="false">${rippleIcon(3)}${caseLabels.higher}</button>
        </div>
      </div>
      <div class="water-findings" data-rep-findings>
        <div class="water-text"><h3 id="rep-predictions-question" data-rep-question tabindex="-1"></h3>
          <p data-rep-design></p>
          <p data-rep-conclusion></p></div>
        <div class="water-results" data-rep-ranking><table><caption>1-cycle predictions</caption><thead><tr><th scope="col">Network</th><th scope="col">Relative height error</th></tr></thead><tbody data-rep-scores></tbody></table>
          <p class="water-result-note">Lower is better · average of three training runs</p>
          <details class="water-metric-help"><summary>How is the error measured?</summary><p>Each run is scored at 1,200 unseen points across space and time. We divide the overall size of the height errors by the overall size of the exact heights.</p><p data-rep-run-range></p></details>
        </div>
      </div>
      <div class="water-fields">
        <figure class="rep-profile" id="rep-centerline" data-rep-profile>
          <figcaption><h4 data-rep-profile-heading></h4>
            <p class="rep-caption" data-rep-profile-caption></p></figcaption>
          <div class="rep-legend" data-rep-lines></div>
          <div class="rep-chart" data-rep-slice></div>
        </figure>
        <div class="rep-view-controls" role="group" aria-labelledby="rep-controls-heading" aria-controls="rep-centerline rep-field-maps">
          <p id="rep-controls-heading">Controls for both views</p>
          <div class="rep-control-row">
            <div class="rep-model-picks">${sides.map(id=>modelSelect(id,'map')).join('')}</div>
            <div class="water-switch" role="group" aria-label="Quantity shown in both views">
              <button type="button" data-rep-field="prediction" aria-pressed="true">Water height</button>
              <button type="button" data-rep-field="error" aria-pressed="false">Height error</button>
            </div>
          </div>
          <div class="water-transport">
            <button type="button" data-rep-play aria-pressed="false">Play wave</button>
            <label class="water-time" for="rep-wave-time">Wave time <output data-rep-out="time">0.76</output></label>
            <input id="rep-wave-time" data-rep-time type="range" min="0" max="1" step=".01" value=".76">
            <button type="button" class="rep-ref-time" data-rep-ref-time>Show t = 0.35</button>
          </div>
        </div>
        <div class="water-field-head"><h4 data-rep-maps-heading></h4></div>
        <div class="rep-maps" id="rep-field-maps">${['exact','a','b'].map(mapCard).join('')}</div>
        <div class="water-keys">
          <span><i class="water-height-scale"></i>Height · trough (−1) to crest (+1)</span>
          <span data-rep-error-key hidden><i class="water-error-scale"></i>Absolute height error · dark 0 to bright 1 or more</span>
          <label class="water-observations"><input type="checkbox" data-rep-sensors> Show measurement sites</label>
        </div>
        <p class="water-footnote" data-rep-coverage hidden>Each dot on the exact solution marks the position of one of the 56 height readings.</p>
        <p class="rep-help">The horizontal guides mark the centerline used in the plot above. Both views show one training run.</p>
      </div>
      <details class="rep-extra"><summary>Check the wave equation at one point</summary>
        <p class="rep-equation"><i>u</i><sub>tt</sub> = <i>c</i><sup>2</sup>(<i>u</i><sub>xx</sub> + <i>u</i><sub>yy</sub>) <span>Wave speed <i>c</i> = 1 here</span></p>
        <p class="rep-caption"><i>u</i> is wave height. <i>u</i><sub>tt</sub> is its vertical acceleration at a fixed point. <i>u</i><sub>xx</sub> and <i>u</i><sub>yy</sub> measure how the height profile bends along the <i>x</i> and <i>y</i> directions.</p>
        <p class="rep-caption">Click a map or use its arrow keys to choose a point. A residual near zero means the two sides of the equation agree there.</p>
        <div class="rep-table-wrap"><table class="rep-point-table"><caption data-rep-point-at></caption><thead><tr><th>At this point</th><th>Exact</th><th data-rep-ha></th><th data-rep-hb></th></tr></thead><tbody data-rep-point-rows></tbody></table></div>
      </details>
      <p class="rep-extra" data-rep-ripple-conclusion hidden>The broad wave alone satisfies the wave equation, so the models can miss the three smaller ripples and still have a low physics loss. Measuring the starting wave height at more points near the ripple peaks and dips could help the models learn those details.</p>
    </section>`;
  }
  function drawMap(canvas,values,n,isError,observations) {
    const ctx=canvas.getContext('2d');
    if(!ctx)return;
    const tmp=document.createElement('canvas'); tmp.width=tmp.height=n;
    const small=tmp.getContext('2d'), image=small.createImageData(n,n);
    const lo=isError?[17,42,60]:[113,91,183],mid=isError?[60,135,154]:[17,42,60],hi=isError?[255,215,121]:[246,215,130];
    for(let j=0;j<n;j++)for(let i=0;i<n;i++) {
      const idx=(j*n+i)*4;
      const v=values[(n-1-j)*n+i], f=clamp(isError?v:(v+1)/2), a=f<.5?lo:mid,b=f<.5?mid:hi,g=f<.5?f*2:(f-.5)*2;
      for(let c=0;c<3;c++)image.data[idx+c]=Math.round(a[c]+(b[c]-a[c])*g);image.data[idx+3]=255;
    }
    small.putImageData(image,0,0);ctx.clearRect(0,0,canvas.width,canvas.height); ctx.drawImage(tmp,0,0,canvas.width,canvas.height);
    if(observations) for(const z of observations) {
      ctx.beginPath(); ctx.arc(z[1]*canvas.width,(1-z[2])*canvas.height,2.6,0,Math.PI*2); ctx.fillStyle='#fff';ctx.fill();ctx.strokeStyle='#092238';ctx.lineWidth=1.4;ctx.stroke();
    }
  }
  function drawLine(host,series,options) {
    const w=Math.max(260,Math.min(800,host.clientWidth || 600)),h=186,left=38,right=16,top=27,base=h-37;
    const ceiling=Math.max(.1,...series.flatMap(s=>s.values.map(p=>Math.abs(p[1]))));
    const max=Math.ceil(ceiling*10)/10;
    const min=options.isError?0:-max;
    const px=x=>left+x*(w-left-right),py=y=>base-(y-min)/(max-min)*(base-top);
    const ticks=[min,(min+max)/2,max].map(y=>'<line class="'+(y===0?'rep-zero':'')+'" x1="'+left+'" x2="'+(w-right)+'" y1="'+py(y)+'" y2="'+py(y)+'"/><text text-anchor="end" x="'+(left-6)+'" y="'+(py(y)+4)+'">'+Number(y.toFixed(2))+'</text>').join('');
    const xTicks=[0,.25,.5,.75,1].map(x=>'<text x="'+px(x)+'" y="'+(base+14)+'" text-anchor="middle">'+Number(x.toFixed(2))+'</text>').join('');
    const lines=series.map(s=>'<polyline points="'+s.values.map(p=>px(p[0]).toFixed(2)+','+py(p[1]).toFixed(2)).join(' ')+'" style="stroke:'+colors[s.id]+';" '+(s.id==='exact'?'stroke-dasharray="3 4"':s.id==='b'?'stroke-dasharray="9 3"':'')+'/>').join('');
    const markers=options.peaks.map(([x,y])=>'<circle class="rep-exact-peak" cx="'+px(x)+'" cy="'+py(y)+'" r="3.5"/>').join('');
    host.innerHTML='<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+options.title+'"><text x="'+left+'" y="15">'+options.quantity+'</text><g>'+ticks+xTicks+'</g>'+lines+markers+'<text x="'+((left+w-right)/2)+'" y="'+(h-3)+'" text-anchor="middle">'+options.axis+'</text></svg>';
  }
  function mount(container) {
    if(mounted.has(container))return mounted.get(container);
    const bundle=window.REPRESENTATION_DATA,rt=window.WaveRepresentationRuntime;
    if(!bundle||!rt||!window.PINN_ARCH_RUNTIME||!window.WaveRepresentationNetwork){container.textContent='The saved representation models could not be loaded.';return null;}
    const root=document.createElement('div');root.className='rep-lab water-lesson';root.innerHTML=setupMarkup();container.append(root);
    const el=attr=>root.querySelector('[data-rep-'+attr+']');
    const named=(attr,id)=>root.querySelector('[data-rep-'+attr+'="'+id+'"]');
    const st={step:'structure',case:'smooth',a:'tanh',b:'siren',field:'prediction',t:.76,x:.47,y:.54,sensors:false};
    const caseTimes = {smooth:st.t, higher:rippleTime};
    const model=id=>bundle.cases[st.case].models[st[id]];
    const caseData=()=>bundle.cases[st.case];
    let frame=0;
    const playback=window.WaveTime.bind({
      button:el('play'),slider:el('time'),output:named('out','time'),getTime:()=>st.t,
      onTime:t=>{st.t=t;schedule();}
    });
    function coords() {
      const k=caseData().secondaryMode,{t,x,y}=st;
      for(const [key,v] of [['x',x],['y',y],['input-time',t]]){el(key).value=String(v);named('out',key).textContent=v.toFixed(2);}
      for(const cross of root.querySelectorAll('.rep-cross')) {cross.style.left=(x*100)+'%';cross.style.top=((1-y)*100)+'%';}
      const points=[rt.exact(k,t,x,y),...sides.map(id=>rt.differentiate(model(id).network,t,x,y))];
      el('ha').textContent=names[st.a];el('hb').textContent=names[st.b];
      el('point-at').textContent='t = '+t.toFixed(2)+' · x = '+x.toFixed(2)+' · y = '+y.toFixed(2);
      const rows=[['Height <i>u</i>','prediction'],['Vertical acceleration <i>u</i><sub>tt</sub>','dtt'],['Curvature along x · <i>u</i><sub>xx</sub>','dxx'],['Curvature along y · <i>u</i><sub>yy</sub>','dyy'],['Residual (left side − right side)','residual']];
      el('point-rows').innerHTML=rows.map(([label,key])=>'<tr><th scope="row">'+label+'</th>'+points.map(p=>'<td>'+format(p[key])+'</td>').join('')+'</tr>').join('');
      if(st.step === 'structure') {
        el('input-case').textContent = 'Exact wave height at this time and position: '+format(points[0].prediction)+'.';
        for(const side of sides) {
          window.WaveRepresentationNetwork.render(named('network',side), st[side], model(side).network, {t,x,y}, side);
        }
      }
    }
    function drawCenterline(exact,a,b) {
      const n=rt.gridSize,row=(n-1)/2;
      const isError=st.field==='error';
      const fields=isError ? [['a',a.error],['b',b.error]] : [['exact',exact.values],['a',a.prediction],['b',b.prediction]];
      const series=fields.map(([id,field])=>({id,values:Array.from({length:n},(_,i)=>[i/(n-1),field[row*n+i]])}));
      const referenceFrame=!isError && st.case==='higher' && st.t===rippleTime;
      const peaks=referenceFrame ? series[0].values.filter((point,i,points)=>
        i>0 && i<points.length-1 && point[1]>points[i-1][1] && point[1]>points[i+1][1]) : [];
      const quantity=isError?'Absolute height error':'Wave height';
      const title=quantity+' across the middle at t = '+st.t.toFixed(2);
      drawLine(el('slice'),series,{title,quantity,axis:'Horizontal position x (y = 0.50)',peaks,isError});
      el('profile-heading').textContent=title;
      if(isError) {
        el('profile-caption').textContent='Each curve shows how far one model is from the exact height along the centerline. Zero means the heights agree.';
      } else if(referenceFrame) {
        el('profile-caption').textContent='The dotted line shows the exact wave height from left to right. At each of its three marked peaks, both model curves are much lower.';
      } else {
        el('profile-caption').textContent='The dotted line shows the exact height along the centerline. Compare the two model curves with it from left to right.';
      }
      el('maps-heading').textContent=(isError?'Model errors':'Wave height')+' over the whole square at t = '+st.t.toFixed(2);
      el('ref-time').disabled=st.t===rippleTime;
    }
    function full() {
      if(st.step === 'structure') { coords(); return; }
      const k=caseData().secondaryMode,t=st.t,ref=rt.reference(k,t);
      const a=rt.slice(model('a').network,k,t),b=rt.slice(model('b').network,k,t);
      for(const [id,s] of [['exact',ref],['a',a],['b',b]]) {
        const isError=id!=='exact'&&st.field==='error'; const cv=named('map',id);
        drawMap(cv,id==='exact'?s.values:isError?s.error:s.prediction,rt.gridSize,isError,id==='exact' && st.sensors?bundle.observations:null);
        cv.setAttribute('aria-label',(id==='exact'?'Analytical reference':names[st[id]]+' '+(isError?'absolute error':'prediction'))+' at t = '+t.toFixed(2)+'. Use arrow keys to move the inspection point.');
        named('metrics',id).textContent=id==='exact'?'Known height at this time':percent(s.l2)+' relative height error at this time';
      }
      el('coverage').hidden=!st.sensors;
      el('error-key').hidden=st.field!=='error';
      drawCenterline(ref,a,b);
      coords();
    }
    function schedule(){if(!frame)frame=requestAnimationFrame(()=>{frame=0;full();});}
    function syncSelectors() {
      for(const selector of root.querySelectorAll('[data-rep-choice]')) {
        selector.value=st[selector.dataset.repChoice];
      }
      for(const side of sides) named('map-title',side).textContent=names[st[side]];
      const plotted=st.field==='error'?sides:['exact',...sides];
      const legend=plotted.map(id=>'<span><i style="border-color:'+colors[id]+';border-top-style:'+(id==='exact'?'dotted':id==='b'?'dashed':'solid')+'"></i>'+(id==='exact'?'Exact solution':names[st[id]])+'</span>').join('');
      el('lines').innerHTML=legend;
    }
    for(const selector of root.querySelectorAll('[data-rep-choice]')) {
      selector.addEventListener('change',()=>{
        const side=selector.dataset.repChoice, other=side==='a'?'b':'a', previous=st[side];
        st[side]=selector.value;
        if(st[side]===st[other]) st[other]=previous;
        syncSelectors();
        schedule();
      });
    }
    function showStep(step, focusHeading=false) {
      playback.stop();
      st.step=step;
      for(const button of root.querySelectorAll('[data-rep-step]')) {
        button.setAttribute('aria-pressed',String(button.dataset.repStep===step));
      }
      for(const pane of root.querySelectorAll('[data-rep-pane]')) pane.hidden=pane.dataset.repPane!==step;
      el('next').hidden=step==='predictions';
      full();
      if(focusHeading) root.querySelector('#rep-'+step+'-question').focus();
    }
    for(const button of root.querySelectorAll('[data-rep-step]')) {
      button.addEventListener('click',()=>showStep(button.dataset.repStep));
    }
    el('next').addEventListener('click',()=>showStep('predictions',true));
    function bindChoice(attr,apply) {
      const buttons=Array.from(root.querySelectorAll('[data-rep-'+attr+']'));
      for(const button of buttons) button.addEventListener('click',()=>{
        if(button.getAttribute('aria-pressed')==='true') return;
        for(const item of buttons) item.setAttribute('aria-pressed',String(item===button));
        apply(button.getAttribute('data-rep-'+attr));
        schedule();
      });
    }
    bindChoice('case',value=>{
      caseTimes[st.case]=st.t;
      st.case=value;
      st.t=caseTimes[value];
      playback.stop();
      caseFindings();
    });
    el('ref-time').addEventListener('click',()=>{
      st.t=rippleTime;
      playback.stop();
      schedule();
    });
    bindChoice('field',value=>{st.field=value;syncSelectors();});
    el('sensors').addEventListener('change',()=>{st.sensors=el('sensors').checked;schedule();});
    el('input-time').addEventListener('input',()=>{
      st.t=Number(el('input-time').value);
      playback.sync();
      named('out','input-time').textContent=st.t.toFixed(2);
      schedule();
    });
    for(const id of ['x','y'])el(id).addEventListener('input',()=>{st[id]=Number(el(id).value);coords();});
    const rounded=v=>Math.round(100*clamp(v))/100;
    for(const cv of root.querySelectorAll('[data-rep-map]')){
      cv.addEventListener('click',event=>{const box=cv.getBoundingClientRect();if(!box.width||!box.height)return;st.x=rounded((event.clientX-box.left)/box.width);st.y=rounded(1-(event.clientY-box.top)/box.height);coords();});
      cv.addEventListener('keydown',e=>{const vec={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,-1],ArrowUp:[0,1]}[e.key];if(!vec)return;e.preventDefault();const step=e.shiftKey?.1:.01;st.x=rounded(st.x+vec[0]*step);st.y=rounded(st.y+vec[1]*step);coords();});
    }
    for(const details of root.querySelectorAll('details.rep-extra')) {
      details.addEventListener('toggle',()=>{if(details.open && st.step==='predictions')schedule();});
    }
    const api={
      refresh:()=>schedule(),
      showPredictions(time) {
        if(Number.isFinite(time))st.t=rounded(time);
        showStep('predictions');
      },
      setPoint({time,x,y}) {
        if(Number.isFinite(time))st.t=rounded(time);
        if(Number.isFinite(x))st.x=rounded(x);
        if(Number.isFinite(y))st.y=rounded(y);
        showStep('structure');
      },
      onHide(){playback.stop();if(frame)cancelAnimationFrame(frame);frame=0;}
    };
    const meanError=(wave,id)=>bundle.cases[wave].models[id].summary.relativeL2.mean;
    const ranked=[...modelOrder].sort((a,b)=>meanError('smooth',a)-meanError('smooth',b));
    el('scores').innerHTML=ranked.map(id=>'<tr><th scope="row">'+names[id]+'</th><td>'+percent(meanError('smooth',id))+'</td></tr>').join('');
    const ranges=ranked.slice(0,2).map(id=>{
      const errors=bundle.cases.smooth.models[id].runs.map(run=>run.metrics.relativeL2);
      return percent(Math.min(...errors))+' to '+percent(Math.max(...errors))+' for '+names[id];
    });
    el('run-range').textContent='Across the three runs, errors ranged from '+ranges.join(' and from ')+'.';
    function caseFindings() {
      const finer=st.case==='higher';
      el('question').after(finer?el('conclusion'):el('design'));
      el('findings').classList.toggle('rep-single-finding',finer);
      el('ranking').hidden=finer;
      el('ref-time').hidden=!finer;
      el('ripple-conclusion').hidden=!finer;
      if(finer) {
        el('question').textContent='Can the networks predict all three ripples?';
        el('conclusion').textContent='None of the five networks reproduced all three ripples accurately in this experiment. Their predictions followed the broad wave and smoothed over the smaller peaks and dips.';
        el('design').textContent='We changed the starting shape from one ripple to three across the same distance, then trained each network again using the same 56 measurement locations.';
      } else {
        el('question').textContent='Which network best predicts the 1-cycle wave?';
        el('design').textContent='The starting shape has one broad crest. A smaller ripple adds one crest and one trough from left to right. Each network trained for 1,250 steps using the same 56 measurement locations.';
        el('conclusion').textContent=names[ranked[0]]+' had the lowest average height error ('+percent(meanError('smooth',ranked[0]))+'), followed by '+names[ranked[1]]+' ('+percent(meanError('smooth',ranked[1]))+').';
      }
    }
    mounted.set(container,api);
    caseFindings();
    syncSelectors();
    showStep('structure');
    return api;
  }
  window.WaveRepresentationLab=Object.freeze({mount});
})();
