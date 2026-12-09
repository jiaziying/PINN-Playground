(function () {
  'use strict';
  const data = window.WAVE_OPERATOR_DATA;
  if (!data) throw new Error('The wave operator checkpoints must load before the operator lab.');
  const cfg = data.config;
  const n = cfg.grid, last = n - 1, count = n * n, r2 = (cfg.c * cfg.dt / cfg.dx) ** 2;
  const ids = ['truth', 'fd', 'conv', 'deep'];
  const omega = cfg.modes.map(([m, k]) => Math.PI * Math.hypot(m, k));
  const shapes = cfg.modes.map(([m,k]) => Float64Array.from({length:count}, (_, i) => {
    const x = i % n, y = Math.floor(i / n);
    return x === 0 || y === 0 || x === last || y === last ? 0 : Math.sin(Math.PI*x*m/last)*Math.sin(Math.PI*y*k/last);
  }));
  const prepared = new WeakMap();
  const cachedTrunks = new Map();

  function dot(a, b) {
    let sum = 0;
    for (let i=0; i<a.length; i++) sum += a[i]*b[i];
    return sum;
  }
  function combine(weights) {
    const field = new Float64Array(count);
    for (let k=0;k<shapes.length;k++) for(let i=0;i<count;i++) field[i] += weights[k]*shapes[k][i];
    return field;
  }
  function reflect(a, x, y) {
    if (x<0) return -a[y*n-x];
    if (x>last) return -a[y*n+2*last-x];
    if (y<0) return -a[-y*n+x];
    if (y>last) return -a[(2*last-y)*n+x];
    return a[y*n+x];
  }
  function localDifference(a, x, y, stride) {
    return reflect(a,x+stride,y)+reflect(a,x-stride,y)+reflect(a,x,y+stride)+reflect(a,x,y-stride)-4*a[y*n+x];
  }
  function rollout(initial, outer) {
    const series = [initial];
    for(let frame=0;frame<cfg.steps;frame++) {
      const curr = series[frame], prev = series[Math.max(0,frame-1)], next = new Float64Array(count);
      for(let y=1;y<last;y++) for(let x=1;x<last;x++) {
        const i = y*n+x;
        const lap = (1-4*outer)*localDifference(curr,x,y,1) + (outer ? outer*localDifference(curr,x,y,2) : 0);
        next[i] = frame === 0 ? curr[i]+.5*r2*lap : 2*curr[i]-prev[i]+r2*lap;
      }
      series.push(next);
    }
    return series;
  }
  function trunkAt(frame, ix, iy) {
    if (ix===0 || iy===0 || ix===last || iy===last) return new Float64Array(cfg.latentSize);
    const z = [frame/cfg.steps, ix/last, iy/last];
    const f = z.map(v => 2*v-1);
    for (const mul of [1,2]) for(const fn of [Math.sin,Math.cos]) for(const v of z) f.push(fn(mul*Math.PI*v));
    let values = f;
    data.weights.trunk.forEach((layer, j) => {
      const inp = values;
      values = layer.w.map((row, i) => {
        const a = dot(row,inp)+layer.b[i];
        return j+1 === data.weights.trunk.length ? a : Math.tanh(a);
      });
    });
    const wall = Math.sin(Math.PI*z[1])*Math.sin(Math.PI*z[2]);
    return values.map(v => v*wall);
  }
  function gridTrunk(frame) {
    if (!cachedTrunks.has(frame)) {
      if (cachedTrunks.size>=8) cachedTrunks.delete(cachedTrunks.keys().next().value);
      cachedTrunks.set(frame, Array.from({length:count}, (_,i) => trunkAt(frame,i % n,Math.floor(i/n))));
    }
    return cachedTrunks.get(frame);
  }
  function makeCase(a) {
    const initial = combine(a);
    return {a:Array.from(a), initial, branch:data.weights.branch.map(row=>dot(row,initial)), fd:rollout(initial,0), conv:rollout(initial,cfg.trainedOuter)};
  }
  function exactAtFrame(c, frame) {
    return combine(c.a.map((amp,j)=>amp*Math.cos(omega[j]*frame/cfg.steps)));
  }
  function fieldsAt(c, frame) {
    return {truth:exactAtFrame(c,frame),fd:c.fd[frame],conv:c.conv[frame],deep:gridTrunk(frame).map(z=>dot(c.branch,z))};
  }
  function firstZero(trace) {
    for (let i=1;i<trace.length;i++) if(trace[i-1]>0 && trace[i]<=0) return (i-1+trace[i-1]/(trace[i-1]-trace[i]))/cfg.steps;
    return null;
  }
  function crossingLags(c) {
    const peak = Math.max(...c.a.map(Math.abs));
    if (!peak) return {mode:0,empty:true};
    const mode = c.a.findIndex(v=>Math.abs(v)===peak), sign = Math.sign(c.a[mode]);
    const truth = firstZero(Array.from({length:cfg.steps+1}, (_,i)=>Math.cos(omega[mode]*i/cfg.steps)));
    const out = {truth:0, mode};
    for (const id of ids.slice(1)) {
      const trace = data.projection[id].map(frame=>frame.reduce((acc,row,j)=>acc+c.a[j]*row[mode]*sign,0));
      const first = firstZero(trace);
      out[id] = first===null ? null : first-truth;
    }
    return out;
  }
  function errorNorm(field, truth, initial) {
    let error=0, scale=0;
    for(let i=0;i<count;i++) {error+=(field[i]-truth[i])**2; scale+=initial[i]**2;}
    return scale ? Math.sqrt(error/scale) : null;
  }
  function pointCurves(c, ix, iy) {
    const idx=iy*n+ix, traces={truth:[],fd:[],conv:[],deep:[]};
    for(let f=0;f<=cfg.steps;f++) {
      traces.truth.push(c.a.reduce((s,a,j)=>s+a*shapes[j][idx]*Math.cos(omega[j]*f/cfg.steps),0));
      traces.fd.push(c.fd[f][idx]);traces.conv.push(c.conv[f][idx]);traces.deep.push(dot(c.branch,trunkAt(f,ix,iy)));
    }
    return traces;
  }
  const sliceRow = Math.round(last / 3);
  const frames = [Math.round(cfg.steps / 4), Math.round(3 * cfg.steps / 4)];
  const methodNotes = {
    deep: 'DeepONet reads the starting shape and predicts the height at each requested place and time.',
    conv: 'Learned convolution moves the wave forward one step at a time. It uses the wave equation and learns how much nearby heights should count.'
  };
  const percent = value => (100 * value).toFixed(value < .001 ? 3 : value < .1 ? 2 : 1) + '%';

  function paintInput(canvas, heights) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const image = ctx.createImageData(n, n);
    const neutral = [17, 42, 60], trough = [113, 91, 183], crest = [246, 215, 130];
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const value = heights[(last - y) * n + x];
        const color = value < 0 ? trough : crest, fraction = Math.min(1, Math.abs(value));
        const i = 4 * (y * n + x);
        for (let k = 0; k < 3; k++) image.data[i + k] = neutral[k] + fraction * (color[k] - neutral[k]);
        image.data[i + 3] = 255;
      }
    }
    ctx.putImageData(image, 0, 0);
  }

  function snapshot(frame) {
    const time = (frame * cfg.dt).toFixed(2);
    return `<figure class="op-snapshot"><figcaption><i>t</i> = ${time}</figcaption>
      <svg viewBox="0 0 260 142" role="img" aria-labelledby="op-title-${frame} op-desc-${frame}">
        <title id="op-title-${frame}">Wave height across the marked slice at time ${time}</title>
        <desc id="op-desc-${frame}"></desc>
        <g class="op-grid"><path d="M36 28H248 M36 65H248 M36 102H248"/><path class="op-axis" d="M36 10V120H248"/></g>
        <g class="op-ticks" text-anchor="end"><text x="31" y="32">+0.5</text><text x="31" y="69">0</text><text x="31" y="106">−0.5</text></g>
        <g class="op-ticks" text-anchor="middle"><text x="36" y="136">0</text><text x="142" y="136">0.5</text><text x="248" y="136">1</text></g>
        <path data-op-predicted="${frame}" class="op-predicted"/><path data-op-exact="${frame}" class="op-exact"/>
      </svg></figure>`;
  }

  function profile(heights) {
    return Array.from(heights, (height, i) => {
      const x = 36 + 212 * i / last, y = 65 - 74 * height;
      return (i ? 'L' : 'M') + x.toFixed(2) + ' ' + y.toFixed(2);
    }).join(' ');
  }

  function mount(el) {
    if (typeof el === 'string') el = document.querySelector(el);
    if (!el) throw new Error('Missing operator lab container');
    if (prepared.has(el)) return prepared.get(el);
    const a = data.cases.find(c => c.id === 'held-out-11').a;
    const b = data.cases.find(c => c.id === 'held-out-22').a;
    const meanError = id => percent(data.summary[id].meanRelativeL2);
    el.classList.add('wave-operator-lab', 'water-lesson');
    el.innerHTML = `<header class="water-intro"><h2>Predict a new wave</h2>
      <p>In <em>Represent a wave</em>, we trained a separate network for each starting shape. Here the wave equation and its speed stay the same, but we can give the trained model a different starting shape for each forecast.</p></header>
      <section class="water-investigation" aria-labelledby="op-question">
        <div class="op-intro water-text"><h3 id="op-question">Can a trained model predict what happens when we change the starting shape?</h3>
          <p>We kept the wave equation and speed fixed. To make different starting maps, we added four ripple patterns in randomly chosen amounts. One pattern peaks in the center, for example, and another rises on the left and dips on the right.</p>
          <p><strong>Training.</strong> For ${cfg.trainingCount} maps, we showed both models the starting heights and how the wave moved afterward. <strong>Testing.</strong> For ${cfg.testCount} other maps made the same way, we gave the trained models only the starting heights and asked them to predict the rest.</p>
        </div>
        <div class="op-demo">
          <section class="op-input" aria-labelledby="op-shape-heading"><h4 id="op-shape-heading">Change the starting shape</h4>
            <p>A and B are two of the ${cfg.testCount} test maps. Pick either one or blend them with the slider. Halfway gives the average of their heights at each point.</p>
            <figure class="op-input-figure"><div class="op-map">
              <canvas width="${n}" height="${n}" data-op-input-map role="img" aria-label="Starting wave height"></canvas>
              <span class="op-slice" style="bottom:${(sliceRow + .5) * 100 / n}%" aria-hidden="true"></span></div>
              <figcaption><span class="op-color-key" aria-hidden="true"></span>Purple is low. Yellow is high.</figcaption></figure>
            <label class="op-mix-label" for="op-mix">Selected shape <output data-op-mix-label aria-live="off"></output></label>
            <input id="op-mix" type="range" min="0" max="100" step="1" value="0">
            <div class="op-ends" role="group" aria-label="Choose a starting map">
              <button type="button" data-op-end="0" aria-pressed="true"><canvas width="${n}" height="${n}" aria-hidden="true"></canvas><span><b>Shape A</b> Lower-left peak</span></button>
              <button type="button" data-op-end="100" aria-pressed="false"><canvas width="${n}" height="${n}" aria-hidden="true"></canvas><span><b>Shape B</b> Lower-right peak</span></button>
            </div>
          </section>
          <section class="op-forecast" aria-labelledby="op-forecast-heading"><h4 id="op-forecast-heading">Compare the forecast</h4>
            <p>The simulation runs from <i>t</i> = 0 to 1. Compare the model’s prediction with the exact wave height along the same white line, first at an earlier time and then at a later one.</p>
            <div class="water-switch" role="group" aria-label="Forecast model">
              <button type="button" data-op-method="deep" aria-pressed="true">DeepONet</button>
              <button type="button" data-op-method="conv" aria-pressed="false">Learned convolution</button></div>
            <p data-op-method-note></p>
            <div class="op-key"><span><i class="op-pred-key"></i>Predicted height</span><span><i class="op-exact-key"></i>Exact height</span></div>
            <div class="op-profiles">${frames.map(snapshot).join('')}</div>
            <p class="op-x-title">Position along the slice (left to right)</p>
          </section>
        </div>
        <p class="op-result">Both models predicted these new combinations without retraining. Across the ${cfg.testCount} test waves, <strong>learned convolution</strong> came closer to the exact heights on average.</p>
        <details class="water-history"><summary>How close were the predictions across all ${cfg.testCount} test waves?</summary>
          <p>Each test wave gets one score. It compares the typical size of a height error with the typical size of the true heights, using the whole square from start to finish. A perfect match gives 0%.</p>
          <p>Averaged over the ${cfg.testCount} test waves, the height error was <strong>${meanError('conv')}</strong> for learned convolution and <strong>${meanError('deep')}</strong> for DeepONet.</p>
        </details>
      </section>`;
    const find = selector => el.querySelector(selector);
    const slider = find('#op-mix'), canvas = find('[data-op-input-map]');
    const buttons = Array.from(el.querySelectorAll('[data-op-method]'));
    const ends = Array.from(el.querySelectorAll('[data-op-end]'));
    let method = 'deep', current = null;

    function drawForecast() {
      const name = buttons.find(button => button.dataset.opMethod === method).textContent;
      buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.opMethod === method)));
      find('[data-op-method-note]').textContent = methodNotes[method];
      frames.forEach((frame, i) => {
        const start = sliceRow * n;
        const fields = current[i], exact = fields.truth.slice(start, start + n);
        const predicted = fields[method].slice(start, start + n);
        find('[data-op-exact="' + frame + '"]').setAttribute('d', profile(exact));
        find('[data-op-predicted="' + frame + '"]').setAttribute('d', profile(predicted));
        const difference = Math.max(...predicted.map((v, j) => Math.abs(v - exact[j])));
        find('#op-desc-' + frame).textContent = name + ' compared with the exact wave. The largest height difference along this slice is ' + difference.toFixed(5) + '.';
      });
    }
    function changeShape() {
      const mix = Number(slider.value), fraction = mix / 100;
      const label = mix === 0 ? 'Shape A' : mix === 100 ? 'Shape B' : (100 - mix) + '% A · ' + mix + '% B';
      const wave = makeCase(a.map((v, i) => v + fraction * (b[i] - v)));
      current = frames.map(frame => fieldsAt(wave, frame));
      paintInput(canvas, wave.initial);
      canvas.setAttribute('aria-label', label + ' at time zero, with heights from ' + Math.min(...wave.initial).toFixed(2) + ' to ' + Math.max(...wave.initial).toFixed(2) + '. The marked slice is one third of the way up the square.');
      slider.setAttribute('aria-valuetext', label);
      find('[data-op-mix-label]').textContent = label;
      ends.forEach(button => button.setAttribute('aria-pressed', String(mix === Number(button.dataset.opEnd))));
      drawForecast();
    }
    ends.forEach(button => {
      const value = button.dataset.opEnd;
      paintInput(button.querySelector('canvas'), combine(value === '0' ? a : b));
      button.addEventListener('click', () => {
        slider.value = value;
        changeShape();
      });
    });
    buttons.forEach(button => button.addEventListener('click', () => {
      method = button.dataset.opMethod;
      drawForecast();
    }));
    slider.addEventListener('input', changeShape);
    changeShape();
    const instance = {refresh: drawForecast};
    prepared.set(el, instance);
    return instance;
  }
  window.WaveOperatorLab = {mount, makeCase, fieldsAt, crossingLags, pointCurves, errorNorm, config: cfg};
})();
