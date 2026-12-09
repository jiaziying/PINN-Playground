// Water-height comparison using the original trained checkpoints.
(() => {
  'use strict';

  // Time, x, y of each interior training observation from architecture_runs/shared_inputs.pt
  // (train_models.samples, seed 2026). Coordinates are rounded for plotting only.
  const observations = [
    [0.102162,0.251915,0.731004],[0.043058,0.018681,0.494527],[0.507960,0.000892,0.698206],[0.031137,0.812927,0.195431],
    [0.485159,0.640627,0.399086],[0.225913,0.912030,0.696840],[0.339517,0.934860,0.434006],[0.517655,0.709053,0.533484],
    [0.514314,0.242456,0.886645],[0.205011,0.332826,0.065144],[0.628002,0.419288,0.844837],[0.383664,0.110946,0.542004],
    [0.529454,0.444034,0.382230],[0.255070,0.831826,0.625144],[0.053462,0.404295,0.368031],[0.103867,0.581619,0.860125],
    [0.267331,0.777462,0.517636],[0.491275,0.186785,0.505034],[0.003677,0.524636,0.435495],[0.363995,0.739835,0.709608],
    [0.081799,0.952344,0.827616],[0.254575,0.193375,0.545415],[0.370794,0.057207,0.894553],[0.354899,0.055240,0.391145],
    [0.043059,0.536199,0.476323],[0.142315,0.038080,0.461175],[0.285549,0.323823,0.621788],[0.329593,0.808953,0.094463],
    [0.595401,0.885242,0.768534],[0.354722,0.011762,0.320261],[0.584535,0.133389,0.775318],[0.191418,0.014834,0.811243],
    [0.512819,0.606094,0.593290],[0.045797,0.509643,0.285358],[0.558488,0.666271,0.613677],[0.342139,0.163148,0.273102],
    [0.609052,0.987004,0.866107],[0.506913,0.052628,0.290976],[0.385068,0.003433,0.267408],[0.640124,0.439373,0.366258],
    [0.300610,0.732680,0.978210],[0.453621,0.402001,0.752588],[0.527088,0.438825,0.334006],[0.432657,0.131128,0.091878],
    [0.148250,0.490511,0.220358],[0.507607,0.061102,0.869118],[0.244668,0.675146,0.714113],[0.086551,0.426825,0.454636],
    [0.180266,0.440032,0.852272],[0.192324,0.470862,0.882072],[0.486524,0.275529,0.416105],[0.282798,0.557078,0.459112],
    [0.517103,0.145741,0.363316],[0.249748,0.486096,0.496244],[0.037214,0.575218,0.486469],[0.544296,0.375019,0.962612]
  ];

  const palettes = {
    prediction: [[113, 91, 183], [17, 42, 60], [246, 215, 130]],
    error: [[17, 42, 60], [60, 135, 154], [255, 215, 121]]
  };
  const mounted = new WeakMap();
  const percent = ratio => (100 * ratio).toFixed(1) + '%';

  function readModel(id) {
    const model = window.PINN_MODELS.models[id];
    return {...model, inputEncoding: {type: 'raw'}, layers: model.layers.map((layer, index) => ({
      ...layer, activation: index === model.layers.length - 1 ? 'linear' : 'tanh'
    }))};
  }

  function paint(canvas, values, side, quantity, showLocations, probe) {
    const tile = document.createElement('canvas');
    tile.width = tile.height = side;
    const pixels = tile.getContext('2d');
    const image = pixels.createImageData(side, side);
    const shades = palettes[quantity];
    for (let j = 0; j < side; j++) {
      for (let i = 0; i < side; i++) {
        const v = values[(side - 1 - j) * side + i];
        const fraction = Math.min(1, Math.max(0, quantity === 'error' ? v : (v + 1) / 2));
        const band = fraction < .5 ? 0 : 1;
        const mix = 2 * fraction - band;
        const index = 4 * (j * side + i);
        for (let c = 0; c < 3; c++) {
          image.data[index + c] = shades[band][c] * (1 - mix) + shades[band + 1][c] * mix;
        }
        image.data[index + 3] = 255;
      }
    }
    pixels.putImageData(image, 0, 0);
    const ctx = canvas.getContext('2d');
    const size = canvas.width;
    ctx.drawImage(tile, 0, 0, size, size);
    if (showLocations) {
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = '#fff';
      ctx.fillStyle = '#203547';
      for (const [, x, y] of observations) {
        ctx.beginPath();
        ctx.arc(x * (size - 1), (1 - y) * (size - 1), 2.1, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }
    if (probe) {
      const x = probe.x * (size - 1), y = (1 - probe.y) * (size - 1);
      for (const [color, width] of [['#182b38', 4], ['white', 1.5]]) {
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y);
        ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6);
        ctx.stroke();
      }
    }
  }

  const settings = {
    reference: {name: 'Known water surface', color: '#d6e5ed'},
    data: {color: '#ffc673', dash: '6 3'},
    pinn: {color: '#73dcca', dash: 'none'},
    strong: {color: '#b6a6f7', dash: '2 3'},
    wrong: {color: '#ff99a5', dash: '8 3 2 3'}
  };
  const lessons = [
    {
      tab: 'Add the physics loss', title: 'Why add a physics loss?',
      intro: 'Each of the 56 readings gives the water height at one place and time. Two models can match those readings and still predict different heights between them.',
      mechanism: 'As in Learn, the PINN also checks the wave equation at points with no height reading. When its predicted motion breaks the equation, the <strong>physics loss</strong> increases. This gives the model feedback where measurements alone give none.',
      models: ['data', 'pinn'], maps: ['reference', 'data', 'pinn'],
      labels: ['Without physics loss', 'With physics loss'],
      trainingNote: 'The wave equation helps the PINN predict the 1,200 unseen points in the table more accurately, even with a slightly looser fit to these 56 readings.',
      takeaway: 'With the same readings, the model trained with the wave equation predicts heights more accurately at new points.',
      details: 'Both models use the same network, starting conditions and edge conditions. We compare their predictions with the exact heights at the same 1,200 new points across space and time. The percentage is the size of the combined prediction error relative to the size of the exact heights (relative L2 error).'
    },
    {
      tab: 'Change its weight', title: 'Does more weight on physics improve the prediction?',
      intro: 'We trained the same network on the same 56 water-height readings three times, changing only the weight given to the wave equation during training. We then compared each model’s predictions with the known water heights at 1,200 points held out of training.',
      mechanism: 'With the physics loss off (λ = 0), the relative height error was 28.8%. It fell to <strong>16.1%</strong> with a moderate weight (λ = 0.3), then rose to <strong>18.6%</strong> with a stronger weight (λ = 2). Of the three settings, the moderate weight gave the most accurate predictions.',
      models: ['data', 'pinn', 'strong'], maps: ['reference', 'data', 'pinn', 'strong'],
      labels: ['Off · λ = 0', 'Moderate · λ = 0.3', 'Strong · λ = 2'],
      trainingNote: 'With no physics penalty, the model fits these 56 readings most closely. The moderate weight gives the lowest height error on unseen points.',
      takeaway: 'All three models used the same 56 readings and wave speed.',
      details: 'Yes. We check the gap between the two sides of the wave equation at 180 separate points.'
    },
    {
      tab: 'Test a wrong wave speed', title: 'What if the assumed wave speed is wrong?',
      intro: 'Both PINNs use the same 56 height readings and the same physics weight (λ = 0.3). Only the wave speed in the training equation changes.',
      mechanism: 'The true speed is <strong>c = 1.0</strong>. At <strong>c = 0.55</strong>, the physics loss steers the model toward a wave that moves too slowly.',
      models: ['pinn', 'wrong'], maps: ['reference', 'pinn', 'wrong'],
      labels: ['Correct · c = 1.0', 'Too slow · c = 0.55'],
      trainingNote: 'The wrong-speed model fits the 56 training readings less closely and also has higher error on the 1,200 unseen points.',
      takeaway: 'With the same 56 readings, using a wave speed of 0.55 instead of the true value of 1.0 raised the height error from 16.1% to 60.7%.',
      details: 'We compared both models’ predicted water heights with the known heights at the same 1,200 points held out of training.'
    }
  ];

  function mount(host) {
    if (mounted.has(host)) return mounted.get(host);
    const section = document.createElement('section');
    section.className = 'water-lesson';
    section.innerHTML = `
      <header class="water-intro">
        <h2>What does the physics loss change?</h2>
        <p>Start with the ripples you saw in Explore. Here the water starts in a known shape and moves without damping, so we can calculate its height everywhere and check each prediction.</p>
      </header>
      <div class="water-path" role="group" aria-label="Three experiment steps">
        ${lessons.map((step, i) => '<button type="button" data-water-step="' + i + '" aria-controls="water-investigation"><span>' + (i + 1) + '</span>' + step.tab + '</button>').join('')}
      </div>
      <section class="water-investigation" id="water-investigation" aria-labelledby="water-question">
        <div class="water-findings">
          <div class="water-text">
            <h3 id="water-question" tabindex="-1"></h3>
            <p data-water="intro"></p>
            <p data-water="mechanism"></p>
          </div>
          <div class="water-results">
            <table><caption>Test error · 1,200 unseen points</caption><thead data-water="head"></thead><tbody data-water="rows"></tbody></table>
            <p class="water-result-note" data-water="takeaway"></p>
            <details class="water-metric-help"><summary>How are these scores measured?</summary><p data-water="metrics"></p></details>
          </div>
        </div>
        <div class="water-fields">
          <div class="water-field-head">
            <h4>Compare the water surface</h4>
            <div class="water-switch" role="group" aria-label="Prediction map display">
              <button type="button" data-water-view="prediction" aria-pressed="true">Water height</button>
              <button type="button" data-water-view="error" aria-pressed="false">Height error</button>
            </div>
          </div>
          <div class="water-transport">
            <button type="button" data-water="play" aria-pressed="false">Play wave</button>
            <label class="water-time" for="water-time">Wave time <output data-water="time">0.76</output></label>
            <input id="water-time" type="range" min="0" max="1" step=".01" value=".76">
          </div>
          <div class="water-maps" data-water="maps"></div>
          <div class="water-keys">
            <span data-water="height-key"><i class="water-height-scale"></i>Height · trough (−1) to crest (+1)</span>
            <span data-water="error-key" hidden><i class="water-error-scale"></i>Absolute height error · dark 0 to bright 1 or more</span>
            <label class="water-observations" data-water="location-choice"><input type="checkbox" data-water="locations"> Show measurement sites</label>
          </div>
          <p class="water-footnote" data-water="location-note" hidden>Each dot marks the position of one of the 56 height readings, collected at different times.</p>
          <p class="water-probe" tabindex="-1" data-water="learn-reading" hidden></p>
        </div>
        <details class="water-history"><summary>Training curve · 56 height readings</summary><div data-water="history"></div></details>
      </section>
      <button type="button" class="water-next" data-water="next"></button>`;
    host.append(section);
    const get = id => section.querySelector('[data-water="' + id + '"]');
    const slider = section.querySelector('#water-time');
    const heading = section.querySelector('#water-question');
    const buttons = Array.from(section.querySelectorAll('[data-water-step]'));
    const views = Array.from(section.querySelectorAll('[data-water-view]'));
    const history = section.querySelector('.water-history');
    const metricHelp = section.querySelector('.water-metric-help');
    const saved = window.PINN_MODELS.models;
    const models = Object.fromEntries(['data', 'pinn', 'strong', 'wrong'].map(id => [id, readModel(id)]));
    const state = {step: 0, time: .76, view: 'prediction', locations: false, learnPoint: null};
    let surface = [], scheduled = 0;
    const playback = window.WaveTime.bind({
      button: get('play'), slider, output: get('time'), getTime: () => state.time,
      onTime(time) { state.time = time; refresh(); }
    });

    function showStep(i) {
      const lesson = lessons[i];
      state.step = i;
      buttons.forEach((b, index) => b.setAttribute('aria-pressed', String(i === index)));
      heading.textContent = lesson.title;
      get('intro').textContent = lesson.intro;
      get('mechanism').hidden = !lesson.mechanism;
      get('mechanism').innerHTML = lesson.mechanism || '';
      get('takeaway').textContent = lesson.takeaway;
      get('metrics').textContent = lesson.details;
      metricHelp.querySelector('summary').textContent = i === 1
        ? 'Does the stronger weight follow the equation more closely?' : 'How are these scores measured?';
      if (i === 1) {
        get('metrics').textContent += ' The root-mean-square gap falls from ' + saved.pinn.metrics.residualRms.toFixed(3)
          + ' at λ = 0.3 to ' + saved.strong.metrics.residualRms.toFixed(3) + ' at λ = 2, even as height error rises.';
      }
      const setting = ['Model', 'Physics weight', 'Assumed wave speed'][i];
      get('head').innerHTML = '<tr><th scope="col">' + setting + '</th><th scope="col">Relative height error</th></tr>';
      get('rows').innerHTML = lesson.models.map((id, n) => {
        const m = saved[id].metrics;
        return '<tr><th scope="row"><i style="--series:' + settings[id].color + '"></i>' + lesson.labels[n] + '</th><td>'
          + percent(m.relativeL2) + '</td></tr>';
      }).join('');
      metricHelp.open = false;
      history.open = false;
      get('history').replaceChildren();
      get('maps').classList.toggle('water-maps-four', lesson.maps.length === 4);
      get('maps').innerHTML = lesson.maps.map(id => {
        const label = id === 'reference' ? settings.reference.name : lesson.labels[lesson.models.indexOf(id)];
        return '<figure class="water-card"><figcaption><i style="--series:' + settings[id].color + '"></i>' + label
          + '</figcaption><canvas role="img" width="260" height="260" data-water-map="' + id + '"></canvas><p data-water-caption="' + id + '"></p></figure>';
      }).join('');
      surface = lesson.maps.map(id => ({
        id, canvas: section.querySelector('[data-water-map="' + id + '"]'),
        caption: section.querySelector('[data-water-caption="' + id + '"]')
      }));
      get('location-choice').hidden = i !== 0;
      get('next').hidden = i === lessons.length - 1;
      if (!get('next').hidden) get('next').textContent = 'Next · ' + lessons[i + 1].tab + ' →';
      draw();
    }

    function draw() {
      const lesson = lessons[state.step];
      const time = state.time.toFixed(2);
      const slices = Object.fromEntries(lesson.models.map(id => [id, window.PINN_ARCH_RUNTIME.slice(models[id], state.time)]));
      for (const {id, canvas, caption} of surface) {
        const ref = id === 'reference';
        const mode = ref ? 'prediction' : state.view;
        const slice = slices[ref ? lesson.models[0] : id];
        const dots = ref && state.step === 0 && state.locations;
        paint(canvas, ref ? slice.reference : slice[mode], slice.side, mode, dots, state.learnPoint);
        const quantity = mode === 'error' ? 'absolute height error' : 'water height';
        canvas.setAttribute('aria-label', canvas.previousElementSibling.textContent + ', ' + quantity + ' at wave time ' + time);
        caption.textContent = ref ? 'Exact height at this time' : percent(slice.l2) + ' relative height error at this time';
      }
      get('location-note').hidden = state.step !== 0 || !state.locations;
      get('error-key').hidden = state.view !== 'error';
      get('height-key').hidden = state.view === 'error' && !lesson.maps.includes('reference');
      const reader = get('learn-reading');
      reader.hidden = !state.learnPoint;
      if (state.learnPoint) {
        const {x, y, model} = state.learnPoint;
        const teaching = window.PINN_TEACHING;
        const value = teaching.evaluate(teaching.getModel(model), state.time, x, y);
        const truth = teaching.analyticWave(state.time, x, y);
        reader.textContent = 'At the point from Learn (x = ' + x.toFixed(2) + ', y = ' + y.toFixed(2)
          + '), the selected model predicts ' + value.toFixed(3) + ' and the known height is ' + truth.toFixed(3) + ' at t = ' + time + '.';
      }
    }

    function refresh() {
      if (!scheduled) scheduled = requestAnimationFrame(() => { scheduled = 0; draw(); });
    }
    function chooseStep(i) {
      if (i === state.step) return;
      playback.stop();
      state.learnPoint = null;
      showStep(i);
    }
    buttons.forEach((button, i) => button.addEventListener('click', () => chooseStep(i)));
    get('next').addEventListener('click', () => {
      chooseStep(state.step + 1);
      heading.focus();
    });
    history.addEventListener('toggle', () => {
      if (history.open && !get('history').firstElementChild) {
        const lesson = lessons[state.step];
        const runs = lesson.models.map((id, index) => ({
          history: saved[id].history, label: lesson.labels[index], ...settings[id]
        }));
        window.WavePhysicsHistory.render(get('history'), runs, lesson.trainingNote);
      }
    });
    for (const button of views) button.addEventListener('click', () => {
      state.view = button.dataset.waterView;
      views.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      refresh();
    });
    get('locations').addEventListener('change', event => { state.locations = event.target.checked; refresh(); });
    showStep(0);
    const api = {
      refresh,
      showLearnPoint(point, model) {
        state.learnPoint = {...point, model};
        state.time = point.time;
        playback.stop();
        showStep(model === 'wrong' ? 2 : model === 'strong' ? 1 : 0);
        return get('learn-reading');
      },
      onHide() {
        playback.stop();
        if (scheduled) cancelAnimationFrame(scheduled);
        scheduled = 0;
        state.learnPoint = null;
      }
    };
    mounted.set(host, api);
    return api;
  }
  window.WavePhysicsLab = Object.freeze({mount});
})();
