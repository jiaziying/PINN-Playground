/* Replay the wave-speed estimates from one saved inverse-PINN training run. */
(() => {
  'use strict';
  const mounted = new WeakMap();
  const speed = value => value.toFixed(2);
  const percent = value => (100 * value).toFixed(1) + '%';

  function mount(container) {
    if (!container) return;
    if (mounted.has(container)) return mounted.get(container);
    const data = window.PINN_INVERSE;
    if (!data) {
      container.textContent = 'The saved wave-speed experiment could not be loaded.';
      return;
    }
    const {meta, runs} = data;
    const {learned, wrong, correct} = runs.long;
    const history = learned.speedHistory;
    const start = meta.speedStart, truth = correct.summary.speed.mean;
    const lastIndex = history.length - 1;
    const lastStep = lastIndex * meta.historyEvery;
    const root = document.createElement('section');
    root.className = 'inverse-lab water-lesson';
    root.innerHTML = `<header class="water-intro"><h2>Discover the wave speed</h2>
      <p>In <em>Represent a wave</em>, we supplied the wave speed and asked each network to predict heights. Here we work backward from measured heights to estimate the unknown speed <i>c</i>. This is an <strong>inverse problem</strong>.</p></header>
      <section class="water-investigation" aria-labelledby="inv-question">
        <div class="inv-main water-text">
          <h3 id="inv-question">Can the PINN recover the speed from wave heights?</h3>
          <p class="rep-equation" role="math" aria-label="The second time derivative of wave height equals wave speed squared times the sum of the second spatial derivatives in x and y."><i>u</i><sub>tt</sub> = <b><i>c</i><sup>2</sup></b>(<i>u</i><sub>xx</sub> + <i>u</i><sub>yy</sub>)</p>
          <p>We start with <i>c</i> = ${speed(start)}, the slow guess from <em>Learn with physics</em>. The PINN adjusts both the predicted height <i>u</i> and the speed <i>c</i> to fit the ${meta.observations} readings and reduce the difference between the two sides of the equation.</p>
          <p class="inv-result">Across three training runs, the final speed estimate averaged <strong>${speed(learned.summary.speed.mean)}</strong>. The true speed was <strong>${speed(truth)}</strong>.</p>
        </div>
        <figure class="inv-replay" aria-labelledby="inv-replay-title">
          <figcaption><h4 id="inv-replay-title">Follow the estimate during training</h4>
            <p>Replay one training run or drag the slider. The dot shows the model’s estimate at that step.</p></figcaption>
          <div class="inv-readout">Estimated speed <i>c</i> <output data-inv="speed" aria-live="off"></output></div>
          <div class="inv-scale" role="img" data-inv="scale">
            <div class="inv-track">
              <span class="inv-pin inv-start" data-inv="start"><span>Starting guess<b>${speed(start)}</b></span></span>
              <span class="inv-pin inv-true" data-inv="truth"><span>True speed<b>${speed(truth)}</b></span></span>
              <span class="inv-dot" data-inv="dot"></span>
            </div>
          </div>
          <div class="water-transport">
            <button type="button" data-inv="play" aria-pressed="false">Replay training</button>
            <label class="water-time" for="inv-step">Training step <output data-inv="step" aria-live="off"></output></label>
            <input id="inv-step" type="range" min="0" max="${lastStep}" step="${meta.historyEvery}" value="${lastStep}">
          </div>
        </figure>
        <details class="water-history"><summary>Which height readings did the model see?</summary>
          <p>The simulation runs from <i>t</i> = 0 to 1. We reused the ${meta.observations} readings from the earlier experiment, all taken before <i>t</i> = ${speed(meta.windows.long)}. This leaves the last third available to check predictions.</p>
        </details>
        <details class="water-history"><summary>Did estimating the speed improve height predictions?</summary>
          <p>Keeping the starting guess fixed gave ${percent(wrong.summary.relativeL2.mean)} height error. Estimating the speed reduced it to ${percent(learned.summary.relativeL2.mean)}, close to the ${percent(correct.summary.relativeL2.mean)} obtained when the true speed was supplied. These percentages compare predicted and exact heights at ${meta.testPoints.toLocaleString('en-US')} unseen points, averaged over three runs.</p>
        </details>
      </section>`;
    container.append(root);

    const el = name => root.querySelector('[data-inv="' + name + '"]');
    const slider = root.querySelector('#inv-step'), play = el('play'), dot = el('dot');
    const scale = el('scale'), readout = el('speed'), stepReadout = el('step');
    const low = Math.min(start, truth, ...history), high = Math.max(start, truth, ...history);
    // Leave space for both endpoint labels at narrow screen widths.
    const position = value => (15 + 70 * (value - low) / (high - low)) + '%';
    el('start').style.left = position(start);
    el('truth').style.left = position(truth);

    let index = lastIndex, frame = null;
    function update() {
      const step = index * meta.historyEvery, value = speed(history[index]);
      slider.value = String(step);
      slider.setAttribute('aria-valuetext','Step '+step+', estimated speed '+value);
      stepReadout.textContent = step.toLocaleString('en-US');
      readout.textContent = value;
      dot.style.left = position(history[index]);
      scale.setAttribute('aria-label','Estimated speed '+value+' at training step '+step+'. Starting guess '+speed(start)+', true speed '+speed(truth)+'.');
      play.textContent = frame !== null ? 'Pause training' : index === lastIndex ? 'Replay training' : 'Play training';
      play.setAttribute('aria-pressed',String(frame !== null));
    }
    function pause() {
      if (frame !== null) window.cancelAnimationFrame(frame);
      frame = null;
      update();
    }
    play.addEventListener('click',()=>{
      if (frame !== null) { pause(); return; }
      if (index === lastIndex) index = 0;
      const first = index;
      let began;
      function advance(now) {
        if (document.hidden) { pause(); return; }
        if (began === undefined) began = now;
        const previous = index;
        index = Math.min(lastIndex, first + Math.floor((now - began) / 90));
        frame = index === lastIndex ? null : window.requestAnimationFrame(advance);
        if (index !== previous) update();
      }
      frame = window.requestAnimationFrame(advance);
      update();
    });
    slider.addEventListener('input',()=>{
      index = Math.round(Number(slider.value) / meta.historyEvery);
      pause();
    });
    document.addEventListener('visibilitychange',()=>{if (document.hidden) pause();});
    update();
    const api = {refresh:update, onHide:pause};
    mounted.set(container,api);
    return api;
  }
  window.WaveInverseLab = Object.freeze({mount});
})();
