(() => {
  'use strict';

  function bind({button, slider, output, getTime, onTime, intervals = 100}) {
    let frame = null;
    slider.min = '0';
    slider.max = '1';
    slider.step = String(1 / intervals);

    function sync() {
      const time = getTime(), playing = frame !== null;
      slider.value = time.toFixed(2);
      output.textContent = time.toFixed(2);
      button.textContent = playing ? 'Pause' : time >= 1 ? 'Replay wave' : 'Play wave';
      button.setAttribute('aria-pressed', String(playing));
    }

    function stop() {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
      sync();
    }

    button.addEventListener('click', () => {
      if (frame !== null || document.hidden) { stop(); return; }
      if (getTime() >= 1) onTime(0);
      const firstStep = Math.round(getTime() * intervals);
      let start;
      function advance(now) {
        if (document.hidden) { stop(); return; }
        if (start === undefined) start = now;
        const step = Math.min(intervals, firstStep + Math.floor((now - start) * intervals / 7000));
        const time = step / intervals;
        if (time !== getTime()) {
          onTime(time);
          sync();
        }
        if (step === intervals) stop();
        else if (frame !== null) frame = requestAnimationFrame(advance);
      }
      frame = requestAnimationFrame(advance);
      sync();
    });

    slider.addEventListener('input', () => {
      onTime(Number(slider.value));
      stop();
    });
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    sync();
    return {stop, sync};
  }

  window.WaveTime = Object.freeze({bind});
})();
