// Training fit to the shared height readings, using the original logged values.
(() => {
  'use strict';

  function svg(tag, attributes) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }

  function render(host, models, note) {
    const runs = models.map(({history, label, color, dash}) => ({
      label, color, dash, points: history.map(([step, , heightMse]) => [step, Math.sqrt(heightMse)])
    }));
    const first = runs[0].points[0][0], last = runs[0].points.at(-1)[0];
    const number = value => value.toLocaleString('en-US');
    const figure = document.createElement('figure');
    figure.className = 'water-fit-chart';
    figure.setAttribute('aria-label', 'Height error on the 56 training readings');
    figure.innerHTML = `
      <p class="water-fit-axis">Root-mean-square height error <small>(water-height units)</small></p>
      <div class="water-fit-grid" aria-hidden="true">
        <div class="water-fit-yticks"></div><div class="water-fit-plot"></div><div class="water-fit-ends"></div>
        <div class="water-fit-xticks"></div><div class="water-fit-x-title">Training step</div>
      </div>
      <p class="water-fit-summary"></p>
      <figcaption class="water-fit-conclusion"></figcaption>`;
    figure.querySelector('.water-fit-conclusion').textContent = note;
    host.replaceChildren(figure);
    const yTicks = figure.querySelector('.water-fit-yticks');
    const xTicks = figure.querySelector('.water-fit-xticks');
    const height = 146;
    const plot = svg('svg', {width: '100%', height, viewBox: '0 0 1000 ' + height, preserveAspectRatio: 'none'});
    const ends = svg('svg', {width: '100%', height, viewBox: '0 0 128 ' + height, preserveAspectRatio: 'none'});
    figure.querySelector('.water-fit-plot').append(plot);
    figure.querySelector('.water-fit-ends').append(ends);

    function tick(container, axis, position, value) {
      const label = document.createElement('span');
      label.style[axis] = position;
      label.textContent = value;
      container.append(label);
    }

    const max = Math.max(...runs.flatMap(run => run.points.map(([, rms]) => rms)));
    // Rounded zero-based axes preserve all logged values, including late spikes.
    const unit = 10 ** Math.floor(Math.log10(max / 4));
    const interval = [1, 2, 5, 10].find(n => n * unit >= max / 4) * unit;
    const levels = Math.ceil(max / interval);
    const x = step => (step - first) / (last - first);
    const y = rms => height * (1 - rms / (levels * interval));
    for (let i = 0; i <= levels; i++) {
      const rms = i * interval;
      tick(yTicks, 'top', y(rms) + 'px', Number(rms.toPrecision(3)).toString());
      plot.append(svg('line', {x1: 0, x2: 1000, y1: y(rms), y2: y(rms), stroke: '#405868', 'vector-effect': 'non-scaling-stroke'}));
    }
    const stride = 250;
    tick(xTicks, 'left', '0%', number(first));
    for (let step = (Math.floor(first / stride) + 1) * stride; step < last; step += stride) {
      tick(xTicks, 'left', 100 * x(step) + '%', number(step));
    }
    tick(xTicks, 'left', '100%', number(last));

    const labels = [];
    for (const run of runs) {
      const points = run.points.map(([step, rms]) => (1000 * x(step)).toFixed(2) + ',' + y(rms).toFixed(2)).join(' ');
      plot.append(svg('polyline', {points, fill: 'none', stroke: run.color, 'stroke-width': 2.3,
        'stroke-dasharray': run.dash || 'none', 'vector-effect': 'non-scaling-stroke'}));
      const rms = run.points.at(-1)[1];
      labels.push({label: run.label, color: run.color, rms, level: y(rms)});
    }
    // Label the ends of the lines directly. Leaders keep close endpoints legible.
    let nextLabel = height - 9;
    for (const {label, color, rms, level} of labels.sort((a, b) => b.level - a.level)) {
      const labelY = Math.min(level, nextLabel);
      nextLabel = labelY - 35;
      ends.append(svg('circle', {cx: 0, cy: level, r: 2.8, fill: color}));
      ends.append(svg('polyline', {points: '2,' + level + ' 13,' + labelY + ' 19,' + labelY, fill: 'none', stroke: color}));
      const name = svg('text', {x: 23, y: labelY - 3, fill: color, class: 'water-fit-series-name'});
      name.textContent = label;
      const value = svg('text', {x: 23, y: labelY + 11, fill: color, class: 'water-fit-series-value'});
      value.textContent = rms.toFixed(3);
      ends.append(name, value);
    }
    const finalReadings = runs.map(run => run.label + ' ' + run.points.at(-1)[1].toFixed(3));
    figure.querySelector('.water-fit-summary').textContent = 'Training steps ' + number(first) + ' to ' + number(last)
      + '. At step ' + number(last) + ', root-mean-square height errors are ' + finalReadings.join(', ') + '.';
  }
  window.WavePhysicsHistory = Object.freeze({render});
})();
