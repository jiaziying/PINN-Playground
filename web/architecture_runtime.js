// Inference for the architecture comparison. Coordinates are always (t, x, y).
// Model objects and returned field arrays are read-only throughout the UI.
(() => {
  'use strict';

  const prepared = new WeakMap();
  const gridSide = 43;
  let referenceAtTime;

  function analyticWave(t, x, y) {
    const sinY = Math.sin(Math.PI * y);
    return 0.76 * Math.sin(Math.PI * x) * sinY * Math.cos(Math.PI * Math.SQRT2 * t)
      + 0.24 * Math.sin(2 * Math.PI * x) * sinY * Math.cos(Math.PI * Math.sqrt(5) * t);
  }

  // Each stage retains scratch space for repeated, synchronous evaluations. Each row
  // of derivatives holds [∂t, ∂x, ∂y, ∂tt, ∂xx, ∂yy] for one unit.
  function stage(size) {
    return {values: new Float64Array(size), derivatives: new Float64Array(6 * size)};
  }

  function prepare(model) {
    if (prepared.has(model)) return prepared.get(model);
    const encoding = model.inputEncoding;
    if (!encoding || !['raw', 'fourier'].includes(encoding.type)) {
      throw new TypeError('Unsupported architecture input encoding');
    }
    const fourier = encoding.type === 'fourier';
    const frequencies = fourier ? encoding.matrix.map(row => {
      if (row.length !== 3 || !row.every(Number.isFinite)) throw new TypeError('Invalid Fourier frequency vector');
      return row.map(value => value * 2 * Math.PI);
    }) : [];
    const rawCount = fourier && !encoding.includeRaw ? 0 : 3;
    const input = stage(rawCount + 2 * frequencies.length);
    let width = input.values.length;
    const layers = model.layers.map(layer => {
      const rows = layer.weights.length;
      if (!rows || layer.bias.length !== rows || layer.weights.some(row => row.length !== width)) {
        throw new TypeError('Inconsistent architecture layer width');
      }
      if (!['tanh', 'sine', 'linear'].includes(layer.activation)) throw new TypeError('Unknown layer activation');
      if (layer.activation === 'sine' && !Number.isFinite(layer.omega)) throw new TypeError('Missing sine frequency');
      const result = {...stage(rows), weights: layer.weights, bias: layer.bias, activation: layer.activation,
        omega: layer.omega, preactivation: new Float64Array(rows)};
      width = rows;
      return result;
    });
    if (!layers.length || width !== 1) throw new TypeError('Expected one scalar field output');
    const net = {input, rawCount, frequencies, layers};
    prepared.set(model, net);
    return net;
  }

  function setInputs(net, t, x, y, withDerivatives) {
    const {values, derivatives} = net.input;
    if (net.rawCount) {
      values[0] = t;
      values[1] = x;
      values[2] = y;
      if (withDerivatives) {
        derivatives[0] = 1;
        derivatives[7] = 1;
        derivatives[14] = 1;
      }
    }
    for (let k = 0; k < net.frequencies.length; k++) {
      const b = net.frequencies[k];
      const angle = b[0]*t + b[1]*x + b[2]*y;
      const s = Math.sin(angle), c = Math.cos(angle);
      const sinIndex = net.rawCount + k;
      const cosIndex = sinIndex + net.frequencies.length;
      values[sinIndex] = s;
      values[cosIndex] = c;
      if (withDerivatives) {
        for (let axis = 0; axis < 3; axis++) {
          const slope = b[axis];
          derivatives[6*sinIndex + axis] = c*slope;
          derivatives[6*cosIndex + axis] = -s*slope;
          derivatives[6*sinIndex + 3 + axis] = -s*slope*slope;
          derivatives[6*cosIndex + 3 + axis] = -c*slope*slope;
        }
      }
    }
  }

  function forward(net) {
    let input = net.input.values;
    for (const layer of net.layers) {
      for (let i = 0; i < layer.values.length; i++) {
        const row = layer.weights[i];
        let z = layer.bias[i];
        for (let j = 0; j < row.length; j++) z += row[j] * input[j];
        layer.preactivation[i] = z;
        switch (layer.activation) {
          case 'tanh': layer.values[i] = Math.tanh(z); break;
          case 'sine': layer.values[i] = Math.sin(layer.omega * z); break;
          default: layer.values[i] = z;
        }
      }
      input = layer.values;
    }
    return input[0];
  }

  function evaluate(model, t, x, y) {
    const net = prepare(model);
    setInputs(net, t, x, y, false);
    return forward(net);
  }

  function trace(model, t, x, y) {
    const net = prepare(model);
    setInputs(net, t, x, y, false);
    forward(net);
    const stages = [[t, x, y]];
    if (net.frequencies.length) stages.push(Array.from(net.input.values));
    for (const layer of net.layers) stages.push(Array.from(layer.values));
    return stages;
  }

  function differentiate(model, t, x, y) {
    const net = prepare(model);
    setInputs(net, t, x, y, true);
    const prediction = forward(net);
    let previous = net.input.derivatives;
    for (const layer of net.layers) {
      const current = layer.derivatives;
      for (let i = 0; i < layer.values.length; i++) {
        const row = layer.weights[i], base = i * 6;
        current.fill(0, base, base + 6);
        for (let j = 0; j < row.length; j++) {
          const w = row[j], from = j * 6;
          for (let d = 0; d < 6; d++) current[base + d] += w * previous[from + d];
        }
        const value = layer.values[i];
        let slope = 1, curvature = 0;
        if (layer.activation === 'tanh') {
          slope = 1 - value * value;
          curvature = -2 * value * slope;
        } else if (layer.activation === 'sine') {
          slope = layer.omega * Math.cos(layer.omega * layer.preactivation[i]);
          curvature = -layer.omega * layer.omega * value;
        }
        // For each coordinate a: (f(z))_aa = f''(z) z_a² + f'(z) z_aa.
        for (let axis = 0; axis < 3; axis++) {
          const index = base + axis, first = current[index];
          current[index + 3] = curvature * first * first + slope * current[index + 3];
          current[index] = slope * first;
        }
      }
      previous = current;
    }
    const [dt, dx, dy, dtt, dxx, dyy] = previous;
    return {prediction, dt, dx, dy, dtt, dxx, dyy, residual: dtt - dxx - dyy};
  }

  function referenceGrid(t) {
    if (referenceAtTime && referenceAtTime.t === t) return referenceAtTime;
    const reference = new Float32Array(gridSide * gridSide);
    const exact = new Float64Array(reference.length);
    let sumSquares = 0;
    for (let j = 0; j < gridSide; j++) {
      for (let i = 0; i < gridSide; i++) {
        const index = j*gridSide + i;
        const value = analyticWave(t, i/(gridSide-1), j/(gridSide-1));
        reference[index] = value;
        exact[index] = value;
        sumSquares += value * value;
      }
    }
    referenceAtTime = {t, exact, reference, sumSquares};
    return referenceAtTime;
  }

  function slice(model, t) {
    const net = prepare(model);
    if (net.lastSlice && net.lastSlice.t === t) return net.lastSlice;
    const {exact, reference, sumSquares} = referenceGrid(t);
    const prediction = new Float32Array(reference.length);
    const error = new Float32Array(reference.length);
    let squaredError = 0;
    for (let j = 0; j < gridSide; j++) {
      for (let i = 0; i < gridSide; i++) {
        const index = j*gridSide + i;
        setInputs(net, t, i/(gridSide-1), j/(gridSide-1), false);
        const value = forward(net), difference = value - exact[index];
        prediction[index] = value;
        error[index] = Math.abs(difference);
        squaredError += difference * difference;
      }
    }
    let residualSquares = 0, count = 0;
    for (let j = 1; j < 12; j += 2) {
      for (let i = 1; i < 12; i += 2) {
        const {residual} = differentiate(model, t, i/12, j/12);
        residualSquares += residual * residual;
        count++;
      }
    }
    net.lastSlice = {t, side: gridSide, reference, prediction, error,
      l2: Math.sqrt(squaredError / Math.max(sumSquares, 1e-10)), rms: Math.sqrt(residualSquares/count)};
    return net.lastSlice;
  }

  window.PINN_ARCH_RUNTIME = Object.freeze({analyticWave, evaluate, trace, differentiate, slice});
})();
