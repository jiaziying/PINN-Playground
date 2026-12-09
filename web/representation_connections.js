/* Values shown on the architecture diagrams and the learned inputs to a selected unit. */
(() => {
  'use strict';

  const rankedRows = new WeakMap();
  function connections(source, block, unit) {
    const row = block?.weights[unit];
    if (!row) return [];
    if (!rankedRows.has(row)) {
      const neighbors = row.map((weight, index) => ({stage:source, unit:index, weight}));
      neighbors.sort((a,b) => Math.abs(b.weight) - Math.abs(a.weight) || a.unit - b.unit);
      rankedRows.set(row, neighbors);
    }
    return rankedRows.get(row);
  }

  function rankedInputs(kind, net, stageId, unit) {
    if (stageId === 'input' || stageId === 'encode' || stageId === 'basis') return [];
    if (net.kind === 'mlp') {
      const match = /^hidden(\d+)$/.exec(stageId);
      const layer = stageId === 'output' ? net.layers.length - 1 : match ? Number(match[1]) : -1;
      const source = layer > 0 ? 'hidden' + (layer - 1) : kind === 'fourier' ? 'encode' : 'input';
      return connections(source, net.layers[layer], unit);
    }
    if (kind === 'gated') {
      if (stageId === 'output') return connections('mix' + (net.gates.length - 1), net.out, unit);
      const gate = /^gate(\d+)$/.exec(stageId);
      if (gate) {
        const i = Number(gate[1]);
        return connections(i === 0 ? 'start' : 'mix' + (i - 1), net.gates[i], unit);
      }
      if (stageId.startsWith('mix')) return [];
      if (stageId === 'u' || stageId === 'v' || stageId === 'start') {
        return connections('input', stageId === 'start' ? net.h : net[stageId], unit);
      }
    }
    if (kind === 'rbf' && stageId === 'output') return connections('basis', net.out, unit);
    return [];
  }

  function incoming(kind, net, stageId, unit, isVisible) {
    const ranked=rankedInputs(kind,net,stageId,unit);
    return (isVisible ? ranked.filter(edge=>isVisible(edge.stage,edge.unit)) : ranked).slice(0,6);
  }

  window.WaveRepresentationConnections = Object.freeze({incoming});
})();
