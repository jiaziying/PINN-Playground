/* Route the four experiments, mounting each one when it first becomes visible. */
(() => {
  'use strict';
  const experiment = document.getElementById('experiment');
  const tabs = Array.from(experiment.querySelectorAll('[data-wave-track]'));
  const trackIds = tabs.map(tab => tab.dataset.waveTrack);
  const labs = {
    physics: window.WavePhysicsLab,
    representation: window.WaveRepresentationLab,
    inverse: window.WaveInverseLab,
    operator: window.WaveOperatorLab
  };
  const instances = new Map();
  const returnToLearn = document.getElementById('wave-return-learn');
  const panel = id => document.getElementById('wave-panel-' + id);
  let active = null;
  let inExperiment = false;
  let routing = false;
  let learnCaller = null;
  document.querySelector('.wave-track-list').after(returnToLearn);

  function setRoute(hash) {
    if (location.hash === hash) return;
    try {
      history.pushState(null, '', hash);
    } catch (error) {
      // Some offline viewers restrict the History API but allow fragments.
      if (error.name !== 'SecurityError') throw error;
      location.hash = hash;
    }
  }

  function activate(id) {
    if (active && active !== id) instances.get(active)?.onHide?.();
    tabs.forEach(tab => {
      const key = tab.dataset.waveTrack;
      const selected = key === id;
      tab.setAttribute('aria-selected', String(selected));
      tab.tabIndex = selected ? 0 : -1;
      panel(key).hidden = !selected;
    });
    active = id;
    if (!instances.has(id)) {
      const host = panel(id).querySelector('[data-wave-mount]');
      instances.set(id, labs[id].mount(host) || labs[id]);
    } else {
      instances.get(id).refresh?.();
    }
    return instances.get(id);
  }

  function openTrack(id = 'physics', write = true) {
    if (!trackIds.includes(id)) return;
    routing = true;
    try {
      if (!experiment.classList.contains('active')) {
        document.querySelector('.nav-link[data-view="experiment"]').click();
      }
      inExperiment = true;
      const instance = activate(id);
      if (write) setRoute('#experiment/' + id);
      return instance;
    } finally {
      routing = false;
    }
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => openTrack(tab.dataset.waveTrack));
    tab.addEventListener('keydown', event => {
      const n = tabs.length;
      const next = {ArrowRight: (index + 1) % n, ArrowLeft: (index + n - 1) % n, Home: 0, End: n - 1}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      tabs[next].focus();
      tabs[next].click();
    });
  });

  const focusWhenVisible = element => requestAnimationFrame(() => requestAnimationFrame(() => {
    element.focus({preventScroll: true});
    element.scrollIntoView({block: 'center', behavior: 'auto'});
  }));

  function fromLearn(id, model) {
    const point = Object.fromEntries([['time','t'],['x','x'],['y','y']].map(([key, axis]) =>
      [key, Number(document.getElementById('wp-' + axis).value)]));
    learnCaller = document.getElementById(id === 'physics' ? 'wp-inspect' : 'arch-from-learn');
    returnToLearn.hidden = false;
    const instance = openTrack(id);
    if (id === 'physics') {
      const reading = instance.showLearnPoint(point, model);
      focusWhenVisible(reading);
    } else {
      instance.setPoint?.(point);
      const location = panel(id).querySelector('[data-rep-point]') || panel(id);
      location.tabIndex = -1;
      focusWhenVisible(location);
    }
  }
  returnToLearn.addEventListener('click', () => {
    const caller = learnCaller;
    document.querySelector('.nav-link[data-view="learn"]').click();
    document.querySelector('.lesson-tab[data-lesson="residual"]').click();
    if (caller) focusWhenVisible(caller);
  });

  window.addEventListener('pinn:view', event => {
    if (routing) return;
    if (event.detail.name === 'experiment') {
      openTrack(active || 'physics');
    } else {
      if (inExperiment) instances.get(active)?.onHide?.();
      inExperiment = false;
      returnToLearn.hidden = true;
      setRoute('#' + event.detail.name);
    }
  });

  function restoreRoute() {
    const hash = location.hash.slice(1);
    if (hash === 'experiment' || hash === 'architectures' || hash.startsWith('experiment/')) {
      const key = hash === 'architectures' ? 'representation' : hash.split('/')[1];
      openTrack(trackIds.includes(key) ? key : 'physics', false);
    } else if (!hash || hash === 'explore' || hash === 'learn') {
      const view = hash || 'explore';
      if (inExperiment) instances.get(active)?.onHide?.();
      inExperiment = false;
      returnToLearn.hidden = true;
      const section = document.getElementById(view);
      if (!section.classList.contains('active')) {
        routing = true;
        try { document.querySelector('.nav-link[data-view="' + view + '"]').click(); }
        finally { routing = false; }
      }
    }
  }
  window.WaveExperiments = Object.freeze({open: openTrack, fromLearn});
  window.addEventListener('hashchange', restoreRoute);
  if (location.hash) restoreRoute();
})();
