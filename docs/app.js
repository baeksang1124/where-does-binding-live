(() => {
  'use strict';
  const windowData = {
    '9-11': { end: 11, score: 0.30, ci: '[0.23, 0.38]' },
    '9-13': { end: 13, score: 0.45, ci: null },
    '9-15': { end: 15, score: 0.62, ci: '[0.54, 0.70]' },
    '9-17': { end: 17, score: 0.63, ci: null },
    '9-23': { end: 23, score: 0.87, ci: null }
  };
  const blockGrid = document.getElementById('blockGrid');
  const buttons = [...document.querySelectorAll('[data-window]')];
  const tiles = [];
  if (blockGrid) {
    for (let block = 0; block < 24; block++) {
      const tile = document.createElement('span');
      tile.className = 'block-tile';
      tile.textContent = block;
      blockGrid.append(tile);
      tiles.push(tile);
    }
  }
  function selectWindow(key) {
    const data = windowData[key];
    if (!data) return;
    for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.window === key));
    for (let i = 0; i < tiles.length; i++) {
      const injected = i >= 9 && i <= data.end;
      tiles[i].classList.toggle('active', injected);
      tiles[i].classList.toggle('block-start', i === 9);
      tiles[i].setAttribute('aria-label', `Block ${i}: ${injected ? 'swapped text injected' : 'clean text pinned'}`);
    }
    document.getElementById('windowValue').textContent = data.score.toFixed(2);
    document.getElementById('windowDesc').textContent = `Blocks 9–${data.end} · joint-state stream${data.ci ? ` · 95% CI ${data.ci}` : ''}`;
    document.getElementById('windowMeter').style.width = `${data.score * 100}%`;
  }
  for (const button of buttons) button.addEventListener('click', () => selectWindow(button.dataset.window));
  selectWindow('9-15');

  const exampleTabs = [...document.querySelectorAll('[data-example]')];
  const examples = [...document.querySelectorAll('.example-panel')];
  function setExample(name, focus = false) {
    for (const tab of exampleTabs) {
      const active = tab.dataset.example === name;
      tab.classList.toggle('selected', active);
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && focus) tab.focus();
    }
    for (const panel of examples) {
      const active = panel.id === `panel-${name}`;
      panel.classList.toggle('active', active);
      panel.hidden = !active;
    }
  }
  for (const tab of exampleTabs) {
    tab.addEventListener('click', () => setExample(tab.dataset.example));
    tab.addEventListener('keydown', (event) => {
      if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      let index = exampleTabs.indexOf(tab);
      if (event.key === 'ArrowRight') index = (index + 1) % exampleTabs.length;
      if (event.key === 'ArrowLeft') index = (index + exampleTabs.length - 1) % exampleTabs.length;
      if (event.key === 'Home') index = 0;
      if (event.key === 'End') index = exampleTabs.length - 1;
      setExample(exampleTabs[index].dataset.example, true);
    });
  }
  setExample('sd35');

  const motionButton = document.getElementById('motionToggle');
  const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let paused = !!reduced;
  function updateMotion() {
    document.body.classList.toggle('motion-off', paused);
    if (motionButton) {
      motionButton.textContent = paused ? 'Resume motion' : 'Pause motion';
      motionButton.setAttribute('aria-pressed', String(paused));
      motionButton.setAttribute('aria-label', paused ? 'Resume animations' : 'Pause animations');
    }
  }
  if (motionButton) motionButton.addEventListener('click', () => { paused = !paused; updateMotion(); });
  updateMotion();
  const scenes = [...document.querySelectorAll('.motion-scene')];
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) entry.target.classList.toggle('in-view', entry.isIntersecting);
    }, { threshold: 0.12 });
    for (const scene of scenes) observer.observe(scene);
  } else {
    for (const scene of scenes) scene.classList.add('in-view');
  }

  const bibtex = `@inproceedings{baek2026binding,
  title     = {Where Does Binding Live? From {UNet} Cross-Attention Heads to the {MM-DiT} Text Stream},
  author    = {Baek, Sangyeol and Lee, Suan},
  booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
  year      = {2026}
}`;
  const copyBibtex = document.getElementById('copyBibtex');
  const copyStatus = document.getElementById('copyBibtexStatus');
  if (copyBibtex && copyStatus) copyBibtex.addEventListener('click', async () => {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(bibtex);
      } else {
        const textarea = document.createElement('textarea');
        textarea.value = bibtex;
        textarea.style.position = 'fixed';
        textarea.style.left = '-10000px';
        document.body.append(textarea);
        textarea.select();
        const copied = document.execCommand('copy');
        textarea.remove();
        if (!copied) throw new Error('Copy unavailable');
      }
      copyStatus.textContent = 'Copied · preliminary entry, update when proceedings publish';
    } catch {
      copyStatus.textContent = 'Copy unavailable in this browser';
    }
  });
})();

(() => {
  'use strict';
  const figs = [...document.querySelectorAll('.deck-fig')];
  if (!('IntersectionObserver' in window)) return;
  const io = new IntersectionObserver(entries => {
    for (const e of entries) if (e.isIntersecting) { e.target.classList.add('play'); io.unobserve(e.target); }
  }, { threshold: 0.3 });
  for (const f of figs) io.observe(f);
})();
