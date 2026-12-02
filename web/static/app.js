/**
 * AR Handwriting Studio Client Engine
 * Supports zero-syntax plain typing AND deep inline backslash escape codes.
 */

const PRESETS = {
  plain: 'Hello World!',
  study: [
    '\\double_margin \\paper{cream} \\lh{56} \\s{2} \\b{0.75}',
    '\\label{Theorem 1.} \\scale{1.15} \\w{1.85} \\seed{54} \\c{forest}Autoregressive Stroke Synthesis\\c{}',
    '\\seed{54} Points are sampled \\c{crimson}step by step\\c{}',
    '\\seed{54} from a \\c{teal}Gaussian Mixture Network\\c{}.',
    '\\indent{16} \\seed{54} \\vwidth{0.45} Smooth calligraphic ink flow!',
  ].join('\n'),
  ledger: [
    '\\double_margin \\paper{aged} \\lh{54} \\s{2} \\b{0.75}',
    '\\label{Experiment Log} \\seed{54} \\c{navy}Bias Temperature Safety Guard\\c{}',
    '\\seed{61} Forcing unit temp avoids collapse',
    '\\seed{54} when \\c{crimson}positive bias\\c{} sharpens peaks.',
    '\\t \\seed{54} Baseline tilt is detrended cleanly.',
  ].join('\n'),
  forest: [
    '\\ruled \\paper{forest} \\lh{58} \\wrap{40} \\s{1} \\b{0.75}',
    '\\label{Dark Canvas Mode} \\c{cream}Escape Code Handwriting Studio\\c{}',
    '\\seed{54} \\c{cyan}Zero syntax needed for plain text,\\c{}',
    '\\seed{54} yet \\c{amber}full ink control\\c{} stays in reach.',
  ].join('\n'),
  blueprint: [
    '\\grid{22} \\paper{blueprint} \\lh{54} \\s{3} \\b{0.75}',
    '\\label{Spec Sheet} \\c{white}Vector Catmull-Rom Cubic Splines\\c{}',
    '\\c{cyan}Infinitely scalable SVG trajectories\\c{}',
    'at just a few KB per document.',
  ].join('\n'),
  primed: [
    '\\ruled \\paper{white} \\lh{54} \\b{0.8}',
    '\\label{Corpus Primed: Writer a01-000u} \\prime{a01-000u} \\c{navy}Primed style matches writer slant.\\c{}',
    '\\br',
    '\\label{Corpus Primed: Writer a01-007w} \\prime{a01-007w} \\c{forest}Switched cleanly to another writer.\\c{}',
  ].join('\n'),
};

document.addEventListener('DOMContentLoaded', () => {
  const textInput = document.getElementById('text-input');
  const writeBtn = document.getElementById('write-btn');
  const downloadBtn = document.getElementById('download-btn');
  const canvasContainer = document.getElementById('canvas-container');
  const speedSlider = document.getElementById('speed-slider');
  const legibilitySlider = document.getElementById('legibility-slider');
  const widthSlider = document.getElementById('width-slider');
  const styleSelect = document.getElementById('style-select');
  const ruledToggle = document.getElementById('ruled-toggle');
  const codesToggleBtn = document.getElementById('codes-toggle-btn');
  const codesCloseBtn = document.getElementById('codes-close-btn');
  const codesDrawer = document.getElementById('codes-drawer');
  const modeBadge = document.getElementById('mode-badge');
  const syntaxList = document.getElementById('syntax-list');
  const toast = document.getElementById('toast');

  let currentSvgData = null;
  let isGenerating = false;
  let activeAnimationId = 0;
  let animationTimers = [];

  function autoResizeTextarea() {
    textInput.style.height = 'auto';
    textInput.style.height = Math.min(164, Math.max(52, textInput.scrollHeight)) + 'px';
  }

  function updateSliderFill(slider) {
    const min = parseFloat(slider.min) || 0;
    const max = parseFloat(slider.max) || 100;
    const val = parseFloat(slider.value) || 0;
    const pct = ((val - min) / (max - min)) * 100;
    slider.style.background = `linear-gradient(to right, #0066ff 0%, #0066ff ${pct}%, #e2e8f0 ${pct}%, #e2e8f0 100%)`;
  }

  [speedSlider, legibilitySlider, widthSlider].forEach(s => {
    updateSliderFill(s);
    s.addEventListener('input', () => updateSliderFill(s));
  });

  function showToast(msg, duration = 2400) {
    toast.textContent = msg;
    toast.classList.add('show');
    setTimeout(() => {
      toast.classList.remove('show');
    }, duration);
  }

  function clearPendingAnimations() {
    animationTimers.forEach(id => clearTimeout(id));
    animationTimers = [];
  }

  function setDrawerOpen(open) {
    codesDrawer.classList.toggle('open', open);
    codesToggleBtn.classList.toggle('active', open);
    codesToggleBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    codesDrawer.setAttribute('aria-hidden', open ? 'false' : 'true');
  }

  codesToggleBtn.addEventListener('click', () => {
    setDrawerOpen(!codesDrawer.classList.contains('open'));
  });
  codesCloseBtn.addEventListener('click', () => setDrawerOpen(false));

  async function loadSyntaxReference() {
    try {
      const res = await fetch('/api/syntax');
      if (!res.ok) return;
      const data = await res.json();
      if (!Array.isArray(data.syntax)) return;
      syntaxList.innerHTML = '';
      data.syntax.forEach(item => {
        const li = document.createElement('li');
        const codeEl = document.createElement('code');
        codeEl.textContent = item.code;
        const descEl = document.createTextNode(item.desc);
        li.appendChild(codeEl);
        li.appendChild(descEl);
        syntaxList.appendChild(li);
      });
    } catch (err) {
      console.warn('Could not load syntax metadata:', err);
    }
  }

  function insertAtCursor(snippet) {
    const start = textInput.selectionStart ?? textInput.value.length;
    const end = textInput.selectionEnd ?? textInput.value.length;
    const val = textInput.value;
    textInput.value = val.slice(0, start) + snippet + val.slice(end);
    const caret = start + snippet.length;
    textInput.focus();
    textInput.setSelectionRange(caret, caret);
    autoResizeTextarea();
  }

  document.querySelectorAll('.snippet-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      insertAtCursor(btn.dataset.insert || '');
    });
  });

  document.querySelectorAll('.preset-chip').forEach(btn => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.preset;
      if (!PRESETS[key]) return;
      textInput.value = PRESETS[key];
      autoResizeTextarea();
      synthesize();
    });
  });

  async function synthesize() {
    const text = textInput.value.trim();
    if (!text) {
      showToast('Please type some text to write');
      textInput.focus();
      return;
    }

    if (isGenerating) return;
    isGenerating = true;
    writeBtn.disabled = true;
    writeBtn.textContent = 'Writing...';

    clearPendingAnimations();
    activeAnimationId++;
    const animationToken = activeAnimationId;

    try {
      const payload = {
        text: text,
        style: styleSelect.value,
        legibility: parseFloat(legibilitySlider.value),
        stroke_width: parseFloat(widthSlider.value),
        ruled: ruledToggle.checked,
      };

      const res = await fetch('/api/synthesize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        throw new Error(`Server returned ${res.status}`);
      }

      const data = await res.json();
      currentSvgData = data.svg;

      if (data.has_markup) {
        modeBadge.textContent = 'Escape Code Mode';
        modeBadge.classList.add('is-markup');
      } else {
        modeBadge.textContent = 'Plain Mode';
        modeBadge.classList.remove('is-markup');
      }

      renderStrokes(data, animationToken);
    } catch (err) {
      console.error('Synthesis error:', err);
      showToast('Error generating handwriting: ' + err.message);
    } finally {
      isGenerating = false;
      writeBtn.disabled = false;
      writeBtn.textContent = 'Write!';
    }
  }

  function renderStrokes(data, animationToken) {
    canvasContainer.innerHTML = data.svg;
    const svgElem = canvasContainer.querySelector('svg');
    if (!svgElem) return;

    const paths = Array.from(svgElem.querySelectorAll('path.handwriting-stroke'));
    if (!paths.length) return;

    const sliderWidth = parseFloat(widthSlider.value) || 1.35;
    paths.forEach(p => {
      if (!p.dataset.markupWidth) {
        p.style.strokeWidth = `${sliderWidth}px`;
      }
    });

    const speedVal = parseFloat(speedSlider.value) || 3.5;
    if (speedVal >= 9.5) {
      paths.forEach(p => {
        p.style.strokeDasharray = 'none';
        p.style.strokeDashoffset = '0';
        p.style.opacity = '1';
      });
      return;
    }

    const lengths = paths.map(p => {
      try {
        return Math.max(4, p.getTotalLength());
      } catch (e) {
        return 60;
      }
    });

    paths.forEach((p, i) => {
      const len = lengths[i];
      p.style.strokeDasharray = `${len} ${len}`;
      p.style.strokeDashoffset = `${len}`;
      p.style.opacity = '0';
    });

    const totalLength = lengths.reduce((acc, v) => acc + v, 0);
    const basePxPerSec = speedVal * 190.0;
    const maxTotalDuration = Math.max(0.8, 9.0 / speedVal);
    const pxPerSec = Math.max(basePxPerSec, totalLength / maxTotalDuration);
    const interStrokeGap = paths.length > 150 ? 0.002 : 0.012;

    let delay = 0;
    paths.forEach((p, i) => {
      const len = lengths[i];
      const duration = Math.max(0.025, Math.min(0.9, len / pxPerSec));

      const tId = setTimeout(() => {
        if (activeAnimationId !== animationToken) return;
        p.style.opacity = '1';
        p.style.transition = `stroke-dashoffset ${duration}s ease-out`;
        p.style.strokeDashoffset = '0';
      }, delay * 1000);
      animationTimers.push(tId);

      delay += duration + interStrokeGap;
    });
  }

  widthSlider.addEventListener('input', () => {
    const sw = parseFloat(widthSlider.value) || 1.35;
    const paths = canvasContainer.querySelectorAll('path.handwriting-stroke');
    paths.forEach(p => {
      if (!p.dataset.markupWidth) {
        p.style.strokeWidth = `${sw}px`;
      }
    });
  });

  styleSelect.addEventListener('change', synthesize);
  ruledToggle.addEventListener('change', synthesize);

  downloadBtn.addEventListener('click', () => {
    if (!currentSvgData) {
      showToast('No handwriting generated yet to download');
      return;
    }
    const blob = new Blob([currentSvgData], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `handwriting_${Date.now()}.svg`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showToast('Downloaded SVG vector file!');
  });

  textInput.addEventListener('input', autoResizeTextarea);

  textInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      synthesize();
    }
  });

  writeBtn.addEventListener('click', synthesize);

  autoResizeTextarea();
  loadSyntaxReference();
  synthesize();
});
