/**
 * AkariNet PocketTTS Lite — offline int8 + built-in Akari embedding.
 * Audio post-process matches Akari_TTS_Fixed.html (enhance + 1.1× varispeed).
 * Does not use the legacy root worker / voice.mp3 stack.
 */
(function () {
  'use strict';

  var SAMPLE_RATE = 24000;
  var MODEL_BUNDLE = 'english_2m_refl_2026-10';
  var BASE = (function () {
    try {
      if (document.currentScript && document.currentScript.src) {
        return new URL('.', document.currentScript.src).href;
      }
    } catch (_) {}
    return new URL('./', window.location.href).href;
  })();

  var ASSET_NAMES = [
    'bundle.json',
    'bos_before_voice.npy',
    'flow_lm_flow_int8.onnx',
    'flow_lm_main_int8.onnx',
    'mimi_decoder_int8.onnx',
    'text_conditioner_int8.onnx',
    'tokenizer.model',
    'ort-wasm-simd-threaded.wasm'
  ];

  var engine = null;
  var embedding = null;
  var embeddedAssets = null;
  var audioCtx = null;
  var playQueue = [];
  var isPlaying = false;
  var currentSource = null;
  var ready = false;
  var loading = true;
  var pending = [];

  window._speechQueue = window._speechQueue || [];

  var _ttsProgNote = null;
  function _ensureTtsProgNote() {
    var area = document.getElementById('notificationArea');
    if (!area) return null;
    if (_ttsProgNote && _ttsProgNote.isConnected) return _ttsProgNote;
    var note = document.createElement('div');
    note.className = 'notification-container ac-progress-note show';
    note.innerHTML =
      '<div class="notification-content">' +
      '<div class="notification-title">Akari Voice</div>' +
      '<div class="notification-body ac-prog-body">Starting…</div>' +
      '<div class="ac-prog-track"><div class="ac-prog-fill" style="width:0%"></div></div>' +
      '</div>' +
      '<button class="notification-close" type="button" aria-label="Dismiss">✕</button>';
    var close = function () {
      note.classList.remove('show');
      setTimeout(function () { try { note.remove(); } catch (_) {} }, 350);
      if (_ttsProgNote === note) _ttsProgNote = null;
    };
    note.querySelector('.notification-close').onclick = close;
    area.prepend(note);
    _ttsProgNote = note;
    return note;
  }
  function ttsProgress(percent, text) {
    var p = Math.max(0, Math.min(100, Math.round(percent)));
    var msg = text || 'Loading…';
    var note = _ensureTtsProgNote();
    if (note) {
      var body = note.querySelector('.ac-prog-body');
      var fill = note.querySelector('.ac-prog-fill');
      if (body) body.textContent = (p < 100 ? '[' + p + '%] ' : '') + msg;
      if (fill) fill.style.width = p + '%';
      if (p >= 100) {
        setTimeout(function () {
          if (_ttsProgNote === note) {
            note.classList.remove('show');
            setTimeout(function () { try { note.remove(); } catch (_) {} }, 350);
            _ttsProgNote = null;
          }
        }, 1600);
      }
    } else if (window.app && typeof window.app.notify === 'function') {
      try {
        window.app.notify('Akari Voice', (p < 100 ? '[' + p + '%] ' : '') + msg, {
          borderColors: ['#00c8c8', '#6aa8ff']
        });
      } catch (_) {}
    }
    console.log('[PocketTTS Lite]', p + '%', msg);
  }
  function notifyError(msg) {
    try {
      if (window.app && app.notify) {
        app.notify('PocketTTS Lite', msg, { borderColors: ['#ff5c7a', '#a33'] });
      } else {
        console.error('[PocketTTS Lite]', msg);
      }
    } catch (_) {
      console.error('[PocketTTS Lite]', msg);
    }
  }

  function loadScript(src) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = src;
      s.onload = resolve;
      s.onerror = function () { reject(new Error('Failed to load ' + src)); };
      document.head.appendChild(s);
    });
  }

  function validateEmbedding(value) {
    if (!value || value.format !== 'pockettts-speaker-embedding' || value.schemaVersion !== 1) {
      throw new Error('Unsupported Pocket TTS embedding JSON.');
    }
    if (value.modelBundle !== MODEL_BUNDLE || value.dtype !== 'float32') {
      throw new Error('Embedding is for a different model bundle or dtype.');
    }
    var dims = value.dims;
    if (!Array.isArray(dims) || dims.length !== 3 || dims[0] !== 1 || dims[2] !== 112) {
      throw new Error('Unexpected embedding tensor shape.');
    }
    var expected = dims[0] * dims[1] * dims[2];
    if (!Array.isArray(value.data) || value.data.length !== expected) {
      throw new Error('Embedding data incomplete.');
    }
    return { dims: dims.slice(), values: Float32Array.from(value.data) };
  }

  async function loadAssets() {
    if (embeddedAssets) return embeddedAssets;
    var assets = Object.create(null);
    for (var i = 0; i < ASSET_NAMES.length; i++) {
      var name = ASSET_NAMES[i];
      ttsProgress(8 + Math.round(((i + 1) / ASSET_NAMES.length) * 72), 'Loading model ' + (i + 1) + '/' + ASSET_NAMES.length + '…');
      var res = await fetch(new URL('models/' + name, BASE));
      if (!res.ok) throw new Error('Failed to fetch models/' + name + ' (' + res.status + ')');
      assets[name] = await res.arrayBuffer();
    }
    if (!assets['bundle.json'] || !assets['ort-wasm-simd-threaded.wasm'] || assets['mimi_encoder_int8.onnx']) {
      throw new Error('Compact model pack incomplete.');
    }
    embeddedAssets = assets;
    var ort = globalThis.PocketOfflineRuntime.ort;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';
    ort.env.wasm.wasmPaths = { wasm: 'pockettts-offline://assets/ort-wasm-simd-threaded.wasm' };
    var prefix = 'pockettts-offline://assets/';
    var prevFetch = window.fetch.bind(window);
    window.fetch = async function (input, init) {
      var url = typeof input === 'string' ? input : (input && input.url);
      if (!url || url.indexOf(prefix) !== 0) return prevFetch(input, init);
      var name = decodeURIComponent(url.slice(prefix.length));
      if (!Object.prototype.hasOwnProperty.call(embeddedAssets, name)) {
        throw new Error('Missing model asset: ' + name);
      }
      return new Response(embeddedAssets[name].slice(0), {
        status: 200,
        headers: {
          'Content-Type': name.endsWith('.json')
            ? 'application/json'
            : name.endsWith('.wasm')
              ? 'application/wasm'
              : 'application/octet-stream'
        }
      });
    };
    return embeddedAssets;
  }

  async function ensureEngine() {
    if (engine) return engine;
    if (!globalThis.PocketOfflineRuntime) {
      await loadScript(new URL('runtime/pockettts-lite.js', BASE).href);
    }
    if (!globalThis.PocketOfflineRuntime) throw new Error('PocketOfflineRuntime missing');
    await loadAssets();
    var loaded = await globalThis.PocketOfflineRuntime.loadPocketTts('pockettts-offline://assets', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    if (
      !loaded.metadata || loaded.metadata.flow_type !== 'pointwise' ||
      !loaded.flowLmFlow || loaded.flowLmFlow.inputNames.join(',') !== 'c,x' ||
      loaded.flowLmFlow.outputNames.join(',') !== 'latent'
    ) {
      await loaded.dispose();
      throw new Error('Embedded model has unexpected interface.');
    }
    loaded.metadata.flow_type = 'drifting';
    engine = loaded;
    return engine;
  }

  async function ensureEmbedding() {
    if (embedding) return embedding;
    var res = await fetch(new URL('voice/akari-embedding.json', BASE));
    if (!res.ok) throw new Error('Failed to load akari-embedding.json');
    embedding = validateEmbedding(await res.json());
    return embedding;
  }

  function ensureAudio() {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE });
    }
    if (audioCtx.state === 'suspended') audioCtx.resume().catch(function () {});
    return audioCtx;
  }

function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeString = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };
    writeString(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); writeString(8, "WAVE");
    writeString(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    writeString(36, "data"); view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) { const value = Math.max(-1, Math.min(1, samples[i])); view.setInt16(offset, value < 0 ? value * 32768 : value * 32767, true); }
    return new Blob([buffer], { type: "audio/wav" });
  }
  const PLAYBACK_SPEED = 1.1;

  function removeDcOffset(samples) {
    let sum = 0;
    for (let i = 0; i < samples.length; i++) sum += samples[i];
    const mean = samples.length ? sum / samples.length : 0;
    const out = new Float32Array(samples.length);
    for (let i = 0; i < samples.length; i++) out[i] = samples[i] - mean;
    return out;
  }

  function deArtifactSpeechStrong(samples, sr) {
    const n = samples.length;
    if (n < 32) return new Float32Array(samples);
    const out = new Float32Array(samples);

    const runPass = (buf, residMult, stepThresh, maxSpan, keepFrac) => {
      const resid = new Float32Array(n);
      for (let i = 2; i < n; i++) {
        resid[i] = Math.abs(buf[i] - (2 * buf[i - 1] - buf[i - 2]));
      }
      const block = Math.max(64, Math.floor(sr * 0.015));
      const localScale = new Float32Array(n);
      const scratch = new Float32Array(block);
      for (let b = 0; b < n; b += block) {
        const end = Math.min(n, b + block);
        const len = end - b;
        for (let i = 0; i < len; i++) scratch[i] = resid[b + i];
        const sub = scratch.subarray(0, len).sort();
        const keep = Math.max(1, Math.floor(len * keepFrac));
        let sum = 0;
        for (let i = 0; i < keep; i++) sum += sub[i];
        const sc = Math.max(0.008, (sum / keep) * 1.4826);
        for (let i = b; i < end; i++) localScale[i] = sc;
      }
      const bad = new Uint8Array(n);
      for (let i = 2; i < n - 2; i++) {
        const step = Math.abs(buf[i] - buf[i - 1]);
        if (resid[i] > localScale[i] * residMult || step > stepThresh) bad[i] = 1;
      }
      const bad2 = new Uint8Array(bad);
      for (let i = 3; i < n - 3; i++) {
        if (bad[i]) {
          bad2[i - 1] = 1;
          bad2[i + 1] = 1;
        } else if ((bad[i - 1] || bad[i - 2] || bad[i - 3]) && (bad[i + 1] || bad[i + 2] || bad[i + 3])) {
          bad2[i] = 1;
        }
      }
      let i = 2;
      while (i < n - 2) {
        if (bad2[i]) {
          let j = i;
          while (j < n - 2 && bad2[j]) j++;
          const span = j - i;
          if (span <= maxSpan) {
            const x0 = buf[Math.max(0, i - 2)], x1 = buf[i - 1];
            const y0 = buf[j], y1 = buf[Math.min(n - 1, j + 1)];
            const m0 = x1 - x0, m1 = y1 - y0;
            const slopeScale = Math.min(span, 6) * 0.2;
            for (let k = 0; k < span; k++) {
              const t = (k + 1) / (span + 1);
              const t2 = t * t, t3 = t2 * t;
              buf[i + k] = (2 * t3 - 3 * t2 + 1) * x1
                + (t3 - 2 * t2 + t) * m0 * slopeScale
                + (-2 * t3 + 3 * t2) * y0
                + (t3 - t2) * m1 * slopeScale;
            }
          }
          i = j + 1;
        } else i++;
      }
    };

    runPass(out, 4.0, 0.15, 320, 0.65);
    runPass(out, 4.2, 0.13, 96, 0.70);

    const smoothed = new Float32Array(out);
    for (let i = 2; i < n - 2; i++) {
      const d2 = Math.abs(out[i] - 0.5 * (out[i - 1] + out[i + 1]));
      const localAmp = (Math.abs(out[i - 2]) + Math.abs(out[i - 1]) + Math.abs(out[i]) + Math.abs(out[i + 1]) + Math.abs(out[i + 2])) * 0.2;
      if (d2 > Math.max(0.016, localAmp * 0.55)) {
        smoothed[i] = 0.2 * out[i - 1] + 0.6 * out[i] + 0.2 * out[i + 1];
      }
    }

    const atk = Math.exp(-1 / (sr * 0.01));
    const rel = Math.exp(-1 / (sr * 0.14));
    const gateThresh = 0.014;
    let env = 0, gain = 1;
    for (let k = 0; k < n; k++) {
      const a = Math.abs(smoothed[k]);
      env = a > env ? atk * env + (1 - atk) * a : rel * env + (1 - rel) * a;
      const target = env < gateThresh ? 0.16 + 0.84 * Math.pow(env / gateThresh, 1.6) : 1.0;
      gain = 0.996 * gain + 0.004 * target;
      smoothed[k] *= gain;
    }

    return smoothed;
  }

  function smoothHarmonicGrain(samples, sr) {
    const n = samples.length;
    const win = 512;
    const hop = 256;
    if (n < win * 2) return new Float32Array(samples);

    const hann = new Float32Array(win);
    for (let i = 0; i < win; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (win - 1)));

    const out = new Float32Array(n);
    const norm = new Float32Array(n);
    const minLag = Math.floor(sr / 520);
    const maxLag = Math.min(Math.floor(sr / 75), win - 1);

    for (let pos = 0; pos + win <= n; pos += hop) {
      let e0 = 0;
      for (let i = 0; i < win; i++) {
        const v = samples[pos + i];
        e0 += v * v;
      }
      const rms = Math.sqrt(e0 / win);

      let bestLag = 0;
      let bestCorr = 0;
      if (rms > 0.012 && pos >= maxLag && pos + win + maxLag < n) {
        for (let lag = minLag; lag <= maxLag; lag++) {
          let num = 0, eLag = 0;
          for (let i = 0; i < win; i += 2) {
            const a = samples[pos + i];
            const b = samples[pos + i - lag];
            num += a * b;
            eLag += b * b;
          }
          const r = num / Math.sqrt((e0 * 0.5) * eLag + 1e-9);
          if (r > bestCorr) {
            bestCorr = r;
            bestLag = lag;
          }
        }
      }

      // Pitch-synchronous harmonic comb: reinforces periodic voice harmonics, cancels aperiodic grain & jitter
      const strength = bestCorr > 0.30 ? Math.min(1.0, (bestCorr - 0.30) * 1.45) : 0;
      const wSide = 0.30 * strength;
      const wCenter = 1.0 - 2 * wSide;

      for (let i = 0; i < win; i++) {
        const idx = pos + i;
        let val = samples[idx];
        if (strength > 0) {
          val = wCenter * val + wSide * samples[idx - bestLag] + wSide * samples[idx + bestLag];
        }
        if (idx > 1 && idx < n - 2) {
          val = 0.05 * samples[idx - 2] + 0.16 * samples[idx - 1] + 0.58 * val + 0.16 * samples[idx + 1] + 0.05 * samples[idx + 2];
        }
        out[idx] += val * hann[i];
        norm[idx] += hann[i];
      }
    }

    for (let i = 0; i < n; i++) {
      out[i] = norm[i] > 1e-5 ? out[i] / norm[i] : samples[i];
    }
    return out;
  }

  function stabilizeVoiceTone(samples, sr) {
    const n = samples.length;
    if (n < 128) return new Float32Array(samples);
    const out = new Float32Array(n);

    const cLow = Math.exp((-2 * Math.PI * 450) / sr);
    const cMid = Math.exp((-2 * Math.PI * 1800) / sr);
    let lp1 = 0, lp2 = 0;
    const lowB = new Float32Array(n);
    const midB = new Float32Array(n);
    const highB = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = samples[i];
      lp1 = cLow * lp1 + (1 - cLow) * x;
      lp2 = cMid * lp2 + (1 - cMid) * x;
      lowB[i] = lp1;
      midB[i] = lp2 - lp1;
      highB[i] = x - lp2;
    }

    let baseL = 0, baseM = 0, baseH = 0, activeCnt = 0;
    for (let i = 0; i < n; i++) {
      const al = Math.abs(lowB[i]), am = Math.abs(midB[i]), ah = Math.abs(highB[i]);
      if (al + am + ah > 0.016) {
        baseL += al; baseM += am; baseH += ah;
        activeCnt++;
      }
    }
    if (activeCnt < 32) return new Float32Array(samples);
    baseL /= activeCnt; baseM /= activeCnt; baseH /= activeCnt;
    const baseTot = baseL + baseM + baseH;

    const cSyl = Math.exp(-1 / (sr * 0.055));
    const cWord = Math.exp(-1 / (sr * 0.42));
    const cPhrase = Math.exp(-1 / (sr * 1.2));
    const cSmooth = Math.exp(-1 / (sr * 0.06));

    let sL = baseL, sM = baseM, sH = baseH;
    let wL = baseL, wM = baseM, wH = baseH;
    let pL = baseL, pM = baseM, pH = baseH;
    let gLvl = 1.0, gLow = 1.0, gHigh = 1.0;

    const softPull = (targetRatio, deadzone, strength, minG, maxG) => {
      if (targetRatio > deadzone) {
        return Math.min(maxG, deadzone * Math.pow(targetRatio / deadzone, strength));
      }
      if (targetRatio < 1 / deadzone) {
        return Math.max(minG, (1 / deadzone) * Math.pow(targetRatio * deadzone, strength));
      }
      return Math.pow(targetRatio, 0.25);
    };

    for (let i = 0; i < n; i++) {
      const al = Math.abs(lowB[i]), am = Math.abs(midB[i]), ah = Math.abs(highB[i]);
      const tot = al + am + ah;

      sL = cSyl * sL + (1 - cSyl) * al;
      sM = cSyl * sM + (1 - cSyl) * am;
      sH = cSyl * sH + (1 - cSyl) * ah;

      if (tot > 0.014) {
        wL = cWord * wL + (1 - cWord) * al;
        wM = cWord * wM + (1 - cWord) * am;
        wH = cWord * wH + (1 - cWord) * ah;
        pL = cPhrase * pL + (1 - cPhrase) * al;
        pM = cPhrase * pM + (1 - cPhrase) * am;
        pH = cPhrase * pH + (1 - cPhrase) * ah;
      }

      const sTot = sL + sM + sH;
      const wTot = wL + wM + wH;
      const pTot = 0.55 * (pL + pM + pH) + 0.45 * baseTot;

      let tLvl = 1.0, tLow = 1.0, tHigh = 1.0;
      if (sTot > 0.014 && wTot > 0.014 && pTot > 0.014) {
        const sylVsWord = wTot / sTot;
        const wordVsPhrase = pTot / wTot;
        tLvl = softPull(sylVsWord * 0.6 + (sylVsWord * wordVsPhrase) * 0.4, 1.15, 0.72, 0.55, 1.75);

        const refLowRatio = (0.5 * pL + 0.5 * baseL + 0.003) / (0.5 * pM + 0.5 * baseM + 0.005);
        const curLowRatio = (0.55 * sL + 0.45 * wL + 0.003) / (0.55 * sM + 0.45 * wM + 0.005);
        tLow = softPull(refLowRatio / curLowRatio, 1.14, 0.68, 0.58, 1.65);

        const refHighRatio = (0.5 * pH + 0.5 * baseH + 0.002) / (0.5 * pM + 0.5 * baseM + 0.005);
        const curHighRatio = (0.55 * sH + 0.45 * wH + 0.002) / (0.55 * sM + 0.45 * wM + 0.005);
        tHigh = softPull(refHighRatio / curHighRatio, 1.14, 0.68, 0.58, 1.65);
      }

      gLvl = cSmooth * gLvl + (1 - cSmooth) * tLvl;
      gLow = cSmooth * gLow + (1 - cSmooth) * tLow;
      gHigh = cSmooth * gHigh + (1 - cSmooth) * tHigh;

      out[i] = (lowB[i] * gLow + midB[i] + highB[i] * gHigh) * gLvl;
    }
    return out;
  }

  function compressLongSilences(samples, sr, maxPauseSec = 0.28, threshDb = -42) {
    const win = Math.max(1, Math.floor(sr * 0.02));
    const thresh = Math.pow(10, threshDb / 20);
    const maxPauseSamples = Math.floor(sr * maxPauseSec);
    const fade = Math.floor(sr * 0.015);
    const isSilent = [];
    for (let i = 0; i < samples.length; i += win) {
      const end = Math.min(samples.length, i + win);
      let sq = 0;
      for (let j = i; j < end; j++) sq += samples[j] * samples[j];
      isSilent.push(Math.sqrt(sq / (end - i)) < thresh);
    }
    const minSilentWins = Math.ceil(maxPauseSamples / win);
    const keepWins = Math.max(2, Math.floor((sr * 0.22) / win));
    const chunks = [];
    let w = 0;
    while (w < isSilent.length) {
      if (!isSilent[w]) {
        const start = w * win;
        while (w < isSilent.length && !isSilent[w]) w++;
        const end = Math.min(samples.length, w * win);
        chunks.push(samples.slice(start, end));
      } else {
        const runStart = w;
        while (w < isSilent.length && isSilent[w]) w++;
        const runLen = w - runStart;
        const start = runStart * win;
        const end = Math.min(samples.length, w * win);
        if (runLen <= minSilentWins) {
          chunks.push(samples.slice(start, end));
        } else {
          const halfKeep = Math.floor((keepWins * win) / 2);
          const left = samples.slice(start, Math.min(end, start + halfKeep));
          const right = samples.slice(Math.max(start, end - halfKeep), end);
          for (let i = 0; i < Math.min(fade, left.length); i++) left[left.length - 1 - i] *= i / fade;
          for (let i = 0; i < Math.min(fade, right.length); i++) right[i] *= i / fade;
          chunks.push(left, right);
        }
      }
    }
    const total = chunks.reduce((acc, c) => acc + c.length, 0);
    const out = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) {
      out.set(c, offset);
      offset += c.length;
    }
    return out;
  }

  function resampleVarispeed(samples, rate = PLAYBACK_SPEED) {
    if (Math.abs(rate - 1.0) < 0.005 || samples.length < 8) return new Float32Array(samples);
    const outLen = Math.max(1, Math.floor(samples.length / rate));
    const out = new Float32Array(outLen);
    const maxIdx = samples.length - 1;
    for (let i = 0; i < outLen; i++) {
      const pos = i * rate;
      const idx = Math.floor(pos);
      const t = pos - idx;
      const p0 = samples[Math.max(0, idx - 1)];
      const p1 = samples[Math.min(maxIdx, idx)];
      const p2 = samples[Math.min(maxIdx, idx + 1)];
      const p3 = samples[Math.min(maxIdx, idx + 2)];
      const a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
      const a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
      const a2 = -0.5 * p0 + 0.5 * p2;
      const a3 = p1;
      out[i] = ((a0 * t + a1) * t + a2) * t + a3;
    }
    return out;
  }

  function activeRms(samples) {
    let sum = 0, count = 0;
    for (let i = 0; i < samples.length; i++) {
      const a = Math.abs(samples[i]);
      if (a > 0.01) {
        sum += samples[i] * samples[i];
        count++;
      }
    }
    return count > 0 ? Math.sqrt(sum / count) : 0;
  }

  function preserveVolumeAndFade(processed, reference, sr) {
    const out = new Float32Array(processed);
    const refRms = activeRms(reference);
    const procRms = activeRms(out);
    if (refRms > 1e-5 && procRms > 1e-5) {
      const gain = Math.max(0.5, Math.min(2.0, refRms / procRms));
      for (let i = 0; i < out.length; i++) out[i] = Math.max(-0.99, Math.min(0.99, out[i] * gain));
    }
    const fadeIn = Math.min(Math.floor(sr * 0.008), out.length >> 2);
    const fadeOut = Math.min(Math.floor(sr * 0.02), out.length >> 2);
    for (let i = 0; i < fadeIn; i++) out[i] *= i / fadeIn;
    for (let i = 0; i < fadeOut; i++) out[out.length - 1 - i] *= i / fadeOut;
    return out;
  }

  async function enhanceAudioSamples(samples, sampleRate) {
    const OfflineContext = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OfflineContext) throw new Error("Audio enhancement needs OfflineAudioContext support in this browser.");
    const cleaned = compressLongSilences(
      stabilizeVoiceTone(
        smoothHarmonicGrain(deArtifactSpeechStrong(removeDcOffset(samples), sampleRate), sampleRate),
        sampleRate
      ),
      sampleRate
    );
    if (cleaned.length < 64) return cleaned;
    const offline = new OfflineContext(1, cleaned.length, sampleRate);
    const buffer = offline.createBuffer(1, cleaned.length, sampleRate);
    buffer.copyToChannel(cleaned, 0);
    const source = offline.createBufferSource();
    source.buffer = buffer;

    const hp = offline.createBiquadFilter();
    hp.type = "highpass";
    hp.frequency.value = 90;
    hp.Q.value = 0.7;

    const deMud = offline.createBiquadFilter();
    deMud.type = "peaking";
    deMud.frequency.value = 240;
    deMud.Q.value = 1.0;
    deMud.gain.value = -3.5;

    const presence = offline.createBiquadFilter();
    presence.type = "peaking";
    presence.frequency.value = 2600;
    presence.Q.value = 0.8;
    presence.gain.value = 1.5;

    const deRasp = offline.createBiquadFilter();
    deRasp.type = "peaking";
    deRasp.frequency.value = 3800;
    deRasp.Q.value = 1.0;
    deRasp.gain.value = -4.0;

    const deFizz = offline.createBiquadFilter();
    deFizz.type = "peaking";
    deFizz.frequency.value = 5800;
    deFizz.Q.value = 1.2;
    deFizz.gain.value = -3.0;

    const lp = offline.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = 6400;
    lp.Q.value = 0.7;

    source.connect(hp);
    hp.connect(deMud);
    deMud.connect(presence);
    presence.connect(deRasp);
    deRasp.connect(deFizz);
    deFizz.connect(lp);
    lp.connect(offline.destination);
    source.start(0);

    const rendered = await offline.startRendering();
    return preserveVolumeAndFade(rendered.getChannelData(0), samples, sampleRate);
  }

  function selectTake(mode, autoPlay = false) {
    const isEnh = mode === "enhanced";
    const url = isEnh ? enhancedUrl : originalUrl;
    if (!url) return;
    outputAudio.src = url;
    downloadLink.href = url;
    downloadLink.download = isEnh ? "pockettts-enhanced.wav" : "pockettts-original.wav";
    $("#outputMeta").textContent = isEnh ? enhancedMeta : originalMeta;
    $("#playEnhanced").className = isEnh ? "primary" : "secondary";
    $("#playOriginal").className = isEnh ? "secondary" : "primary";
    if (autoPlay) outputAudio.play().catch(() => {});
  }
  


  // --- Piper/Kitten-style clean + sentence parse (TTS input only) ---
  var MAX_CHARS = 180;
  var MIN_WORDS = 1;

  function cleanForSpeech(raw) {
    if (!raw || !String(raw).trim()) return '';
    var text = String(raw).replace(/\r\n?/g, '\n');
    text = text.replace(/```[\s\S]*?```/g, ' ');
    text = text.replace(/~~~[\s\S]*?~~~/g, ' ');
    text = text.replace(/!\[([^\]]*)\]\([^)]+\)/g, ' ');
    text = text.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1');
    text = text.replace(/https?:\/\/\S+/gi, ' ');
    text = text.replace(/^\s{0,3}#{1,6}\s+/gm, '');
    text = text.replace(/^\s*>+\s?/gm, '');
    text = text.replace(/^\s*(?:[-*+]\s+|\d+[.)]\s+)/gm, '');
    text = text.replace(/^\s*[-*_]{3,}\s*$/gm, ' ');
    text = text.replace(/^\s*\|.*\|\s*$/gm, function (line) {
      return /\|\s*:?-{2,}:?\s*(?:\||$)/.test(line)
        ? ' '
        : line.replace(/^\s*\|/, '').replace(/\|\s*$/, '').replace(/\s*\|\s*/g, ', ');
    });
    text = text.replace(/`([^`]+)`/g, '$1');
    text = text.replace(/~~([^~]+)~~/g, '$1');
    text = text.replace(/(\*\*|__)(.*?)\1/g, '$2');
    text = text.replace(/([*_])(.*?)\1/g, '$2');
    var actionWords = /^(?:ahem|blinks?|blush(?:es|ing)?|chuckles?|coughs?|cries|exhales?|giggles?|gasps?|grins?|groans?|laughs?|nods?|pants?|shrugs?|sighs?|smiles?|sniffles?|sobs?|stammers?|stares?|yawns?|whispers?|winces?)\.?$/i;
    text = text.replace(/\*([^*\n]+)\*/g, function (_, content) {
      return actionWords.test(content.trim()) ? ' ' : content;
    });
    text = text.replace(/\(([^()\n]{1,40})\)/g, function (whole, content) {
      return actionWords.test(content.trim()) ? ' ' : whole;
    });
    text = text.replace(/\[([^\[\]\n]{1,40})\]/g, function (whole, content) {
      return actionWords.test(content.trim()) ? ' ' : whole;
    });
    text = text.split('\n').map(function (line) { return line.trim(); }).filter(Boolean).join(' ');
    return text.replace(/\s+/g, ' ').trim();
  }

  function protectAbbreviations(text) {
    var token = 'PTTLITE_DOT';
    var abbreviations = ['Mr.', 'Mrs.', 'Ms.', 'Dr.', 'Prof.', 'Sr.', 'Jr.', 'St.', 'vs.', 'etc.', 'e.g.', 'i.e.'];
    abbreviations.forEach(function (abbr) {
      text = text.replace(new RegExp('\\b' + abbr.replace(/\./g, '\\.') + '(?=\\s|$)', 'gi'), function (m) {
        return m.replace(/\./g, token);
      });
    });
    text = text.replace(/\b(\d+)\.(?=\d)/g, '$1' + token);
    return { text: text, token: token };
  }

  function restoreProtected(text, token) {
    return text.replace(new RegExp(token, 'g'), '.');
  }

  function wordCount(text) {
    var m = String(text || '').trim().match(/\S+/g);
    return m ? m.length : 0;
  }

  function splitLongChunk(text) {
    var chunks = [];
    var remaining = text.trim();
    while (remaining.length > MAX_CHARS) {
      var window = remaining.slice(0, MAX_CHARS + 1);
      var cut = -1;
      var punctuation = /[,;:]\s+/g;
      var match;
      while ((match = punctuation.exec(window))) {
        if (match.index + 1 <= MAX_CHARS) cut = match.index + 1;
      }
      if (cut < 1) {
        var space = window.lastIndexOf(' ', MAX_CHARS);
        cut = space > 0 ? space : MAX_CHARS;
      }
      chunks.push(remaining.slice(0, cut).trim());
      remaining = remaining.slice(cut).trim();
    }
    if (remaining) chunks.push(remaining);
    return chunks;
  }

  function parseForSpeech(rawText) {
    var cleaned = cleanForSpeech(rawText);
    if (!cleaned) return [];
    var protectedText = protectAbbreviations(cleaned);
    var text = protectedText.text;
    var token = protectedText.token;
    var parts = text.split(/(?<=[.!?]+["')\]]?)\s+/);
    var chunks = [];
    parts.forEach(function (part) {
      part = part.trim();
      if (!part) return;
      chunks = chunks.concat(splitLongChunk(part));
    });
    for (var i = 0; i < chunks.length - 1; i++) {
      if (chunks[i].length < 12 && (chunks[i].endsWith(',') || chunks[i].endsWith(':'))) {
        chunks[i + 1] = chunks[i] + ' ' + chunks[i + 1];
        chunks.splice(i, 1);
        i--;
      }
    }
    return chunks.map(function (chunk) {
      return restoreProtected(chunk, token).replace(/\s+/g, ' ').trim();
    }).filter(function (c) {
      return c && (wordCount(c) >= MIN_WORDS || c.length > 0);
    });
  }


  async function synthesizeEnhanced(text) {
    var eng = await ensureEngine();
    var emb = await ensureEmbedding();
    var ort = globalThis.PocketOfflineRuntime.ort;
    var tensor = new ort.Tensor('float32', emb.values.slice(), emb.dims);
    eng.voiceEmbeddings.set('imported-voice', Promise.resolve(tensor));
    eng.voiceStates.delete('imported-voice');
    var rawSamples = await eng.synthesize(text, 'imported-voice', 1);
    var sampleRate = eng.sampleRate || SAMPLE_RATE;
    var enhancedSamples = resampleVarispeed(
      await enhanceAudioSamples(rawSamples, sampleRate),
      PLAYBACK_SPEED
    );
    return { samples: enhancedSamples, sampleRate: sampleRate };
  }

  function samplesToBuffer(samples, sampleRate) {
    var ctx = ensureAudio();
    var buf = ctx.createBuffer(1, samples.length, sampleRate);
    // resample to context rate if needed
    if (Math.abs(ctx.sampleRate - sampleRate) > 1) {
      var ratio = ctx.sampleRate / sampleRate;
      var len = Math.max(1, Math.floor(samples.length * ratio));
      var buf2 = ctx.createBuffer(1, len, ctx.sampleRate);
      var ch = buf2.getChannelData(0);
      for (var i = 0; i < len; i++) {
        var src = i / ratio;
        var i0 = Math.floor(src);
        var i1 = Math.min(samples.length - 1, i0 + 1);
        var f = src - i0;
        ch[i] = samples[i0] * (1 - f) + samples[i1] * f;
      }
      return buf2;
    }
    buf.copyToChannel(samples, 0);
    return buf;
  }

  function emitTtsEnd(detail) {
    try {
      window.dispatchEvent(new CustomEvent('akari:tts-end', { detail: detail || { source: 'pockettts-lite' } }));
    } catch (_) {}
  }
  function emitTtsStart(detail) {
    try {
      window.dispatchEvent(new CustomEvent('akari:tts-start', { detail: detail || { source: 'pockettts-lite' } }));
    } catch (_) {}
  }

  var activeUtterances = 0; // buffers still to play for open speak jobs
  var speakChain = Promise.resolve();

  function playNext() {
    if (isPlaying) return;
    if (!playQueue.length) return;
    isPlaying = true;
    var ctx = ensureAudio();
    var item = playQueue.shift();
    var buffer = item && item.buffer ? item.buffer : item;
    var meta = item && item.meta ? item.meta : {};
    var source = ctx.createBufferSource();
    source.buffer = buffer;
    currentSource = source;
    var finished = false;
    var finish = function () {
      if (finished) return;
      finished = true;
      isPlaying = false;
      currentSource = null;
      if (activeUtterances > 0) activeUtterances -= 1;
      // One akari:tts-end per original speak() once all of its chunks (and prior queue) drained
      if (meta.finalChunk && activeUtterances === 0 && playQueue.length === 0) {
        emitTtsEnd({ source: 'pockettts-lite', text: meta.rootText || meta.text || '' });
      }
      setTimeout(playNext, 40);
    };
    if (meta.firstChunk) emitTtsStart({ source: 'pockettts-lite', text: meta.rootText || meta.text || '' });
    if (window.AkariLipsync && typeof window.AkariLipsync.playThrough === 'function') {
      window.AkariLipsync.playThrough(ctx, source, finish);
    } else {
      source.connect(ctx.destination);
      source.onended = finish;
      try { source.start(0); } catch (e) { finish(); }
    }
  }

  async function speakImpl(text) {
    var t = String(text || '').trim();
    if (!t) {
      emitTtsEnd({ source: 'pockettts-lite', text: '' });
      return;
    }
    var chunks = parseForSpeech(t);
    if (!chunks.length) {
      emitTtsEnd({ source: 'pockettts-lite', text: t });
      return;
    }
    for (var i = 0; i < chunks.length; i++) {
      var piece = chunks[i];
      var result = await synthesizeEnhanced(piece);
      activeUtterances += 1;
      playQueue.push({
        buffer: samplesToBuffer(result.samples, result.sampleRate),
        meta: {
          text: piece,
          rootText: t,
          firstChunk: i === 0,
          finalChunk: i === chunks.length - 1
        }
      });
      playNext();
    }
  }

  function flushPending() {
    var q = pending.splice(0, pending.length);
    q.forEach(function (t) { speak(t); });
  }

  function speak(text) {
    if (text == null || text === '') return;
    var t = String(text);
    if (!ready) {
      pending.push(t);
      return;
    }
    speakChain = speakChain.then(function () {
      return speakImpl(t);
    }).catch(function (e) {
      console.error('[PocketTTS Lite]', e);
      notifyError(String(e && e.message ? e.message : e));
      emitTtsEnd({ source: 'pockettts-lite', error: true });
    });
  }

  function interrupt() {
    pending = [];
    var had = isPlaying || playQueue.length > 0 || activeUtterances > 0;
    playQueue = [];
    activeUtterances = 0;
    speakChain = Promise.resolve();
    try {
      if (currentSource) currentSource.stop();
    } catch (_) {}
    currentSource = null;
    isPlaying = false;
    if (had) emitTtsEnd({ source: 'pockettts-lite', interrupted: true });
  }

  // Writable isReady — some boot paths assign tts.isReady = true
  window.tts = {
    isReady: false,
    speak: speak,
    interrupt: interrupt
  };
  window.speak = speak;
  window.interruptTTS = interrupt;

  (async function boot() {
    try {
      ttsProgress(2, 'PocketTTS Lite starting…');
      await ensureEmbedding();
      ttsProgress(8, 'Voice embedding ready…');
      await ensureEngine();
      ready = true;
      loading = false;
      window.tts.isReady = true;
      ttsProgress(100, 'Voice ready');
      flushPending();
    } catch (e) {
      loading = false;
      console.error('[PocketTTS Lite] init failed', e);
      notifyError('PocketTTS Lite failed: ' + (e && e.message ? e.message : e));
    }
  })();
})();
