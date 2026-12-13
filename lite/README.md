# PocketTTS Lite (offline Akari)

Fully offline **int8 Pocket TTS** with the built-in **Akari** speaker embedding.

This folder is **separate** from the legacy root worker + `voice.mp3` stack. Do not mix the two.

## Demo

Open `demo.html` (or GitHub Pages: `/AkariNet-PocketTTS/lite/demo.html`).

## AkariNet

Set the voice script to:

```text
https://76836.github.io/AkariNet-PocketTTS/lite/voice.js
```

Or use the Akari settings button **Akari voice (PocketTTS Lite offline)**.

## Audio path

Matches `Akari_TTS_Fixed.html`:

1. Synthesize with Pocket offline runtime  
2. Full enhancement chain (`enhanceAudioSamples`)  
3. **1.1×** `resampleVarispeed` (`PLAYBACK_SPEED = 1.1`)

## Layout

- `voice.js` — AkariNet entry (`window.speak` / `interruptTTS`)
- `runtime/pockettts-lite.js` — offline runtime
- `models/` — ONNX + ORT wasm + tokenizer
- `voice/akari-embedding.json` — built-in Akari embedding
