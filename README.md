
<p align="left">
  <img src="https://raw.githubusercontent.com/76836/Akari/main/images/banner.png" width="100%" alt="AkariNet"/>
</p>


> ### **This repository is a part of the [AkariNet](https://github.com/76836/Akari/tree/main) project.**


# AkariNet-PocketTTS


An **AkariNet-compatible speech synthesis module** written in JavaScript, for local text-to-speech generation using ONNX Runtime Web.

## Credits
This project is a derivative work based on the [pocket-tts-web Hugging Face Space](https://huggingface.co/spaces/KevinAHM/pocket-tts-web) developed by **KevinAHM**. The core logic for this module was adapted from his original demo.


## PocketTTS Lite (offline Akari)

A separate offline int8 stack lives under [`lite/`](./lite/). It does not replace the legacy root worker / `voice.mp3` system.

- Demo: [`lite/demo.html`](./lite/demo.html)
- AkariNet voice URL: `https://76836.github.io/AkariNet-PocketTTS/lite/voice.js`
