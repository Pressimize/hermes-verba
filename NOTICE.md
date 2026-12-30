# Third-party notices

This repository holds no model weights or vendored libraries. Python packages are installed by Hermes when the
plugin is enabled, models only on request; both keep their own licenses.

## Local models (`catalog.json` pins source, size and checksum)

- `faster-whisper/tiny`, `base`, `small`: Whisper conversions, MIT.
- `parakeet/tdt-0.6b-v3-int8`: NVIDIA Parakeet TDT 0.6B v3, int8 ONNX conversion by the sherpa-onnx project,
  CC-BY-4.0 (attribution required).
- `cohere-transcribe/2.0-nano-q8`: Cohere, Apache-2.0; GGUF conversion by handy-computer.

## Services and test tools

The own-server stage talks to [CrispASR](https://github.com/CrispStrobe/CrispASR). Cloud stages call Groq,
Mistral, OpenRouter and Fish Audio under each vendor's terms. Product names belong to their owners. The optional
browser tests install the packages listed in `tests/browser/package-lock.json`, each under its own license.
Screenshots under `docs/` show the plugin inside Hermes Agent (Nous Research).

## Authors and license

Pressimize, with Claude (Anthropic) as co-author. The code of this project is under the MIT License
([LICENSE](LICENSE)), which does not cover the third-party components listed here.
