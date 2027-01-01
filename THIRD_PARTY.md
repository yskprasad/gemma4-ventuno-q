# Third-party parts

Nothing below is stored in this repository unless noted. The installer or Docker downloads it from its source.

| Part | Licence | Notes |
|---|---|---|
| [Gemma 4 12B QAT and its MTP draft model](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized), Google DeepMind | Apache 2.0 | Converted weights are on Hugging Face |
| Qualcomm AI Runtime (QAIRT) 2.53 libraries | Qualcomm AI Stack License | Fetched from Qualcomm after you accept. They may not be redistributed on their own, and the licence rules out some uses |
| [TinyASR](https://github.com/dkaraush/tinyasr) | Apache 2.0 | `libtinyasr.so` in the release was built from commit `388ffb2` with `cargo rustc --release --features c-api --crate-type cdylib` |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and its keyword model | Apache 2.0 | |
| Supertonic 3 voices | Code MIT, model OpenRAIL-M | Commercial use allowed, with a list of forbidden uses |
| [Open WebUI](https://github.com/open-webui/open-webui) | Its own licence | Requires keeping its branding |
| [SearXNG](https://github.com/searxng/searxng) | AGPL-3.0 | Runs unmodified in its own container |
| [Caddy](https://github.com/caddyserver/caddy) | Apache 2.0 | |
| [Open-Meteo](https://open-meteo.com) | Free for non-commercial use | Weather |
