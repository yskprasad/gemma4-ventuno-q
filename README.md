# Gemma 4 12B on the Arduino Ventuno Q

A 12-billion-parameter language model running **entirely on the NPU of a single-board computer**, with a command-line chat, a web app, and a hands-free voice assistant around it. No cloud model and no API keys.

| On an Arduino Ventuno Q (QCS8275, 16 GB) | |
|---|---|
| Reply speed | about **10 tokens/s** (4.2 without draft tokens) |
| Reading a prompt | about 208 tokens/s |
| Conversation length | 4,096 tokens, with automatic summaries beyond that |
| Loading | 45 to 60 seconds |
| Memory | about 7.5 GB |

Converted model: **[yskprasad/gemma-4-12B-it-qat-ventuno-q-npu](https://huggingface.co/yskprasad/gemma-4-12B-it-qat-ventuno-q-npu)** on Hugging Face.

## How it fits together

```mermaid
flowchart TB
    mic["'Hey Dysk' listener<br/>(CPU)"] --> webui
    browser["Browser on your network"] -->|HTTPS| webui["Open WebUI"]
    webui --> server["server.py<br/>OpenAI-style API, speech in and out"]
    cli["gemma_chat.py<br/>command line"] --> harness
    server --> harness["Harness<br/>prompt, tools, summaries"]
    harness <--> tools["Tools: web search, weather,<br/>calculator, date, holidays"]
    harness <-->|token numbers| engine["gemma-npu (C++)<br/>drafting, KV cache, sampling"]
    engine --> npu["Hexagon v75 NPU<br/>17 model parts + draft model,<br/>in 5 processes"]
```

- **The model** only turns tokens into more tokens. It has no clock, no internet and no memory between calls.
- **The engine** makes that fast on this chip: it splits the model across NPU processes, shares memory between them, and checks several drafted tokens at once.
- **The harness** turns it into an assistant: it writes the prompt, runs the tools the model asks for, and condenses long conversations.
- **The assistant** adds ways to reach it: a web page, a microphone, a speaker and the LED matrix.

More detail: [the model](docs/model.md) · [the engine](docs/engine.md) · [the harness](docs/harness.md) · [web app and voice](docs/assistant.md)

## Why this model

- **It was trained to be 4-bit.** Most models lose quality when squeezed to 4 bits afterwards. Google trained this version with 4-bit rounding in the loop, in blocks of 32 weights. The Hexagon NPU supports that same block size, so little is lost in conversion.
- **It is the largest Gemma 4 that fits comfortably.** At 4 bits, the 12B model leaves about half of the board's 16 GB for everything else.
- **It comes with its own draft model.** Google publishes a small multi-token prediction (MTP) model for it. That makes replies about 2.4 times faster without changing what the big model would say.
- **Its attention is cheap to store.** 40 of its 48 layers only look back 1,024 tokens, so the whole 4,096-token memory takes about 200 MB.
- **It can call tools,** using a format built into its training.
- **It is Apache 2.0,** so the converted weights can be shared.

## Install

You need an Arduino Ventuno Q with Ubuntu 24.04, about 12 GB of free storage, and internet for the download.

```bash
git clone https://github.com/yskprasad/gemma4-ventuno-q
cd gemma4-ventuno-q
./install.sh
```

The installer shows Qualcomm's licence for the NPU runtime and asks you to accept it. Those four libraries are downloaded from Qualcomm and are not part of this repository. Use `./install.sh --chat-only` to skip the web app and voice parts.

Ask something:

```bash
venv/bin/python loader/gemma_chat.py -p "What is the capital of France?"
```

Chat (`/tools`, `/context`, `/compact`, `/reset`, `/quit`):

```bash
venv/bin/python loader/gemma_chat.py
```

Turn on private web search (needs Docker):

```bash
bash loader/setup_search.sh
```

Start the web app and "Hey Dysk" (needs Docker):

```bash
bash assistant/board.sh start
```

The first start needs an administrator account; [the assistant guide](docs/assistant.md) walks through it.

> [!WARNING]
> Never stop the engine with `kill -9`. NPU memory can stay locked until the board restarts. Use Ctrl-C, `/quit` or `board.sh stop`.

## What leaves the board

Your conversation and your voice stay on the board. When a tool is used, the search words go to the search engines behind SearXNG (or to DuckDuckGo and Wikipedia), and a city name goes to Open-Meteo. `--no-tools` turns all of that off.

## Measured speed

`loader/bench.py`, 100-token replies, always picking the most likely token:

| Prompt | Tokens/s |
|---|---|
| Drafting off, average | 4.2 |
| **Drafting on, average of 6** | **10.1** |
| Open question / story | 7.1 / 6.8 |
| Korean | 9.3 |
| Python / maths / JSON | 13.2 / 15.4 / 18.1 |

Predictable text drafts better, which is why JSON is more than twice as fast as a story.

## Known limits

- **Text only.** The picture and audio parts of Gemma 4 were not converted.
- **One conversation at a time.** Switching chats works, but the first reply afterwards is slower because the history is read again.
- **It can be confidently wrong.** For products and events newer than its training, it may answer about a similar older product even after a correct search. Check anything important.
- **Web search is best effort.** Public search engines limit automated use, and the model sees short excerpts, not whole pages.
- **No standard benchmarks have been run** on the converted model. See [the checks that were done](docs/model.md#how-it-was-checked).

## Repository layout

| Folder | Contents |
|---|---|
| `loader/` | The NPU engine (C++), chat harness, tools, and speed and accuracy checks |
| `assistant/` | API server, web app setup, wake word, speech, LED matrix app |
| `docs/` | How each part works |
| `model/` | Created by the installer |

## Licence

The code is Apache 2.0. The model weights are Google DeepMind's, also Apache 2.0. Other parts have their own terms: see [THIRD_PARTY.md](THIRD_PARTY.md). This project is not affiliated with Google, Qualcomm or Arduino.
