# Web app and voice assistant

Everything here runs on the board. The model uses the NPU; speech recognition, speech output and the wake word use the CPU.

| Part | Role |
|---|---|
| `server.py` | OpenAI-style API on port 8010 (this board only): chat, speech to text, text to speech |
| [Open WebUI](https://github.com/open-webui/open-webui) | The web page, in Docker |
| Caddy | HTTPS for the local network, in Docker |
| `wake.py` | Listens for "Hey Dysk" |
| TinyASR | Speech to text |
| Supertonic 3 | Text to speech |
| `lights/` | Arduino app for the LED matrix |

## First start

The web app opens to your network only after an administrator account exists.

1. Start everything. The first start also downloads the Docker images.

   ```bash
   bash assistant/board.sh start
   ```

2. In a browser **on the board**, open `http://localhost:3000` and create your account. The first account is the administrator.
3. Start it again to open it to your network:

   ```bash
   bash assistant/board.sh start
   ```

4. From another device, open `https://<board address>:8443`. The browser warns until you trust the board's own certificate authority, which you can copy out with:

   ```bash
   docker cp gemma-https:/data/caddy/pki/authorities/local/root.crt gemma-board-ca.crt
   ```

5. For "Hey Dysk", sign the listener in to your account, then start once more. It stores an access key, not your password.

   ```bash
   cd assistant && ../venv/bin/python link_voice.py && bash board.sh start
   ```

To start it all at power-on: `bash assistant/board.sh autostart`. Other commands are `stop`, `status` and `no-autostart`.

Only one program can use the NPU, so stop the assistant before using the command-line chat.

## "Hey Dysk"

Say "Hey Dysk, what is the weather today?" in one go, or say "Hey Dysk", wait for the tone, then ask. One second of silence ends the question. "Hey Dysk, stop" ends a spoken answer.

- Nothing is stored or sent before the phrase is heard.
- Questions and answers also appear in the web app. Within 10 minutes, the next question continues the same chat.
- The microphone and speaker are whatever the operating system uses by default.

### How the wake word works

A small keyword detector runs all the time and uses about half of one CPU core. It has three lists of pronunciations in `models/wake/`:

| List | Counts when |
|---|---|
| `keywords.txt` | Heard clearly |
| `keywords_unsure.txt` | Speech to text also reads something like "Hey Dysk" |
| `keywords_short.txt` | Said quickly, with quiet before and after |

Similar phrases can still trigger it now and then. To use your own phrase, edit these lists with sounds from `en.phone`, and the spellings at the top of `wake.py`.

## LED matrix (optional)

Copy `lights/` to `~/ArduinoApps/hey-dysk-lights`, start it with `arduino-app-cli app start user:hey-dysk-lights`, and add `"lights": "~/ArduinoApps/hey-dysk-lights/data/state"` to `assistant/wake.json`.

Breathing dot: ready. Spreading rings: listening. Moving dot: thinking. Bars: speaking. Tick: done. Question mark: nothing heard. X: something failed. Dark: not running.

## Settings

`assistant/config.json`, for the server:

| Setting | Default | Meaning |
|---|---|---|
| `engine_args` | `["--draft", "7"]` | Options for the engine |
| `languages` | `["en"]` | Languages to recognize. The installed pack also has `es`, `it` and `pt` |
| `voice` | 3 | 0 to 9 |
| `speech_steps` | 5 | 8 is clearer and slower |
| `temp` | 0.7 | Lower is less random |
| `use_tools` | true | |

`assistant/wake.json`, for the listener. Everything it accepts is at the top of `wake.py`:

| Setting | Default | Meaning |
|---|---|---|
| `volume` | 1.0 | Loudness of spoken answers |
| `silence` | 1.0 | Seconds of quiet that end a question |
| `max_tokens` | 500 | Longest spoken answer |
| `style` | | System prompt for spoken answers |
| `speaker_min` | 0 | If something turns the output below this level, it is put back to its last audible level |

## Security

- The model server, the listener and the web app's plain HTTP port accept connections from the board only. The network sees one port, 8443, over HTTPS.
- That port answers private IPv4 addresses only and needs an account. Do not forward it to the internet.
- `wake.json` and `.webui_key` hold secrets. Git ignores them; do not share them.

## Tests

With the assistant running:

```bash
cd assistant
../venv/bin/python test_server.py       # the API: chat, tools, speech, errors (a few minutes)
../venv/bin/python test_memory.py       # dates, summaries
../venv/bin/python test_wake.py         # wake word, with synthetic speech
```
