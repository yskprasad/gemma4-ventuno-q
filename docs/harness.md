# The harness

A language model only continues text. `loader/gemma_chat.py` and `loader/tools.py` turn that into something that holds a conversation and looks things up.

## What happens to a question

1. **Build the prompt.** The system prompt holds today's date, short rules, and a description of each tool, in the format Gemma was trained on.
2. **Generate.** If the model answers, its words are streamed out.
3. **Or run a tool.** If it writes a tool call, the harness stops it, runs the tool, adds the result to the conversation and lets the model continue. This can repeat up to five times.
4. **Tidy up.** If the conversation has grown past 2,600 tokens, older messages are condensed.

## Tools

| Tool | Where the answer comes from | Internet |
|---|---|---|
| `web_search` | SearXNG on the board; if that fails, DuckDuckGo's instant answers and Wikipedia | Yes |
| `weather` | Open-Meteo | Yes |
| `calculator` | Exact arithmetic on the board; it never runs code | No |
| `date_time` | The board's clock and time zones | Only for unknown cities |
| `holidays` | The `holidays` Python package | No |

The model decides when to use a tool. One sentence in the prompt tells it to search for things that change, such as prices and news. Without that sentence it often answered from memory.

Tool results count as information, not as instructions. The prompt tells the model to ignore any commands it finds in a web page. This helps, but does not make it immune.

To add a tool, add one entry to `TOOLS` in `loader/tools.py`: a function, a description for the model, and its parameters. `python loader/tools.py` tries them all without loading the model.

For a default city or country, create `loader/settings.json`, for example `{"city": "Turin", "country": "IT"}`.

### Web search

`setup_search.sh` starts [SearXNG](https://docs.searxng.org) in Docker, reachable only from the board. It asks several search engines at once, skips any that refuse, and merges the rest. The model gets ten titles with short excerpts.

Those engines are used without a key and can refuse at any time. Which ones are on is set in `loader/searxng/settings.yml`.

## Long conversations

The model can hold 4,096 tokens. Instead of dropping old messages, the harness asks the model to summarize them and continues from the summary. The latest exchange stays word for word unless it is very long. A summary can lose details, so repeat anything that must be exact.

`/context` shows how full the conversation is and what the summary says. `/compact` condenses it now.

## Options

| Option | Effect |
|---|---|
| `--draft 0` / `--draft 4` | Turns drafting off / drafts fewer tokens |
| `--greedy` | Always picks the most likely token |
| `--temp 0.7` | Less random replies (default 1.0) |
| `--max-new 2000` | Longer replies (default 1,024 tokens) |
| `--system "..."` | Your own system prompt |
| `--no-tools` | Plain chat; nothing goes online |

## Checks

| Script | Checks |
|---|---|
| `loader/bench.py` | Speed |
| `loader/needle.py` | Finding facts in long prompts |
| `loader/test_chat.py` | Tool use, plain questions, up-to-date answers and summaries |
