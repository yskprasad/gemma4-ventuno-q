# The engine

`loader/engine.cpp` is a single C++ file that becomes `gemma-npu`. It reads token numbers on standard input and writes token numbers on standard output. It knows nothing about text, chats or tools.

Qualcomm's own LLM runtime (Genie) was not used, because it was not set up for this model's draft method.

## What it does

**Splits the model over five processes.** One NPU process can map about 2 GB. Each group in `loader.cfg` runs as its own Linux process with its own NPU session and stays under 1.7 GB.

**Copies nothing between them.** All tensors live in ten shared DMA buffers. One part writes its output where the next part reads its input, and the draft model reads the big model's KV cache in place. There are only ten because the NPU driver refuses file handles of 1,024 and above, which one buffer per tensor would exceed.

**Drafts and checks.** Each step proposes seven tokens, checks them together, and keeps the accepted ones. Rejected drafts are never written to the cache, so nothing has to be undone.

**Reads prompts in blocks** of 128 tokens.

**Samples on the CPU** with temperature, top-k and top-p.

**Shuts down cleanly.** If one process fails, the others stop too. Killing it hard (`kill -9`) can leave NPU memory locked until a restart, which is why every script here asks it to stop and waits.

## Protocol

```
gen <max_new> <temp> <top_k> <top_p> <seed> <token ids...>
reset
quit
```

Replies arrive as `tok <ids...>` lines, then `done {json}` with timings.

## Use it from Python

```python
import sys; sys.path.insert(0, "loader")
from gemma_chat import Gemma, MODEL, ENGINE
g = Gemma(MODEL, ENGINE)
print("".join(g.ask("Name three rivers in Italy.", max_new=60, temp=0)))
print(g.stats); g.close()
```

## Build it

The installer downloads a ready-made binary for Ubuntu 24.04 on 64-bit ARM. To build it yourself you need `g++` and the QAIRT SDK headers:

```bash
QNN_SDK_ROOT=/path/to/qairt/2.53.0.261127 bash loader/build.sh
```

## If it does not start

| Message | What to do |
|---|---|
| `cannot open /dev/dma_heap/system`, or a permission error | Your user needs access to `/dev/dma_heap/system` and `/dev/fastrpc-cdsp`. On the Ventuno Q, the default `arduino` user has it |
| `Failed to create transport ... 4000` | `libcdsprpc.so` was not found: `ln -s /usr/lib/aarch64-linux-gnu/libcdsprpc.so.1 model/lib/libcdsprpc.so` |
| `contextCreateFromBinary failed` | Another program is probably using the NPU. Close it, or restart the board after a hard kill |
| `GLIBC_... not found` | The board is older than Ubuntu 24.04. Build the engine on it |
