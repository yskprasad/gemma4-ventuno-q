# The model and how it was converted

## What it is

[Gemma 4 12B Instruct](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized) is a decoder-only transformer: 48 layers, 3,840 numbers per token, and a vocabulary of 262,144 tokens. Given the text so far, it gives a score to every possible next token.

Every sixth layer (8 in total) looks at the whole conversation. The other 40 look back 1,024 tokens. This keeps memory small while still letting information travel the full length.

The original model also understands pictures and sound. Only the text part is used here.

## From Google's weights to the NPU

```mermaid
flowchart LR
    hf["Google's QAT weights"] --> split["Rewrite as 17 parts<br/>fixed shapes, one<br/>convolution per head"]
    split --> cal["Measure value ranges<br/>on real text"]
    cal --> q["4-bit weights<br/>16-bit activations<br/>8-bit KV cache"]
    q --> bin["Compile for<br/>Hexagon v75"]
```

**1. Rewrite the network.** An NPU runs a fixed graph, not general code. Each attention head becomes its own 1×1 convolution, every tensor gets a fixed shape, and rotary position values are passed in as inputs. The KV cache is also an input and an output, so the engine controls it.

**2. Split it.** 16 parts hold three layers each, and part 17 is the output layer. One NPU process can address about 2 GB, so the model cannot be loaded as a single piece.

**3. Three graphs per part.** Each part is compiled for 128 tokens at once (reading prompts), 8 (checking drafted tokens) and 1. All three share one copy of the weights.

**4. Quantize.** Weights become 4-bit integers in blocks of 32, using Qualcomm's LPBQ format: one scale per output channel, times a small multiplier per block. Google trained for blocks of 32, so the grids nearly line up. Activations use 16 bits, and the KV cache uses 8. Their ranges come from running real text through the network.

**5. Share number formats.** A part's output is the next part's input, in the same memory. Both sides must therefore use exactly the same scale, or values would be silently wrong. The ranges at each boundary are computed once and used on both sides.

**6. Compile** with Qualcomm AI Runtime (QAIRT) 2.53 for this chip.

The embedding table stays on the CPU as a 2 GB memory-mapped file, because only a few rows are needed per step.

## The draft model

Generating one token means running all 48 layers, about a quarter of a second here. Checking eight tokens at once takes about the same time as producing one.

Google's MTP model uses this. It has four small layers and reads the big model's own KV cache. It proposes seven tokens, the big model checks them in one pass, and the engine keeps the matching ones plus one of its own. Each step takes about 75 ms to draft and 245 ms to check.

Only tokens that the big model itself picks are output, so drafting changes speed, not quality.

## How it was checked

| Check | Result |
|---|---|
| Rewritten network against Hugging Face's, at small size | Same output within rounding |
| 4-bit weights and 8-bit cache against the original, two held-out texts, in PyTorch | Perplexity 33.6 against 33.2; same top token 91.8% of the time |
| Draft model on Qualcomm's simulator | Same top token in 6 of 6 cases |
| Part 2 on the simulator, with a filled cache | Cosine similarity 0.997 or better |
| All 18 compiled files | Right chip, all graphs present, number formats match between parts |
| On the board: finding a fact in prompts up to about 3,300 tokens | 15 of 15 |

These show that the conversion is faithful. They do not measure how good the model's answers are, and no standard benchmark has been run.
