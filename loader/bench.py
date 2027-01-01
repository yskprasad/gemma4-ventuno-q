#!/usr/bin/env python3
"""Measures speed on the board:  bench.py [draft tokens, default 7] [new tokens per prompt, default 100]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemma_chat import Gemma, MODEL, ENGINE
K = sys.argv[1] if len(sys.argv) > 1 else "7"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
P = [("Question", "Explain why the sky is blue in one paragraph."), ("Korean", "한국의 수도와 대표적인 궁궐을 소개해줘."), ("Python", "Write a Python function that returns the n-th Fibonacci number using dynamic programming, with a docstring."),
     ("Maths", "A train travels 180 km in 2.5 hours. How far does it go in 4 hours at the same speed? Show each step."), ("JSON", "Return a JSON array of 5 planets with fields name, diameter_km and moons."), ("Story", "Write a short story about a lighthouse keeper who finds a robot.")]
LONG = "".join(f"The warehouse log for day {i} lists {i*7%50+3} crates of tea, {i*11%40+5} crates of rice and no incidents. " if i != 5 else "The secret door code is 7394. " for i in range(60)) + "\nWhat is the secret door code?"
g = Gemma(MODEL, ENGINE, ["--draft", K]); T = M = 0
for n, q in ([("Long prompt", LONG)] + P if len(sys.argv) > 3 else P + [("Long prompt", LONG)]):
    t = "".join(g.ask(q, max_new=N, temp=0)); r = g.stats; g.reset(); open(f"/tmp/gemma_bench_k{K}.txt", "a").write(f"### {n}\n{t}\n")
    print(f"{n:11s} prompt {r['prompt_tokens']:4d} tok {r['prefill_tps']:6.1f}/s | reply {r['new_tokens']:3d} tok {r['decode_tps']:5.2f}/s | {r['tokens_per_step']:.2f} tok/step, draft {r['draft_ms_per_step']:.0f} ms + check {r['verify_ms_per_step']:.0f} ms | {t[-70:]!r}", flush=True)
    if n != "Long prompt": T += r["new_tokens"] - 1; M += r["decode_ms"]
print(f"AVERAGE reply speed with --draft {K}: {T * 1000 / M:.2f} tokens/s"); g.close()
