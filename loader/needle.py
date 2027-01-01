#!/usr/bin/env python3
"""Can the model find a fact placed early in prompts of growing length?  needle.py [logs per prompt ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gemma_chat import Gemma, MODEL, ENGINE
X = os.environ.get("ENGINE_ARGS", "").split(); g = Gemma(MODEL, ENGINE, X); ok = c = 0
for n in map(int, sys.argv[1:] or ["5", "12", "25", "36", "60", "120"]):
    for w, q in ((3, "What is the secret door code? Reply with the number only."), (n - 2, "What is the secret door code? Reply with the number only."), (-1, f"How many crates of tea arrived on day {n-1}? Reply with the number only.")):
        code = 1000 + (n * 7919 + w * 104729) % 9000; f = lambda i: f"The warehouse log for day {i} lists {i*7%50+3} crates of tea, {i*11%40+5} crates of rice and no incidents. "
        t = "".join(g.ask("".join(f"The secret door code is {code}. " if i == w else f(i) for i in range(n)) + "\n" + q, max_new=24, temp=0)); want = str(code if w >= 0 else (n - 1) * 7 % 50 + 3); p = want in t; ok += p; c += 1
        print(f"{g.stats['prompt_tokens']:5d} tok, {'early' if w == 3 else 'late' if w > 0 else 'last-line'} fact: {'PASS' if p else 'FAIL'} want {want} got {t.strip()[:60]!r}", flush=True); g.reset()
print(f"{ok}/{c} found"); g.close()
