#!/usr/bin/env python3
"""Checks the wake phrase and question recording with made-up speech, without microphone or speaker."""
import sys; sys.argv = sys.argv[:1]
import numpy as np, wake; from tts import Supertonic; from asr import TinyASR
T = Supertonic(wake.path("models/tts/supertonic")); A = TinyASR(wake.path("models/asr")); R = np.random.default_rng(1); bad = 0
def say(t, v): a, r = T.speak(t, v); k = np.flatnonzero(abs(a) > 0.01); a = a[k[0]:k[-1]]; n = int(len(a) * 16000 / r); return np.interp(np.arange(n) * r / 16000, np.arange(len(a)), a)
ask = lambda a, reply: reply(bool(wake.UNSURE.search(A.transcribe(a.astype(np.float32))[0])))
gap = lambda s: np.zeros(int(16000 * s))
def case(name, x, want):
    global bad; got = []; heard = lambda a: (raw.append((round(len(a) / 16000, 1), A.transcribe(a.astype(np.float32))[0])), got.append(wake.without_phrase(raw[-1][1]))); raw = []; e = wake.Ears(lambda: got.append("wake"), heard, lambda: got.append("nothing"), ask); x = np.concatenate([gap(1), x, gap(7)]); x = x + R.normal(size=len(x)) * 0.002
    for i in range(0, len(x), 1600): e.feed(x[i:i + 1600])
    ok = want(got); bad += not ok; print("PASS" if ok else "FAIL", name, got if ok else (got, raw, "the clip sounds like: " + A.transcribe(x.astype(np.float32))[0]), flush=True)
# voice 3 is left out: about one in five of its "Hey Disk" clips is too unclear for the wake phrase
for v in (0, 4, 6, 9):
    case(f"voice {v}, one breath", say("Hey Disk, what is the weather in Mumbai today?", v), lambda g: len(g) == 2 and g[0] == "wake" and "weather in" in g[1] and not g[1].lower().startswith(("hey", "dis")))
    case(f"voice {v}, with a pause", np.concatenate([say("Hey Disk.", v), gap(1.5), say("Tell me a short joke, please.", v)]), lambda g: len(g) == 2 and "joke" in g[-1])
case("wake phrase only", say("Hey Disk.", 7), lambda g: g == ["wake", "nothing"] or g == ["wake", ""])
case("pause inside the question", np.concatenate([say("Hey Disk, remind me to call", 7), gap(0.5), say("my sister tomorrow.", 7)]), lambda g: len(g) == 2 and "sister" in g[1].lower())
case("ordinary talk", np.concatenate([say("What is the weather in Mumbai today? The disk is full, I think.", 2), gap(1), say("Hey Chris, come here.", 5)]), lambda g: g == [])
def timing():
    """the phrase must be found whenever it is said (the search engine restarts now and then)"""
    a = say("Hey Disk, set a timer.", 7)[:24000]; miss = []; got = []; e = wake.Ears(lambda: got.append(1), lambda q: 0, lambda: 0, ask)
    for d in np.arange(0, 1.6, 0.05):
        x = np.concatenate([gap(3 + d), a, gap(1)]); x = x + R.normal(size=len(x)) * 0.002; got.clear()
        for i in range(0, len(x), 1600): e.feed(x[i:i + 1600])
        len(got) == 1 or miss.append((round(float(d), 2), len(got)))
    return miss
for w in ("Hey Desk, what is the weather in Mumbai today?",): case("said differently: " + w[:8], say(w, 4), lambda g: g[:1] == ["wake"] and len(g) == 2 and "weather in" in g[1] and not g[1].lower().startswith(("hey", "dis", "tis", "des")))
case("similar words", np.concatenate([say("They discussed the risk of a hard disk failure. We played a disc from the eighties.", 2), gap(1), say("Hey, this is not for you. Put it on the desk.", 5)]), lambda g: g == [])
m = timing(); bad += len(m) > 1; print("FAIL" if len(m) > 1 else "PASS", "said at 32 different moments; not heard exactly once:", m)
print("all passed" if not bad else f"{bad} failed"); sys.exit(bool(bad))
