#!/usr/bin/env python3
"""Always-on voice assistant:  wake.py [wake.json]

Listens for "Hey Dysk" on the CPU only. Nothing is recorded, stored or sent until the wake phrase is heard. Then the question is
recorded until you stop talking, and goes through the web app like a typed message, so it shows up there; the answer is also spoken."""
import fcntl, http.client, io, json, os, queue, re, signal, subprocess, sys, threading, time, urllib.error, urllib.request, uuid, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np, sherpa_onnx as so
HERE = os.path.dirname(os.path.abspath(__file__)); RATE = 16000
CFG = {"server": "http://127.0.0.1:8010/v1", "webui": "http://127.0.0.1:3000", "api_key": "", "model": "gemma-4-12b", "record": "arecord -q -D default -f S16_LE -r 16000 -c 1 -t raw", "play": "aplay -q -D default -f S16_LE -c 1 -t raw -r {rate} --buffer-time=200000 --period-time=50000",
       "port": 8011, "origins": ["http://localhost:3000", "http://127.0.0.1:3000"], "wake": "models/wake", "vad": "models/asr/silero_vad.onnx", "silence": 1.0, "wait_for_speech": 5.0, "longest": 20.0, "same_chat_minutes": 10, "volume": 1.0,
       "style": "You are a helpful assistant. Do not use hyperlinks, formatting or special characters in your response.",
       "max_tokens": 500, "speaker_min": 0, "lights": ""}      # max_tokens: a hard stop for spoken answers. speaker_min: see Volume. lights: state file of the LED matrix app.
args = [a for a in sys.argv[1:] if not a.startswith("--")]; f = args[0] if args else os.path.join(HERE, "wake.json")
if os.path.exists(f): CFG.update(json.load(open(f)))
path = lambda p: os.path.normpath(os.path.join(HERE, p)); log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
# how speech to text may write the wake phrase
PHRASE = re.compile(r"^\W*(?:(?:hey|hay|hi|he|eh)\b\W*)?(?:dys?k|disk|disc|desk|dusk|disco|this k|dis|dyes|dice|days?k)\b[\s,.!?:;-]*|^\W*(?:hey|hay)\b[\s,.!?:;-]*", re.I)
NAMED = re.compile(r"^.{0,40}?\b(?:hey|hay|hi)\b\W*(?:dys?k|disks?|discs?|desk|dusk|dyes|dice|diss?|dess?|this)\b[\s,.!?:;-]*|^\W*h(?:ay|ei|ey)\s?d[ei]s[sk]?\b[\s,.!?:;-]*", re.I | re.S)      # also drops words said just before it
STOP = re.compile(r"\W*(?:please\W+)?(?:stop(?: it| talking| now)?|be quiet|quiet|cancel(?: that)?|never\s?mind|shut up)(?:\W+please)?\W*", re.I)
REST = re.compile(r"^\W*(?:d[iyeu]|i)?s[ck]s?\b[\s,.!?:;-]+(?=\w)", re.I)      # the end of the phrase, when only that was recorded
UNSURE = re.compile(r"\b(?:(?:hey|hay|hi|eh|ay|hate|haiti)\W*(?:d[iaeuy]+s(?:k|c|ks|cs|t|s)?|t[iaeu]+sks?|dyes|dice|disne\w*|dex|death|dance)|pay\W*(?:d[iaeu]s[kc]s?|t[iaeu]sk))\b[\s,.!?:;-]*|^\W*(?:h[aei]y?|p[ae]y?)\s?d[ieau]s[sck]?\b[\s,.!?:;-]*", re.I)      # what speech to text may make of an unclear "Hey Dysk"
def without_phrase(t):
    u = (NAMED.sub("", t, count=1) if NAMED.match(t) else UNSURE.sub("", t, count=1) if UNSURE.match(t) else PHRASE.sub("", t, count=1)).strip(); return u if u != t.strip() else t.strip()
def without_rest(t): u = without_phrase(t); return REST.sub("", u, count=1) if u == t.strip() else u

class Lights:
    """tells the LED matrix app (lights/) what is going on, through a small file that is renewed every 15 s; an old file means the assistant is gone"""
    def __init__(s): s.last = None
    def put(s, name):
        if not CFG["lights"]: return
        f = os.path.expanduser(CFG["lights"])
        try:
            if name != s.last:
                with open(f + ".new", "w") as o: o.write(name)
                os.replace(f + ".new", f); s.last = name
            else: os.utime(f)
        except OSError as e: log("lights:", repr(e))
    def show(s, old, v):
        if v["state"] != "idle": return s.put(v["state"])
        m = v["message"]; s.put("failed" if "wrong" in m else "not_heard" if "did not" in m else "done" if old == "speaking" and not m else "ready")
    def run(s):
        while True: time.sleep(15); s.put(s.last)
LIGHTS = Lights()
class State:
    """what the web page shows; changes are pushed to it"""
    def __init__(s): s.c, s.v, s.n = threading.Condition(), {"state": "idle", "heard": "", "chat": "", "message": ""}, 0
    def set(s, **k):
        with s.c: old = s.v["state"]; s.v.update(k); s.n += 1; s.c.notify_all(); ("state" in k) and LIGHTS.show(old, s.v)
        log(" ".join(f"{a}={b!r}" for a, b in k.items()))
STATE = State()
class Page(BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_POST(s):                 # a click on the "Speaking" label in the web page
        o = s.headers.get("Origin"); ok = s.path == "/stop" and o in CFG["origins"]
        if ok: SPEAKER.stop(); STATE.set(state="idle", message="")
        s.send_response(204 if ok else 403); ok and s.send_header("Access-Control-Allow-Origin", o); s.end_headers()
    def do_GET(s):
        o = s.headers.get("Origin")
        if s.path != "/events" or (o and o not in CFG["origins"]): s.send_error(404 if s.path != "/events" else 403); return
        s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache"); o and s.send_header("Access-Control-Allow-Origin", o); s.end_headers(); n = -1
        try:
            while True:
                with STATE.c:
                    if STATE.n == n: STATE.c.wait(15)
                    new, n, v = STATE.n != n, STATE.n, dict(STATE.v)
                s.wfile.write(f"data: {json.dumps(v)}\n\n".encode() if new else b": still here\n\n"); s.wfile.flush()
        except OSError: pass

def call(url, body=None, key="", kind="application/json", timeout=120):
    h = {"Content-Type": kind}; key and h.__setitem__("Authorization", "Bearer " + key)
    return urllib.request.urlopen(urllib.request.Request(url, body if isinstance(body, bytes) or body is None else json.dumps(body).encode(), h), timeout=timeout)

class Speaker:
    """One playback stream that stays open and carries silence between sounds. Opening it before the microphone matters: with both
    on one USB hub, a speaker opened while the microphone is running can go silent after a second or two."""
    R = 44100; N = R // 20
    def __init__(s): s.p, s.c, s.buf, s.turn, s.quit = None, threading.Condition(), np.zeros(0, np.float32), 0, False
    def open(s):
        s.close(); s.quit = False; s.p = subprocess.Popen(CFG["play"].format(rate=s.R).split(), stdin=subprocess.PIPE); fcntl.fcntl(s.p.stdin, 1031, 4096); threading.Thread(target=s._run, args=(s.p,), daemon=True).start()
    def _run(s, p):
        try:
            while not s.quit and p is s.p:
                with s.c: x, s.buf = s.buf[:s.N], s.buf[s.N:]; s.c.notify_all()
                x = np.pad(x, (0, s.N - len(x))); p.stdin.write((np.clip(x * CFG["volume"], -1, 1) * 32767).astype(np.int16).tobytes()); p.stdin.flush()
        except (OSError, ValueError):
            if not s.quit and p is s.p: log("the speaker stopped; opening it again"); time.sleep(1); s.open()
    def close(s):
        s.quit = True
        if s.p and s.p.poll() is None: s.p.terminate(); s.p.wait()
    def play(s, pcm, rate, turn, wait=True):
        """returns when it has been played, or when something else took over"""
        if rate != s.R: n = int(len(pcm) * s.R / rate); pcm = np.interp(np.arange(n) * rate / s.R, np.arange(len(pcm)), pcm)
        with s.c:
            if turn != s.turn: return
            s.buf = np.concatenate([s.buf, pcm.astype(np.float32)])
            while wait and turn == s.turn and len(s.buf): s.c.wait(0.5)
    def stop(s):
        with s.c: s.turn += 1; s.buf = np.zeros(0, np.float32); s.c.notify_all(); return s.turn
    def tone(s, *hz):
        t = np.arange(int(0.09 * s.R)) / s.R; s.play(np.concatenate([np.sin(2 * np.pi * h * t) * np.hanning(len(t)) * 0.25 for h in hz]), s.R, s.turn, wait=False)
class Volume:
    """Something (on the board: the login screen) can turn the speakers down to almost nothing. Below speaker_min (0 to 1; 0 = off) the last audible
    level of that output is put back. Which output is used is up to the operating system; levels are remembered for each one separately."""
    F = os.path.join(HERE, "logs", "volumes.json")
    def __init__(s): s.now = threading.Event(); s.gave_up = None
    def level(s):
        m = re.search(r"([\d.]+)(.*MUTED)?", subprocess.run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True, timeout=5).stdout); return float(m[1]) if m and not m[2] else None
    def check(s):
        n = re.search(r'node\.name = "(.*?)"', subprocess.run(["wpctl", "inspect", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True, timeout=5).stdout); v = s.level()
        if not n or v is None: return
        n = n[1]; d = json.load(open(s.F)) if os.path.exists(s.F) else {}; old = d.get(n, 0)
        if v >= CFG["speaker_min"]:
            s.gave_up = None
            if v != old: d[n] = v; json.dump(d, open(s.F, "w"), indent=1)
        elif old >= CFG["speaker_min"] and s.gave_up != (n, v):
            subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", str(old)], timeout=5); time.sleep(0.3); w = s.level()
            if w is not None and w >= CFG["speaker_min"]: log(f"the speakers had been turned down to {v}; back to {old}")
            else: s.gave_up = (n, v); log(f"this output stays at {v}")
    def run(s):
        while True:
            try: s.check()
            except Exception as e: log("volume check failed:", repr(e))
            s.now.wait(15); s.now.clear()
VOLUME = Volume()
SPEAKER = Speaker()

class Conversation:
    """one chat in the web app, continued while you keep talking"""
    def __init__(s): s.chat, s.pairs, s.last_id, s.at, s.key = None, [], None, 0, CFG["api_key"]
    def token(s):
        if not s.key: s.key = json.load(call(CFG["webui"] + "/api/v1/auths/signin", {"email": "", "password": ""}))["token"]      # only works while the web app has no accounts
        return s.key
    def send(s, text):
        """-> id of the reply, which the web app is now showing"""
        if s.chat and time.time() - s.at > CFG["same_chat_minutes"] * 60: s.chat, s.pairs, s.last_id = None, [], None
        u, a = str(uuid.uuid4()), str(uuid.uuid4()); m = [{"role": "system", "content": CFG["style"]}] + [x for p in s.pairs for x in ({"role": "user", "content": p[0]}, {"role": "assistant", "content": p[1]})] + [{"role": "user", "content": text}]
        b = {"model": CFG["model"], "messages": m, "stream": True, "max_tokens": CFG["max_tokens"], "session_id": "voice-" + a, "id": a, "parent_id": s.last_id, "user_message": {"id": u, "parentId": s.last_id, "childrenIds": [a], "role": "user", "content": text, "timestamp": int(time.time()), "models": [CFG["model"]]}}
        if s.chat: b["chat_id"] = s.chat
        try: r = json.load(call(CFG["webui"] + "/api/chat/completions", b, s.token()))
        except urllib.error.HTTPError as e:
            if e.code != 401 or CFG["api_key"]: raise
            s.key = ""; r = json.load(call(CFG["webui"] + "/api/chat/completions", b, s.token()))      # the sign-in had expired
        if new := not s.chat:
            s.chat = r.get("chat_id") or s.find(u)
            try: call(f"{CFG['webui']}/api/v1/chats/{s.chat}", {"chat": {"title": "🎙 " + text[:60]}}, s.key).read()
            except OSError as e: log("could not name the chat:", e)
        s.last_id, s.at = a, time.time(); return a
    def find(s, u): return json.load(call(CFG["webui"] + "/api/v1/chats/?page=1", key=s.key))[0]["id"]
    def done(s, text, answer): s.pairs.append((text, answer)); s.at = time.time()
CHAT = Conversation()

def sentences(parts):
    """cuts streamed text into pieces worth speaking"""
    b = ""; first = True
    for t in parts:
        b += t
        if first and (m := re.search(r"^.{24,}?[,;:।.!?](?=\s+\S)", b, re.S)): first = False; yield m[0].strip(); b = b[m.end():].lstrip()      # start speaking early
        while m := re.search(r"(?<=[.!?।])\s+(?=\S)|\n+", b):
            if m.start() < 12 and "\n" not in m[0]: 
                m2 = re.search(r"(?<=[.!?।])\s+(?=\S)|\n+", b[m.end():])
                if not m2: break
                cut = m.end() + m2.end()
            else: cut = m.end()
            x, b = b[:cut].strip(), b[cut:]
            if x: yield x
    if b.strip(): yield b.strip()
def follow(i):
    r = call(f"{CFG['server']}/replies/{i}", timeout=180); d = __import__("codecs").getincrementaldecoder("utf-8")()
    while c := r.read1(4096): yield d.decode(c)
def speak(text, turn):
    try: b = call(CFG["server"] + "/audio/speech", {"input": text, "response_format": "wav"}).read()
    except urllib.error.HTTPError as e: log("cannot speak this:", e.read().decode()[:120]); return None
    with wave.open(io.BytesIO(b)) as w: return np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768, w.getframerate()

SAID = []      # what the last answer said aloud
def own_voice(text):
    """after an interruption: did the microphone only catch our own answer?"""
    w = re.findall(r"\w+", text.lower()); own = set(re.findall(r"\w+", " ".join(SAID).lower())); return len(w) > 0 and sum(x in own for x in w) >= 0.75 * len(w)
def transcribe(pcm, skip=0.0):
    b = io.BytesIO(); w = wave.open(b, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes()); w.close(); x = uuid.uuid4().hex
    return json.load(call(CFG["server"] + "/audio/transcriptions", f'--{x}\r\nContent-Disposition: form-data; name="file"; filename="q.wav"\r\n\r\n'.encode() + b.getvalue() + f'\r\n--{x}\r\nContent-Disposition: form-data; name="skip"\r\n\r\n{skip:.2f}\r\n--{x}--\r\n'.encode(), kind=f"multipart/form-data; boundary={x}"))["text"]
def answer(pcm, turn, cut=False, skip=0.0):
    """question audio -> web app -> spoken answer. A newer turn makes this one fall silent, the text still arrives in the app."""
    t0 = time.time(); ours = lambda: SPEAKER.turn == turn
    try:
        t = transcribe(pcm, skip); text = (without_rest if cut else without_phrase)(t)
        if not re.search(r"\w", text): SPEAKER.tone(440, 330); ours() and STATE.set(state="idle", heard="", message="I did not catch that"); return
        if STOP.fullmatch(text) or cut and re.match(r"\W*stop\b", text, re.I) and len(text.split()) <= 3 or cut and own_voice(text): ours() and STATE.set(state="idle", heard="", message="Stopped"); return      # the reply already fell silent at "Hey Dysk"
        STATE.set(state="thinking", heard=text, message=""); SAID.clear(); i = CHAT.send(text); STATE.set(chat=CHAT.chat); q = queue.Queue(); full = []
        def talk():
            first = True
            while (a := q.get()) is not None:
                if ours():
                    if first: STATE.set(state="speaking"); log(f"first words {time.time() - t0:.1f}s after you stopped talking"); first = False
                    SPEAKER.play(*a, turn)
        th = threading.Thread(target=talk, daemon=True); th.start()
        def parts():
            for t in follow(i): full.append(t); yield t
        for s in sentences(parts()):
            if ours() and (a := speak(s, turn)): SAID.append(s); q.put(a)
        if ours() and not SAID and re.search(r"\w", "".join(full)) and (a := speak("The answer is on the screen.", turn)): q.put(a)      # no voice for this language
        q.put(None); CHAT.done(text, "".join(full)); th.join()
        if ours(): STATE.set(state="idle")
    except Exception as e:
        CHAT.key = CFG["api_key"]; CHAT.chat = None; CHAT.pairs = []; CHAT.last_id = None; log("failed:", repr(e))
        if ours(): SPEAKER.tone(330, 220); STATE.set(state="idle", message="Something went wrong; see the listener's log")

class Ears:
    """finds the wake phrase, then the end of the question. feed() takes any amount of audio.
    A second search (keywords_unsure.txt) also accepts unclear or differently pronounced phrases; those count only when speech to text agrees: ask(audio, reply) calls reply(True or False).
    A phrase said fast is heard as something like "hey-r-this" (keywords_short.txt). That counts only when it stands alone: 0.2 to 0.8 s of sound with quiet before and after"""
    def __init__(s, on_wake, on_question, on_nothing, ask=None):
        p = lambda n: os.path.join(path(CFG["wake"]), n); s.cb = on_wake, on_question, on_nothing
        search = lambda f: so.KeywordSpotter(tokens=p("tokens.txt"), encoder=p("encoder.onnx"), decoder=p("decoder.onnx"), joiner=p("joiner.onnx"), keywords_file=p(f), num_threads=1)
        s.k = search("keywords.txt"); s.u = search("keywords_unsure.txt") if ask else None; s.ask = ask; s.us = [s.u.create_stream() for _ in range(3)] if ask else []; s.doubt = None
        s.short = search("keywords_short.txt") if os.path.exists(p("keywords_short.txt")) else None; s.levels = []
        # the spotter restarts its search after 1.5 s without speech and misses a phrase spoken at that moment. So three searches run, restarted by us at different times
        s.busy = lambda: False; s.cut = False; s.ks = [s.k.create_stream() for _ in range(3)]; s.n = 0; s.since = 9.0
        c = so.VadModelConfig(); c.silero_vad.model = path(CFG["vad"]); c.silero_vad.threshold = 0.5; c.silero_vad.min_silence_duration = 0.25; c.silero_vad.min_speech_duration = 0.1; c.sample_rate = RATE; c.num_threads = 1
        s.v = so.VoiceActivityDetector(c, buffer_size_in_seconds=60); s.old = []; s.rec = None; s.dc = 0.0
    def _search(s, k, streams, x, t):
        H = RATE // 2; found = False
        for i, q in enumerate(streams):
            q.accept_waveform(RATE, x)
            while k.is_ready(q):
                k.decode_stream(q)
                if k.get_result(q): k.reset_stream(q); found = True      # all can find the same phrase
            if s.n // H != t // H and s.n // H % 3 == i: k.reset_stream(q)
        return found
    def _alone(s, x):
        """did a fast "Hey Dysk" on its own just end?"""
        v = 10 * np.log10(float((x ** 2).mean()) + 1e-9); s.levels = [*s.levels[-49:], v]; L = s.levels
        if len(L) < 20 or s.rec is not None or s.doubt or s.since < 1.0 or s.busy(): return False
        on = [a > np.percentile(L, 30) + 5 for a in L[-16:]]
        if any(on[-3:]) or not on[-4]: return False      # 0.3 s of quiet, right after sound
        n = next((i for i in range(4, 16) if not any(on[-i - 3:-i + 1] if i > 1 else on)), 16) - 3
        if not 2 <= n <= 8 or any(on[max(0, 16 - n - 6):16 - n - 3]): return False
        a = np.concatenate([*s.old[-(n + 5):], x])
        for shift in (8000, 10700, 13300):
            q = s.short.create_stream(); q.accept_waveform(RATE, np.concatenate([np.random.default_rng(1).normal(0, 10 ** (min(L) / 20), shift), a, np.zeros(8000)]).astype(np.float32))
            while s.short.is_ready(q):
                s.short.decode_stream(q)
                if s.short.get_result(q): return True
        return False
    def _unsure(s, x, t):
        """-> blocks heard since an unclear phrase that speech to text has just confirmed, otherwise None"""
        if s._search(s.u, s.us, x, t) and not s.doubt and s.rec is None and s.since > 1.0: s.doubt = {"n": 0, "ok": None}
        elif d := s.doubt:
            d["n"] += 1
            if d["n"] == 3: s.ask(np.concatenate([*s.old[-22:], x]), lambda ok: d.update(ok=ok))      # with 0.3 s after it
            if d["ok"] is False or d["n"] > 30: s.doubt = None
            elif d["ok"]: s.doubt = None; return d["n"]
    def feed(s, x):
        s.dc = 0.95 * s.dc + 0.05 * float(x.mean()); x = (x - s.dc).astype(np.float32)
        s.since += len(x) / RATE; t, s.n = s.n, s.n + len(x); late = 0
        woke = s._search(s.k, s.ks, x, t) and s.since > 1.0
        if s.u: late = s._unsure(x, t) or 0
        if woke: late = 0; s.doubt = None
        alone = bool(s.short) and s._alone(x) and not (woke or late)
        if woke or late or alone:
            s.since = 0.0; s.cut = s.busy(); before = [*s.old, x]; before, after = (before[:-late], before[-late:]) if late else (before, [])
            s.rec = before[-(3 if alone else 7 if s.cut else 13):]; s.skip = sum(map(len, s.rec)) / RATE      # while a reply is playing, less of it may get into the recording
            s.t = s.quiet = s.spoke = 0.0; s.v.reset(); s.old = [*s.old[-40:], x]; s.cb[0]()      # 3: without the phrase
            for y in after: s._record(y)
            return
        s.old = [*s.old[-40:], x]
        if s.rec is not None: s._record(x)
    def _record(s, x):
        if s.rec is None: return
        d = len(x) / RATE; s.rec.append(x); s.t += d; s.v.accept_waveform(x)
        while not s.v.empty(): s.v.pop()
        if s.v.is_speech_detected(): s.spoke += d if s.t > 0.5 else 0; s.quiet = 0.0      # the first half second can still be the wake phrase
        else: s.quiet += d
        if s.spoke >= 0.2 and s.quiet >= CFG["silence"] or s.t >= CFG["longest"] and s.spoke: a = np.concatenate(s.rec); s.rec = None; s.cb[1](a)
        elif not s.spoke >= 0.2 and s.t >= CFG["wait_for_speech"]: s.rec = None; s.cb[2]()

def main():
    def bye(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, bye); mic = None
    def wake(): VOLUME.now.set(); SPEAKER.stop(); STATE.set(state="listening", heard="", message=""); SPEAKER.tone(660, 880)
    def question(a): turn = SPEAKER.stop(); STATE.set(state="thinking"); threading.Thread(target=answer, args=(a, turn, ears.cut, ears.skip), daemon=True).start()
    def nothing(): SPEAKER.tone(440, 330); STATE.set(state="idle", message="I did not hear a question")
    def ask(pcm, reply):
        def run():
            try: ok = bool(UNSURE.search(transcribe(pcm)))
            except Exception as e: ok = False; log("could not check an unclear phrase:", repr(e))
            if ok: log("unclear phrase confirmed")
            reply(ok)
        threading.Thread(target=run, daemon=True).start()
    web = ThreadingHTTPServer(("127.0.0.1", CFG["port"]), Page); web.daemon_threads = True; threading.Thread(target=web.serve_forever, daemon=True).start(); ears = Ears(wake, question, nothing, ask); CFG["lights"] and threading.Thread(target=LIGHTS.run, daemon=True).start(); CFG["speaker_min"] and threading.Thread(target=VOLUME.run, daemon=True).start(); ears.busy = lambda: len(SPEAKER.buf) > 0
    try:
        while True:
            SPEAKER.open(); time.sleep(1); mic = subprocess.Popen(CFG["record"].split(), stdout=subprocess.PIPE); LIGHTS.put("ready"); log('listening for "Hey Dysk"')
            while len(b := mic.stdout.read(RATE // 10 * 2)) == RATE // 10 * 2: ears.feed(np.frombuffer(b, np.int16) / 32768)
            mic.wait(); LIGHTS.put("off"); log("the microphone stopped; trying again in 3 seconds"); time.sleep(3)
    except KeyboardInterrupt: log("stopping")
    finally: LIGHTS.put("off"); mic and mic.terminate(); SPEAKER.close()
if __name__ == "__main__": main()
