#!/usr/bin/env python3
"""OpenAI-style server for Gemma on the NPU, with speech in (TinyASR) and out (Supertonic).   server.py [config.json]

Uses gemma_chat.py, tools.py and the gemma-npu engine exactly as the command-line chat does. One conversation is loaded
at a time: a request that continues it goes straight on, any other one is first read back in from its history."""
import datetime, email.parser, email.policy, json, os, re, signal, sys, threading, time, traceback, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {"host": "127.0.0.1", "port": 8010, "model": "../model", "chat_code": "../loader", "engine": None, "engine_args": [], "env": {}, "name": "gemma-4-12b", "temp": 0.7, "max_new": 1024,
       "languages": ["en"], "asr": "models/asr", "tts": "models/tts/supertonic", "voice": 3, "speech_steps": 5, "threads": 4, "use_tools": True, "tools": {}}
path = lambda p: os.path.normpath(os.path.join(HERE, p))
CFG.update(json.load(open(sys.argv[1] if len(sys.argv) > 1 else path("config.json")))); os.environ.update({k: str(v) for k, v in CFG["env"].items()})
MODEL = path(CFG["model"]); sys.path.insert(0, path(CFG["chat_code"]) if CFG["chat_code"] else MODEL)
import gemma_chat as gc, tools                                    # noqa: E402  the unchanged command-line chat
from asr import TinyASR; from tts import Supertonic; import audio  # noqa: E402
tools.SETTINGS.update(CFG["tools"]); log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

class Engine(gc.Gemma):
    """Same engine, but replies are generated in short stretches so that they can be stopped."""
    STRETCH = 48; stop = False; stoppable = True
    def raw(s, text, max_new=1024, temp=1.0, top_k=64, top_p=0.95, seed=0):
        ids = s.tok.encode(text, add_special_tokens=False).ids; s.fresh = False; out, shown, total, s.calls, s.last, hide, call, made = [], "", {}, [], None, False, [], 0
        while True:
            k = min(s.STRETCH, max_new - made)
            s.p.stdin.write(f"gen {k} {temp} {top_k} {top_p} {(seed + made) % 2**32} " + " ".join(map(str, ids)) + "\n"); s.p.stdin.flush(); ids = []
            for line in s.p.stdout:
                if line.startswith("done "): st = json.loads(line[5:]); break
                for t in map(int, line.split()[1:]):
                    s.last = t
                    if t in (gc.CALL, gc.THINK): hide, call = True, []
                    elif t == gc.CALL_END: s.calls.append(gc.parse_call(s.tok.decode(call, skip_special_tokens=False))); hide = False
                    elif t == gc.THINK_END: hide = False
                    elif hide: call.append(t)
                    elif t not in gc.STOP: out.append(t)
                full = s.tok.decode(out, skip_special_tokens=True)
                if not full.endswith("\ufffd") and len(full) > len(shown): yield full[len(shown):]; shown = full
            else: raise SystemExit("engine stopped unexpectedly")
            if not total: total = st
            elif "error" not in st:
                for x in ("new_tokens", "decode_ms", "steps"): total[x] += st[x]
                total["decode_ms"] += st["prefill_ms"]; total["context_used"] = st["context_used"]
            if "error" in st: break
            made += st["new_tokens"]
            if s.last in gc.STOP or made >= max_new or st["new_tokens"] < k or (s.stop and s.stoppable): break
        full = s.tok.decode(out, skip_special_tokens=True)
        if len(full) > len(shown): yield full[len(shown):]
        s.stats, s.ids = total, out

class WebChat(gc.Chat):
    """The command-line conversation, able to take over any conversation from its message history."""
    def __init__(s, *a, **k): s.stash, s.log, s.memo = "", None, {}; super().__init__(*a, **k)
    def start(s, keep=()): s.day = datetime.date.today(); super().start(keep)      # start() writes today's date (and the tools) into the system prompt
    def size(s): return s.g.count(s.pre) if s.pre else s.used
    def condense(s):
        """summarize now, also when the conversation has not been read in yet"""
        if s.pre: s.stash, s.pre = s.pre, ""; s.used = s.g.count(s.stash)
        s.compact()
    def _lead(s):
        if s.stash: p, s.stash = s.stash, ""; return p
        return super()._lead()
    def compact(s):
        s.g.stoppable = False
        try: super().compact()
        finally: s.g.stoppable = True
    def _key(s, pairs): return hash((s.user_system, tuple(pairs)))
    def remember(s, pairs):
        if s.summary: s.memo[s._key(pairs)] = (s.summary, list(s.turns)); [s.memo.pop(next(iter(s.memo))) for _ in range(len(s.memo) - 64)]
    def _cut(s, t, n):
        i = s.g.tok.encode(t, add_special_tokens=False).ids; return t if len(i) <= n else s.g.tok.decode(i[:n]) + " ..."
    def load(s, system, pairs):
        """make `pairs` the current conversation"""
        pairs = [(gc.plain(u).strip(), gc.plain(a).strip()) for u, a in pairs]
        if s.log == pairs and s.user_system == system and s.day == datetime.date.today(): return "continued"
        s.user_system, s.summary, s.log, s.stash, keep, k = system, "", None, "", [], 0
        for k in range(len(pairs), 0, -1):
            if s._key(pairs[:k]) in s.memo: s.summary, keep = s.memo[s._key(pairs[:k])]; break
        else: k = 0
        batch = list(keep)
        for i, t in enumerate(pairs[k:], k):
            t = (s._cut(t[0], 1000), s._cut(t[1], 1000)); s.start(batch + [t])
            if batch and s.g.count(s.pre) > s.SOFT:               # a long history: condense the older part first
                s.start(batch); s.condense(); s.memo[s._key(pairs[:i])] = (s.summary, list(s.turns)); batch = list(s.turns)
            batch.append(t)
        s.start(batch); s.log = pairs; return "loaded"

LOCK = threading.Lock(); CHAT = ASR = TTS = None
def clean(t):
    """what Open WebUI adds to replies (tool notes, thoughts) is not part of the conversation"""
    return re.sub(r"<details\b.*?</details>|<think>.*?</think>", "", t, flags=re.S).strip()
COMMANDS = ("/context", "/compact")
def command(system, pairs, name):
    """typed in the web app instead of a question; answered without the model"""
    c = CHAT; c.load(system, pairs); c.g.stop = False; n = c.size()
    if name == "/compact" and not c.turns: return "There is nothing to compact yet."
    if name == "/compact" and sum(c.g.count(u + a) for u, a in c.turns) < 300: return f"This conversation is still short ({n} of {c.CTX} tokens); compacting it would not save anything."
    if name == "/compact": c.condense(); c.remember(pairs); head = f"Compacted: about {n} tokens down to {c.size()}."
    else: head = f"This conversation uses {n} of {c.CTX} tokens. Older messages are summarized automatically above {c.SOFT}."
    return head + (f"\n\n**Summary of the earlier conversation**\n\n{c.summary}" if c.summary else "\n\nNothing has been summarized yet.")
class Replies:
    """lets the voice assistant speak a reply while the web app is still receiving it"""
    def __init__(s): s.d, s.c = {}, threading.Condition()
    def add(s, i, t="", done=False):
        if not i: return
        with s.c:
            e = s.d.setdefault(i, ["", False]); e[0] += t; e[1] = e[1] or done; s.c.notify_all()
            while len(s.d) > 50: s.d.pop(next(iter(s.d)))
    def follow(s, i, wait=90):
        n, end = 0, time.time() + wait
        while True:
            with s.c:
                while not ((e := s.d.get(i)) and (len(e[0]) > n or e[1])):
                    if time.time() > end: return
                    s.c.wait(1)
                t, done = e[0][n:], e[1]; n = len(e[0])
            if t: end = time.time() + wait; yield t
            if done: return
REPLIES = Replies()
def split(messages):
    system, pairs, user = [], [], None
    for m in messages:
        c, r = m.get("content") or "", m.get("role")
        if isinstance(c, list):
            if any(p.get("type") not in ("text", "input_text") for p in c): raise ValueError("this model setup reads text only, not pictures or files")
            c = "\n".join(p.get("text", "") for p in c)
        if r in ("system", "developer"): system.append(c)
        elif r == "user": user = c if user is None else user + "\n" + c
        elif r == "assistant" and user is not None: pairs.append((user, clean(c))); user = None
        elif r == "assistant" and pairs: pairs[-1] = (pairs[-1][0], (pairs[-1][1] + "\n" + clean(c)).strip())
    if not (user or "").strip(): raise ValueError("the last message must come from the user")
    return "\n".join(system).strip() or None, [p for p in pairs if p[0].strip() not in COMMANDS], user

def reply(body, emit):
    """emit(kind, text) with kind 'text' or 'note'; returns token counts"""
    system, pairs, user = split(body["messages"]); g = CHAT.g; gone = []
    def send(kind, t):
        if gone: return
        try: emit(kind, t)
        except OSError: gone.append(1); g.stop = True; log("stopped by the user")
    with LOCK:
        g.stop = False; t0 = time.time(); CHAT.note = lambda t: send("note", t); num = lambda v, d: d if v is None else v
        CHAT.kw = {"max_new": int(num(body.get("max_completion_tokens"), num(body.get("max_tokens"), CFG["max_new"]))), "temp": float(num(body.get("temperature"), CFG["temp"])), "top_p": float(num(body.get("top_p"), 0.95)), "seed": int(num(body.get("seed"), int.from_bytes(os.urandom(4), "little")))}
        try:
            if user.strip() in COMMANDS: send("text", command(system, pairs, user.strip())); return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            how = CHAT.load(system, pairs); first = None; out = ""
            for t in CHAT.ask(user):
                if t and first is None: first = time.time() - t0
                out += t; send("text", t)
            CHAT.log = None if gone else CHAT.log + [(gc.plain(user).strip(), out.strip())]
        except BaseException: CHAT.log = None; raise
        finally: CHAT.note = lambda t: None
        new = sum(x.get("new_tokens", 0) for x in CHAT.stats); ms = sum(x.get("decode_ms", 0) for x in CHAT.stats)
        log(f"{how}, first words after {first or 0:.1f}s, {new} tokens at {new * 1000 / max(ms, 1):.1f}/s, context {CHAT.used}/{CHAT.CTX}")
        res = {"prompt_tokens": sum(x.get("prompt_tokens", 0) for x in CHAT.stats), "completion_tokens": new}; res["total_tokens"] = sum(res.values())
        if CHAT.log and CHAT.used > CHAT.SOFT: threading.Thread(target=tidy, args=(CHAT.log,)).start()
    return res
def tidy(pairs):
    """condense after the reply has been delivered"""
    with LOCK:
        if CHAT.log is pairs:
            try: b = CHAT.used; CHAT.tidy(); CHAT.remember(pairs); log(f"compacted {b} tokens to {CHAT.g.count(CHAT.pre)}")
            except Exception as e: CHAT.log = None; log("compacting failed:", e)

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def out(s, data, kind="application/json", code=200):
        b = data if isinstance(data, bytes) else json.dumps(data).encode(); s.send_response(code); s.send_header("Content-Type", kind); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
    def fail(s, e, code=400): s.out({"error": {"message": str(e), "type": "invalid_request_error" if code < 500 else "server_error"}}, code=code)
    def parse_request(s):         # only local programs may use this server, not web pages open in a browser
        if not super().parse_request(): return False
        if s.headers.get("Origin") or s.headers.get("Sec-Fetch-Site"): s.close_connection = True; s.fail("browser pages cannot use this address directly", 403); return False
        return True
    def do_GET(s):
        p = s.path.split("?")[0].rstrip("/").removeprefix("/v1")
        if p == "/models": s.out({"object": "list", "data": [{"id": CFG["name"], "object": "model", "created": 0, "owned_by": "local"}]})
        elif p == "/audio/voices": s.out({"voices": [{"id": str(i), "name": f"Voice {i}"} for i in range(TTS.voices)]})
        elif p == "/audio/models": s.out({"models": [{"id": "supertonic-3"}]})
        elif p.startswith("/replies/"):
            s.close_connection = True; s.send_response(200); s.send_header("Content-Type", "text/plain; charset=utf-8"); s.send_header("Connection", "close"); s.end_headers()
            try:
                for t in REPLIES.follow(p[9:]): s.wfile.write(t.encode()); s.wfile.flush()
            except OSError: pass
        elif p == "/health": s.out({"status": "ok", "busy": LOCK.locked()})
        else: s.fail("not found", 404)
    def body(s, limit=30_000_000):
        if "chunked" not in (s.headers.get("Transfer-Encoding") or "").lower():
            n = int(s.headers.get("Content-Length") or 0)
            if not 0 <= n <= limit: raise ValueError("upload too large")
            return s.rfile.read(n)
        o = b""                                   # Open WebUI sends recordings in chunks without a total length
        while n := int(s.rfile.readline(64).split(b";")[0], 16):
            if n < 0 or len(o) + n > limit: raise ValueError("upload too large")
            o += s.rfile.read(n); s.rfile.readline(8)
        while s.rfile.readline(1024).strip(): pass
        return o
    def do_POST(s):
        p = s.path.split("?")[0].rstrip("/").removeprefix("/v1"); s.started = False
        try: data = s.body()
        except ValueError as e: s.close_connection = True; return s.fail(e, 413)
        try:
            f = {"/chat/completions": s.chat, "/audio/transcriptions": s.listen, "/audio/speech": s.speak}.get(p)
            f(data) if f else s.fail("not found", 404)
        except OSError: s.close_connection = True
        except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e: log(p, "failed:", repr(e)); s.close_connection = True; s.started or s.fail(e)
        except SystemExit as e: log(e); s.started or s.fail(e, 500); os.kill(os.getpid(), signal.SIGTERM)
    started = False
    def chat(s, data):
        mid = s.headers.get("X-OpenWebUI-Message-Id")
        try: s.answer(data, mid)
        finally: REPLIES.add(mid, done=True)
    def answer(s, data, mid):
        b = json.loads(data); i, now = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time()); s.started = False
        head = lambda o: {"id": i, "object": o, "created": now, "model": CFG["name"]}
        if not b.get("stream"):
            t = []; u = reply(b, lambda k, x: k == "text" and t.append(x))
            return s.out({**head("chat.completion"), "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(t)}, "finish_reason": "stop"}], "usage": u})
        split(b["messages"])      # mistakes should be reported before the stream starts
        s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache"); s.send_header("Connection", "close"); s.end_headers(); s.started = s.close_connection = True
        def ev(d, fin=None, **x): s.wfile.write(("data: " + json.dumps({**head("chat.completion.chunk"), "choices": [{"index": 0, "delta": d, "finish_reason": fin}], **x}, ensure_ascii=False) + "\n\n").encode()); s.wfile.flush()
        ev({"role": "assistant", "content": ""})
        def emit(k, x):
            if k == "text": REPLIES.add(mid, x)
            if x: ev({"content": x} if k == "text" else {"reasoning_content": x + "\n"})
        try: u = reply(b, emit)
        except (ValueError, RuntimeError) as e: log("reply failed:", e); u = None; ev({"content": f"\n\n[{e}]"}); REPLIES.add(mid, f" Sorry, that did not work: {e}")
        ev({}, "stop", **({"usage": u} if u else {})); s.wfile.write(b"data: [DONE]\n\n")
    def listen(s, data):
        m = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(b"Content-Type: " + s.headers["Content-Type"].encode() + b"\r\n\r\n" + data); f = {x.get_param("name", header="content-disposition"): x.get_payload(decode=True) for x in m.iter_parts()}
        if not f.get("file"): raise ValueError("no audio file")
        try: pcm = audio.decode(f["file"])
        except audio.av.error.FFmpegError as e: raise ValueError(f"cannot read this audio: {e}")
        t = time.time(); text, lang = ASR.transcribe(pcm, (f.get("language") or b"").decode()[:2].lower() or None, max(0.0, float(f.get("skip") or 0))); log(f"heard {len(pcm) / 16000:.1f}s of {lang} in {time.time() - t:.2f}s")
        s.out(text.encode(), "text/plain; charset=utf-8") if f.get("response_format") == b"text" else s.out({"text": text, "language": lang})
    def speak(s, data):
        b = json.loads(data); v = str(b.get("voice", "")); t = time.time(); pcm, rate = TTS.speak(str(b["input"])[:4000], int(v) if v.isdigit() else None, b.get("speed") or 1.0, b.get("language"))
        r = audio.encode(pcm, rate, {"wav": "wav", "pcm": "pcm"}.get(b.get("response_format"), "mp3")); log(f"spoke {len(pcm) / rate:.1f}s in {time.time() - t:.2f}s"); s.out(*r)

def main():
    global CHAT, ASR, TTS
    def bye(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, bye); g = None
    try:
        ASR = TinyASR(path(CFG["asr"]), CFG["languages"], CFG["threads"]); TTS = Supertonic(path(CFG["tts"]), CFG["voice"], CFG["speech_steps"], CFG["threads"]); log("speech models ready")
        web = ThreadingHTTPServer((CFG["host"], CFG["port"]), Handler); web.daemon_threads = True     # fails early if the port is taken
        g = Engine(MODEL, path(CFG["engine"]) if CFG["engine"] else gc.ENGINE, [a.replace("{here}", HERE) for a in CFG["engine_args"]]); CHAT = WebChat(g, None, tools.TOOLS if CFG["use_tools"] else None, max_new=CFG["max_new"], temp=CFG["temp"])
        log(f"ready on http://{CFG['host']}:{CFG['port']}/v1"); web.serve_forever()
    except KeyboardInterrupt: log("stopping")
    finally:
        if g: signal.signal(signal.SIGTERM, signal.SIG_IGN); g.close()
if __name__ == "__main__": main()
