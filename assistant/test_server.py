#!/usr/bin/env python3
"""Checks a running server:  test_server.py [http://127.0.0.1:8010/v1] [part of a test name]"""
import http.client, json, random, sys, threading, time, urllib.error, urllib.request, uuid
B = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010/v1"; ONLY = sys.argv[2] if len(sys.argv) > 2 else ""; U = lambda t: {"role": "user", "content": t}; A = lambda t: {"role": "assistant", "content": t}; bad = []
def post(p, d, kind="application/json"):
    r = urllib.request.Request(B + p, d if isinstance(d, bytes) else json.dumps(d).encode(), {"Content-Type": kind})
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return f.status, f.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
def chat(*m, **k): c, b = post("/chat/completions", {"messages": list(m), "temperature": 0, **k}); j = json.loads(b); return j["choices"][0]["message"]["content"] if c == 200 else f"{c} {j['error']['message']}"
def stream(*m, **k):
    t = n = ""; c, b = post("/chat/completions", {"messages": list(m), "temperature": 0, "stream": True, **k})
    for l in b.decode().split("\n"):
        if l.startswith("data: {"): d = json.loads(l[6:])["choices"][0]["delta"]; t += d.get("content") or ""; n += d.get("reasoning_content") or ""
    return t, n, b.decode().rstrip().endswith("[DONE]")
def say(t, **k): return post("/audio/speech", {"input": t, "voice": "3", **k})
def hear(a, name="a.mp3", **f):
    x = uuid.uuid4().hex; p = b"".join(f'--{x}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
    return post("/audio/transcriptions", p + f'--{x}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: audio/mpeg\r\n\r\n'.encode() + a + f"\r\n--{x}--\r\n".encode(), f"multipart/form-data; boundary={x}")
def test(name, f):
    if ONLY not in name: return
    t = time.time()
    try: ok, info = f()
    except Exception as e: ok, info = False, repr(e)
    ok or bad.append(name); print(f"{'PASS' if ok else 'FAIL'} {time.time() - t:5.1f}s {name}: {str(info)[:260]!r}", flush=True)
def t_switch():
    a = [U("My cat is called Biscuit. Say OK.")]; a.append(A(chat(*a))); b = [U("My dog is called Rex. Say OK.")]; b.append(A(chat(*b)))
    x = chat(*a, U("What is my pet's name? One word.")); y = chat(*b, U("What is my pet's name? One word.")); return "Biscuit" in x and "Rex" in y, (x, y)
def t_edit():
    chat(U("My number is 41. Say OK.")); x = chat(U("My number is 58. Say OK."), A("OK"), U("What is my number?")); return "58" in x and "41" not in x, x
def t_stop():
    h = B.split("//")[1].split("/")[0]; c = http.client.HTTPConnection(h); c.request("POST", "/v1/chat/completions", json.dumps({"stream": True, "messages": [U("Write a very long story about a lighthouse, at least 900 words.")]}), {"Content-Type": "application/json"})
    r = c.getresponse(); r.read(1500); c.close(); r.close(); t = time.time(); x = chat(U("What is the capital of Japan?")); d = time.time() - t; return "Tokyo" in x, (round(d, 1), "s until the next answer", x)
def t_long():
    R = random.Random(1); n = lambda k: " ".join(f"Day {i}: {R.randint(3, 90)} boxes went to shelf {R.randint(1, 50)} in hall {R.choice('ABCD')}." for i in range(k))
    h = [U("My name is Zed and my guesthouse is called Momiji. Say OK."), A("OK")]
    for i in range(6): h += [U("Notes, just say noted. " + n(50)), A("Noted.")]
    x = chat(*h, U("What is my name and my guesthouse?")); return "Zed" in x and "Momiji" in x, x
def t_live():
    R = random.Random(2); n = lambda k: " ".join(f"Day {i}: {R.randint(3, 90)} boxes went to shelf {R.randint(1, 50)}." for i in range(k)); h = [U("My name is Zed and my train leaves at 7:42. Say OK.")]; h.append(A(chat(*h)))
    for i in range(3): h.append(U("Notes, just say noted. " + n(75))); h.append(A(chat(*h)))
    x = chat(*h, U("What is my name and when does my train leave?")); return "Zed" in x and "7:42" in x, x
def t_two():
    o = {}; T = [threading.Thread(target=lambda q, k: o.__setitem__(k, chat(U(q))), args=a) for a in (("Capital of France?", "a"), ("Capital of Italy?", "b"))]; [t.start() for t in T]; [t.join() for t in T]; return "Paris" in o["a"] and "Rome" in o["b"], o
def t_voice():
    c, a = say("What is the weather in Mumbai today?"); k, b = hear(a); d, h = say("नमस्ते, आज मौसम कैसा है?"); _, i = hear(h); return b"weather in Mumbai" in b and json.loads(i)["language"] == "en", (a[:3], len(a), b.decode(), json.loads(i))
def t_silence():
    import io, wave; f = io.BytesIO(); w = wave.open(f, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(bytes(64000)); w.close(); c, b = hear(f.getvalue(), "a.wav"); return json.loads(b)["text"] == "", b
test("models", lambda: (b"gemma" in urllib.request.urlopen(B + "/models").read(), ""))
test("plain answer", lambda: ("Paris" in (x := chat(U("What is the capital of France?"))), x))
test("stream with calculator", lambda: ("4,599.1" in (x := stream(U("What is 18.5% of 24,860?")))[0].replace("4599", "4,599") and "calculator" in x[1] and x[2], x))
test("stream with web search", lambda: ("Antonelli" in (x := stream(U("Who won the most recent Formula 1 drivers championship? Search the web.")))[0] and "web_search" in x[1], x))
test("searches for a price", lambda: ("web_search" in (x := stream(U("what is the cost of nvidia dgx spark")))[1], x))
test("system prompt", lambda: ("MEOW" in (x := chat({"role": "system", "content": "Always end every reply with the word MEOW."}, U("Hi"))), x))
test("switching chats", t_switch); test("edited message", t_edit); test("stop button", t_stop); test("two at once", t_two); test("old long chat reopened", t_long); test("live long chat", t_live)
test("picture refused", lambda: ((x := chat({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]})).startswith("400"), x))
test("too long refused", lambda: ("tokens" in (x := chat(U("word " * 3000))), x)); test("empty refused", lambda: ((x := chat()).startswith("400"), x))
test("speech both ways", t_voice)
def t_chunked():
    _, a = say("Turn on the kitchen light."); c = http.client.HTTPConnection(B.split("//")[1].split("/")[0]); x = "zz"; p = f'--{x}\r\nContent-Disposition: form-data; name="file"; filename="a.mp3"\r\n\r\n'.encode() + a + f"\r\n--{x}--\r\n".encode()
    c.request("POST", "/v1/audio/transcriptions", iter([p[i:i + 5000] for i in range(0, len(p), 5000)]), {"Content-Type": f"multipart/form-data; boundary={x}"}, encode_chunked=True); r = c.getresponse().read(); return b"kitchen light" in r, r
test("recording sent in chunks", t_chunked); test("silence", t_silence); test("bad audio refused", lambda: ((x := hear(b"junk"))[0] == 400, x)); test("unsupported voice language", lambda: ((x := say("ಬೆಂಗಳೂರಿನ ಹವಾಮಾನ"))[0] == 400, x))
test("markdown speech", lambda: ((x := say("**Hi** | 24°C 😀"))[0] == 200 and len(x[1]) > 3000, len(x[1]))); test("still healthy", lambda: ("Tokyo" in (x := chat(U("Capital of Japan?"))), x))
print("all passed" if not bad else f"FAILED: {bad}"); sys.exit(bool(bad))
