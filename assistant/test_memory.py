#!/usr/bin/env python3
"""Checks date, /context, /compact and automatic summaries on a running server:  test_memory.py [http://127.0.0.1:8010/v1] [part of a test name]"""
import datetime, json, random, sys, threading, time, urllib.request, uuid
B = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010/v1"; ONLY = sys.argv[2] if len(sys.argv) > 2 else ""; bad = []
def ask(h, t, **hd):
    """adds the question and the answer to history h; returns (answer, tool notes)"""
    h.append({"role": "user", "content": t}); r = urllib.request.Request(B + "/chat/completions", json.dumps({"messages": h, "temperature": 0, "stream": True}).encode(), {"Content-Type": "application/json", **hd}); a = n = ""
    for l in urllib.request.urlopen(r, timeout=300):
        if l.startswith(b"data: {"): d = json.loads(l[6:])["choices"][0]["delta"]; a += d.get("content") or ""; n += d.get("reasoning_content") or ""
    h.append({"role": "assistant", "content": a}); return a, n
def notes(R, k=70): return "Notes, just say noted. " + " ".join(f"Day {i}: {R.randint(3, 90)} boxes went to shelf {R.randint(1, 50)}." for i in range(k))
def test(name, f):
    if ONLY not in name: return
    t = time.time()
    try: ok, info = f()
    except Exception as e: ok, info = False, repr(e)
    ok or bad.append(name); print(f"{'PASS' if ok else 'FAIL'} {time.time() - t:5.1f}s {name}: {str(info)[:420]!r}", flush=True)
def t_date():
    d = datetime.date.today(); a, n = ask([], "What is today's date, and which day of the week is it?"); return str(d.day) in a and f"{d:%B}" in a and str(d.year) in a and f"{d:%A}" in a and "date" not in n.lower(), (a, "tool notes:", n)
def t_date_system():
    d = datetime.date.today(); h = [{"role": "system", "content": "You are a pirate."}]; a, n = ask(h, "What year and month is it?"); return str(d.year) in a and f"{d:%B}" in a, a
def t_commands():
    h = []; ask(h, "My sister Meera lives in Pune and her birthday is on 14 March. Say OK."); ask(h, "I am allergic to peanuts. Say OK."); w, _ = ask(h, "/compact"); ask(h, notes(random.Random(5), 50)); c, _ = ask(h, "/context"); k, _ = ask(h, "/compact"); e, _ = ask(h, "/context")
    a, _ = ask(h, "Where does my sister live, when is her birthday, and what am I allergic to?"); return "still short" in w and "tokens" in c and "Compacted" in k and "Summary" in e and all(x in a for x in ("Pune", "14", "peanut")), (w[:40], c[:60], a, k)
def t_empty(): a, _ = ask([], "/compact"); return "nothing" in a.lower(), a
def t_corrected():
    R = random.Random(3); h = []; ask(h, "My name is Zed, my train leaves at 7:42 and my budget is 300 euros. Say OK."); ask(h, notes(R)); ask(h, "Correction: the train now leaves at 9:15, not 7:42. Say OK.")
    for i in range(6): ask(h, notes(R))
    a, _ = ask(h, "What is my name, my budget, and when does my train leave now?"); c, _ = ask(h, "/context"); return "Zed" in a and "300" in a and "9:15" in a, (a, c)
def t_tool():
    R = random.Random(4); h = []; x, n = ask(h, "Use the calculator: what is 48213 * 77?"); [ask(h, notes(R)) for _ in range(4)]; a, m = ask(h, "What was the result of the multiplication I asked for earlier? Don't calculate it again.")
    return "calculator" in n and "3712401" in a.replace(",", ""), (x, a, "tool notes:", m)
def t_feed():
    i = str(uuid.uuid4()); got = []; T = threading.Thread(target=lambda: got.append(urllib.request.urlopen(B + "/replies/" + i, timeout=100).read().decode())); T.start(); a, _ = ask([], "Name three colours.", **{"X-OpenWebUI-Message-Id": i}); T.join(20); return got and got[0].strip() == a.strip(), (a, got)
test("date without a tool", t_date); test("date with own system prompt", t_date_system); test("nothing to compact", t_empty); test("context and compact commands", t_commands); test("reply feed for the speaker", t_feed)
test("result found with a tool survives", t_tool); test("corrected facts survive several summaries", t_corrected)
print("all passed" if not bad else f"FAILED: {bad}"); sys.exit(bool(bad))
