# Passes the voice assistant's state (written by wake.py into data/state) on to the LED matrix sketch.
import os, time
from arduino.app_utils import App, Bridge
F = "/app/data/state"; CODES = {"off": 0, "ready": 1, "listening": 2, "thinking": 3, "speaking": 4, "done": 5, "not_heard": 6, "failed": 7}
sent, at = None, 0.0

def loop():
    global sent, at
    try: s = open(F).read().strip() if time.time() - os.stat(F).st_mtime < 45 else "off"      # the assistant renews the file every 15 s
    except OSError: s = "off"
    if s != sent or time.time() - at > 5:
        try: Bridge.call("voice_state", CODES.get(s, 0)); (s != sent) and print(s, flush=True); sent, at = s, time.time()
        except Exception as e: print("matrix not reachable:", repr(e), flush=True); time.sleep(2)
    time.sleep(0.05)

App.run(user_loop=loop)
