#!/usr/bin/env python3
"""Lets "Hey Dysk" use your web app account. Asks for your email and password, and stores only an access key, in wake.json."""
import getpass, json, os, urllib.error, urllib.request
U = "http://127.0.0.1:3000/api/v1/auths"; F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wake.json")
def post(p, d, h={}): return json.load(urllib.request.urlopen(urllib.request.Request(U + p, json.dumps(d).encode(), {"Content-Type": "application/json", **h}), timeout=30))
try: k = post("/api_key", {}, {"Authorization": "Bearer " + post("/signin", {"email": input("Email: ").strip(), "password": getpass.getpass("Password: ")})["token"]})["api_key"]
except urllib.error.HTTPError as e: raise SystemExit(f"That did not work ({e.code}): {json.load(e).get('detail')}")
c = json.load(open(F)) if os.path.exists(F) else {}; c["api_key"] = k
with open(os.open(F, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f: json.dump(c, f, indent=1)
os.chmod(F, 0o600); print("Done. Hey Dysk can now use your account.")
