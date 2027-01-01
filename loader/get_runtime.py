#!/usr/bin/env python3
"""Fetches the four Qualcomm runtime libraries the model needs, straight from Qualcomm:  get_runtime.py <model folder> [--accept-license]

They belong to the Qualcomm AI Runtime SDK (QAIRT) and may not be redistributed on their own, so they are not part of this project.
Only these files are read out of the 3 GB SDK archive (about 10 MB of download)."""
import io, os, sys, urllib.request, zipfile
VERSION = "2.53.0.261127"      # the version the model was compiled with; another one will refuse the files
URL = f"https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/{VERSION}/v{VERSION}.zip"
ARM = "lib/aarch64-oe-linux-gcc11.2/"
FILES = [ARM + "libQnnHtp.so", ARM + "libQnnHtpV75Stub.so", ARM + "libQnnSystem.so", "lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so"]

class Remote(io.RawIOBase):
    """a seekable file over HTTP range requests"""
    def __init__(s, url):
        s.url, s.pos = url, 0
        with s._get(0, 0) as r:
            if r.status != 206: raise SystemExit("the server does not allow partial downloads; install the full SDK and copy the files listed in this script")
            s.size = int(r.headers["Content-Range"].split("/")[1])
    def _get(s, a, b): return urllib.request.urlopen(urllib.request.Request(s.url, headers={"Range": f"bytes={a}-{b}"}), timeout=60)
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, n, whence=0): s.pos = n + (0 if whence == 0 else s.pos if whence == 1 else s.size); return s.pos
    def readinto(s, b):
        n = min(len(b), s.size - s.pos)
        if n <= 0: return 0
        with s._get(s.pos, s.pos + n - 1) as r: d = r.read()
        b[:len(d)] = d; s.pos += len(d); return len(d)

def main():
    a = [x for x in sys.argv[1:] if x[0] != "-"]
    if not a: raise SystemExit(__doc__)
    out = os.path.join(a[0], "lib"); want = [f for f in FILES if not os.path.exists(os.path.join(out, os.path.basename(f)))]
    if not want: print("the Qualcomm runtime is already there"); return
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20)); names = z.namelist(); find = lambda f: next(n for n in names if n.endswith("/" + f) and "lib-safe" not in n)
    lic = next(n for n in names if n.endswith(f"/{VERSION}/LICENSE.pdf")); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "QUALCOMM_LICENSE.pdf"), "wb") as f: f.write(z.read(lic))
    if "--accept-license" not in sys.argv:
        print(f"These files are Qualcomm's, under the Qualcomm AI Stack License: {os.path.join(out, 'QUALCOMM_LICENSE.pdf')}")
        if input("Do you accept it? [y/N] ").strip().lower() not in ("y", "yes"): raise SystemExit("nothing was downloaded")
    for w in want:
        p = os.path.join(out, os.path.basename(w))
        with open(p + ".part", "wb") as f: f.write(z.read(find(w)))      # zipfile checks the CRC
        os.chmod(p + ".part", 0o755); os.replace(p + ".part", p); print("got", os.path.basename(w), flush=True)
if __name__ == "__main__": main()
