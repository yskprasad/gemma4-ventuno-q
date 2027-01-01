"""Speech to text with TinyASR (https://github.com/dkaraush/tinyasr) through its C interface."""
import ctypes as C, json, os, threading
import numpy as np
V = C.c_void_p; S = C.c_char_p; Z = C.c_size_t; F = C.POINTER(C.c_float)

class TinyASR:
    def __init__(s, folder, languages=("en",), threads=4):
        s.dir, s.languages, s.threads, s.models, s.lock, s.lid = folder, list(languages), threads, {}, threading.Lock(), None
        L = s.L = C.CDLL(os.path.join(folder, "libtinyasr.so"))
        for n, r, a in (("load_file", V, [S, S, S, Z]), ("set_para_file", C.c_int, [V, S, S, Z]), ("set_threads", None, [V, C.c_uint32]), ("lang_count", C.c_uint32, [V]), ("lang", S, [V, C.c_uint32]),
                        ("file_new", V, [V, S, C.c_uint32, S, Z]), ("file_push", None, [V, F, Z]), ("file_finish", None, [V]), ("file_next", S, [V]), ("file_free", None, [V])):
            f = getattr(L, "tinyasr_" + n); f.restype, f.argtypes = r, a
        s.packs = {l: f for f in sorted(os.listdir(folder)) if f.endswith(".tzf") for l in f[:-4].split("-")}
        for l in s.languages: s._model(l)          # a wrong setting should fail at start, not at the first question
        if len(s.languages) > 1:
            L.tinylid_load.restype, L.tinylid_load.argtypes = V, [S, Z]; L.tinylid_set_vad.restype, L.tinylid_set_vad.argtypes = C.c_int32, [V, S, Z]
            L.tinylid_detect.restype, L.tinylid_detect.argtypes = C.c_int32, [V, F, Z, S, S, Z, F]
            a, v = (open(os.path.join(folder, x), "rb").read() for x in ("tinylid.bin", "silero_vad.onnx")); s.lid = L.tinylid_load(a, len(a))
            if not s.lid or L.tinylid_set_vad(s.lid, v, len(v)): raise RuntimeError("could not load the language detector")
    def _model(s, lang):
        f = s.packs.get(lang)
        if not f: raise ValueError(f"no TinyASR model for language {lang!r} in {s.dir}")
        if f not in s.models:
            e = C.create_string_buffer(512); m = s.L.tinyasr_load_file(*(os.path.join(s.dir, x).encode() for x in (f, "silero_vad.onnx")), e, 512)
            if not m: raise RuntimeError(f"{f}: {e.value.decode()}")
            s.L.tinyasr_set_threads(m, s.threads); s.models[f] = m
        return s.models[f]
    def transcribe(s, pcm, lang=None, skip=0.0):
        """pcm: mono float32 at 16 kHz -> (text, language). skip: seconds at the start, such as an English wake phrase, that do not count for the language"""
        pcm = np.ascontiguousarray(pcm, np.float32); p = pcm.ctypes.data_as(F); e = C.create_string_buffer(512)
        with s.lock:
            if lang not in s.languages:
                lang = s.languages[0]
                if s.lid:
                    q = np.ascontiguousarray(pcm[int(skip * 16000):]); q = q if len(q) >= 12800 else pcm
                    o = C.create_string_buffer(32)
                    if s.L.tinylid_detect(s.lid, q.ctypes.data_as(F), len(q), ",".join(s.languages).encode(), o, 32, None) == 1: lang = o.value.decode()
            w = []
            for lead, beam in ((0.5, 0), (0.2, 1), (1.0, 0), (0.0, 0)):      # it sometimes returns nothing for clear speech; a little quiet in front, or another try, helps
                x = np.concatenate([np.random.default_rng(0).normal(0, 1e-3, int(16000 * lead)).astype(np.float32), pcm]); w = s._file(x, lang, beam)
                if w: break
        return " ".join(w).replace(" \n", "\n").replace("\n ", "\n").strip(), lang
    def _file(s, pcm, lang, beam):
        e = C.create_string_buffer(512); f = s.L.tinyasr_file_new(s._model(lang), lang.encode(), beam, e, 512)
        if not f: raise RuntimeError(e.value.decode())
        try:
            s.L.tinyasr_file_push(f, pcm.ctypes.data_as(F), len(pcm)); s.L.tinyasr_file_finish(f); w = []
            while (r := s.L.tinyasr_file_next(f)) is not None: w += [x["text"] for x in json.loads(r)]
            return w
        finally: s.L.tinyasr_file_free(f)
