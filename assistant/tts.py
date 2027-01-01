"""Text to speech with Supertonic 3 through sherpa-onnx."""
import glob, io, os, re, threading
import numpy as np, sherpa_onnx as so
LANGS = set("ar bg hr cs da nl en et fi fr de el hi hu id it ja ko lv lt pl pt ro ru sk sl es sv tr uk vi".split())
SCRIPTS = (("hi", "\u0900-\u097f"), ("ko", "\uac00-\ud7af"), ("ja", "\u3040-\u30ff"), ("ar", "\u0600-\u06ff"), ("el", "\u0370-\u03ff"), ("ru", "\u0400-\u04ff"))
OTHER = re.compile("[\u0980-\u0dff\u0e00-\u0fff\u4e00-\u9fff]")      # Bengali to Sinhala, Thai, Chinese: no voice

def speakable(t):
    """markdown to plain sentences"""
    t = re.sub(r"<details.*?</details>", " ", t, flags=re.S); t = re.sub(r"```.*?(```|$)", " Code is on the screen. ", t, flags=re.S)
    t = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", t); t = re.sub(r"https?://([\w.-]+)\S*", r"\1", t); t = re.sub(r"^\s*([-*+]|#+|>)\s+", "", t, flags=re.M)
    t = re.sub(r"^\s*\|?[\s:|-]+\|\s*$", "", t, flags=re.M).replace("|", ", "); t = re.sub(r"[*_`~#]+", "", t)
    t = re.sub(r"(\d)\s*°\s*C\b", r"\1 degrees Celsius", t); t = re.sub(r"(\d)\s*°\s*F\b", r"\1 degrees Fahrenheit", t); t = re.sub(r"\bkm/h\b", "kilometres per hour", t)
    t = re.sub(r"(\d)\s*[-–]\s*(?=\d+(\D|$))", r"\1 to ", t) if "degrees" in t else t
    t = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", t); return re.sub(r"\s*\n\s*", ". ", t.strip()).replace("..", ".").replace(":.", ":")

class Supertonic:
    def __init__(s, folder, voice=3, steps=5, threads=4):
        p = lambda n: os.path.join(folder, n); s.voice, s.steps, s.lock = voice, steps, threading.Lock()
        m = so.OfflineTtsSupertonicModelConfig(p("duration_predictor.int8.onnx"), p("text_encoder.int8.onnx"), p("vector_estimator.int8.onnx"), p("vocoder.int8.onnx"), p("tts.json"), p("unicode_indexer.bin"), p("voice.bin"))
        c = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(num_threads=threads, supertonic=m))
        if not c.validate(): raise RuntimeError(f"speech model files missing in {folder}")
        s.t = so.OfflineTts(c); s.voices = s.t.num_speakers; s.rate = s.t.sample_rate
    def speak(s, text, voice=None, speed=1.0, lang=None):
        """-> (float32 samples, rate); empty samples when there is nothing to say"""
        text = speakable(text)
        if not re.search(r"\w", text): return np.zeros(0, np.float32), s.rate
        if lang not in LANGS:
            lang = next((l for l, r in SCRIPTS if len(re.findall(f"[{r}]", text)) * 2 > len(re.findall(r"\w", text)) * 0.8), None)
            if not lang and OTHER.search(text): raise ValueError("this voice does not speak that language")
        g = so.GenerationConfig(); g.sid = voice if voice is not None and 0 <= voice < s.voices else s.voice; g.speed = max(0.5, min(float(speed), 2.0)); g.extra = {"lang": lang or "en"}
        g.num_steps = s.steps if (lang or "en") == "en" else max(s.steps, 8)      # other languages need more steps to stay clear
        with s.lock: a = s.t.generate(text, g)
        return np.asarray(a.samples, np.float32), a.sample_rate
