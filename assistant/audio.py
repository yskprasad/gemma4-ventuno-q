"""Audio files in and out (any browser format in, MP3 or WAV out)."""
import io, wave
import av, numpy as np
def decode(data, rate=16000, max_s=600):
    o = []; n = 0
    with av.open(io.BytesIO(data)) as f:
        r = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for fr in f.decode(audio=0):
            for x in r.resample(fr): a = x.to_ndarray().reshape(-1); o.append(a); n += len(a)
            if n > max_s * rate: raise ValueError("recording is longer than 10 minutes")
        o += [x.to_ndarray().reshape(-1) for x in r.resample(None)]
    return np.concatenate(o).astype(np.float32) if o else np.zeros(0, np.float32)
def encode(pcm, rate, fmt="mp3"):
    if not len(pcm): pcm = np.zeros(rate // 10, np.float32)
    i = (np.clip(pcm, -1, 1) * 32767).astype(np.int16); b = io.BytesIO()
    if fmt == "pcm": return i.tobytes(), "audio/pcm"
    if fmt == "wav":
        with wave.open(b, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(i.tobytes())
        return b.getvalue(), "audio/wav"
    with av.open(b, "w", format="mp3") as f:
        s = f.add_stream("libmp3lame", rate=rate); s.layout = "mono"; s.bit_rate = 96000
        fr = av.AudioFrame.from_ndarray(i[None], format="s16", layout="mono"); fr.sample_rate = rate
        r = av.AudioResampler(format="s16p", layout="mono", rate=rate, frame_size=1152)
        for x in r.resample(fr) + r.resample(None): f.mux(s.encode(x))
        f.mux(s.encode(None))
    return b.getvalue(), "audio/mpeg"
