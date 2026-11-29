"""Local speech-to-text with faster-whisper (runs on CPU).

Setup:  pip install faster-whisper
Usage:  python transcribe.py recording.wav [model]     (model: tiny, base, small, medium; default base)
"""
import sys
import time

from faster_whisper import WhisperModel

if len(sys.argv) < 2:
    sys.exit(__doc__)
path = sys.argv[1]
size = sys.argv[2] if len(sys.argv) > 2 else "base"
model = WhisperModel(size, device="cpu", compute_type="int8")
t0 = time.time()
segments, info = model.transcribe(path, vad_filter=True)  # VAD skips silence (reduces hallucinated text)
print(f"language: {info.language} ({info.language_probability:.2f}), audio {info.duration:.1f}s")
for s in segments:
    print(f"[{s.start:6.1f} → {s.end:6.1f}] {s.text.strip()}")
print(f"took {time.time() - t0:.1f}s")
