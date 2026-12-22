"""Speak lines with Chatterbox Turbo on the RX 5700.

python examples/run_chatterbox.py <model folder> <reference.wav> "First line." "Second line." --out spoken
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from owlcompute.chatterbox import ChatterboxTurbo

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("reference")
p.add_argument("text", nargs="+")
p.add_argument("--out", default="spoken")
p.add_argument("--temperature", type=float, default=0.0)
p.add_argument("--precision", default="fp32", choices=("fp32", "fp16p"))
a = p.parse_args()

tts = ChatterboxTurbo(a.model, precision=a.precision)
rate, x = wavfile.read(a.reference)
x = x.astype("f").reshape(len(x), -1).mean(1)
voice = tts.voice(resample_poly(x / max(1.0, abs(x).max()), tts.RATE, rate))
Path(a.out).mkdir(exist_ok=True)
t = time.time()
tokens = tts.tokens(voice, a.text, a.temperature)
print("tokens: %d in %.2fs" % (sum(len(h or ()) for h in tokens), time.time() - t))
for i, (text, h) in enumerate(zip(a.text, tokens)):
    if not h:
        print("no speech for: %s (try --temperature 0.7)" % text)
        continue
    t = time.time()
    y = tts.sound(voice, h)
    wavfile.write(str(Path(a.out) / ("%03d.wav" % i)), tts.RATE, (np.clip(y, -1, 1) * 32000).astype("int16"))
    print("%03d.wav  %.1fs of speech in %.2fs" % (i, len(y) / tts.RATE, time.time() - t))
