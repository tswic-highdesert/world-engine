"""Bake the public viewer's looping ridge wind with only the standard library."""
import math
import random
import struct
import wave
from pathlib import Path


def wind(rate, seconds):
    rng = random.Random(410)
    low = mid = dc = 0.0
    # Warm the filters for a second and overlap the loop boundary.
    fade = rate // 4
    count = rate * seconds
    samples = []
    for i in range(-rate, count + fade):
        white = rng.uniform(-1, 1)
        mid += 0.14 * (white - mid)
        low += 0.032 * (mid - low)
        dc += 0.006 * (low - dc)
        if i >= 0:
            t = math.tau * i / count
            gust = 0.8 + 0.13 * math.sin(2*t) + 0.07 * math.sin(5*t)
            samples.append(gust * (low - dc + 0.18 * (mid - low)))
    for i in range(fade):
        mix = math.pi * i / (2 * fade)
        samples[i] = samples[count+i] * math.cos(mix) + samples[i] * math.sin(mix)
    peak = max(map(abs, samples))
    return [round(v * 29000 / peak) for v in samples[:count]]


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "assets/audio/bank/ridge.wav"
    samples = wind(48000, 6)
    with wave.open(str(target), "wb") as output:
        output.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))
