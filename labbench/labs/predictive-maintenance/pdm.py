"""Predictive maintenance lab: generate vibration runs, extract features, compare detectors.

Usage:  python pdm.py          (simulated data; replace generate() with your accelerometer recordings)
"""
import numpy as np
from sklearn.ensemble import IsolationForest

FS, WIN = 2000, 2000  # 1-second windows at 2 kHz
rng = np.random.default_rng(0)


def generate(minutes=20, fault_at=12, kind="bearing"):
    """One run of a 50 Hz machine; a fault grows from fault_at minutes."""
    out = []
    for m in range(minutes * 6):  # one window every 10 s
        t = np.arange(WIN) / FS
        x = np.sin(2 * np.pi * 50 * t) + 0.3 * rng.normal(size=WIN)
        sev = max(0.0, (m / 6 - fault_at) / (minutes - fault_at))
        if kind == "bearing":
            x += sev * 0.8 * np.sin(2 * np.pi * 157 * t) * (1 + np.sin(2 * np.pi * 50 * t))
        elif kind == "imbalance":
            x += sev * 1.5 * np.sin(2 * np.pi * 50 * t)
        out.append(x)
    return np.array(out)


def features(x):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / FS)
    band = lambda lo, hi: spec[(f >= lo) & (f < hi)].sum()
    rms = np.sqrt(np.mean(x ** 2))
    kurt = np.mean((x - x.mean()) ** 4) / (x.var() ** 2)
    return np.array([rms, np.abs(x).max() / rms, kurt, band(0, 100), band(100, 200), band(200, 500)])


def first_alert(scores, thr, start, persist=3):
    run = 0
    for i in range(start, len(scores)):
        run = run + 1 if scores[i] > thr else 0
        if run >= persist:
            return i
    return None


for kind in ["bearing", "imbalance"]:
    windows = generate(kind=kind)
    F = np.array([features(w) for w in windows])
    base = F[:36]  # first 6 minutes assumed healthy
    z = np.abs((F - base.mean(0)) / (base.std(0) + 1e-9)).max(1)
    iso = IsolationForest(random_state=0).fit(base)
    iso_score = -iso.score_samples(F)
    thr_iso = np.percentile(-iso.score_samples(base), 99)
    fault_idx = 12 * 6
    for name, s, thr in [("z-score", z, 4.0), ("isolation forest", iso_score, thr_iso)]:
        a = first_alert(s, thr, 36)
        if a is None:
            verdict = "missed"
        elif a < fault_idx:
            verdict = f"FALSE ALARM at minute {a / 6:.1f}"
        else:
            verdict = f"detected {(a - fault_idx) * 10} s after onset"
        print(f"{kind:10s} {name:17s}: {verdict}")
