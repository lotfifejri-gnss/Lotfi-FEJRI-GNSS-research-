"""Shared pieces: phase noise, antenna vibration, 1-40 Hz band-pass filter and satellite directions."""
import numpy as np
lam = 0.190293672798365

def colored(rng, n, dt, slope, f0, f1, rms_band=None):
    f = np.fft.rfftfreq(n, dt)
    A = np.where((f >= f0) & (f <= f1), np.maximum(f, 1e-09) ** (-slope / 2), 0)
    x = np.fft.irfft((rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * A, n)
    if rms_band:
        lo, hi, r = rms_band
        X = np.fft.rfft(x)
        y = np.fft.irfft(np.where((f >= lo) & (f <= hi), X, 0), n)
        x = x * r / y.std()
    return x

def osc(rng, n, l10=-50):
    dt = 0.001
    f = np.fft.rfftfreq(n, dt)
    f[0] = f[1]
    f = np.maximum(f, 0.2)
    A = np.sqrt(2 * 10 ** (l10 / 10) * (10 / f) ** 3 * n / dt / 4)
    return np.fft.irfft((rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) * A, n) / (2 * np.pi)
_k = np.convolve(np.ones(100), np.ones(100)) / 10000.0
_d = np.zeros(199)
_d[99] = 1
HL = np.convolve(_d - _k, _d - _k)
F = np.convolve(HL, np.ones(5) / 5)
_r = np.correlate(F, F, 'full')
RHO2 = ((_r / _r.max()) ** 2).sum()
G2 = (F ** 2).sum()

def features(ph, dt=0.005):
    """ph: (signals, samples) phase in cycles on a common 5 ms grid -> band-passed residuals and white-noise sigma"""
    x = ph - ph[:, :1]
    x = x - np.outer((x[:, -1] - x[:, 0]) / (x.shape[1] - 1), np.arange(x.shape[1]))
    y = np.array([np.convolve(v, F, 'valid') for v in x])
    h = np.array([np.convolve(v, HL, 'valid') for v in x])
    f = np.fft.rfftfreq(h.shape[1], dt)
    w = np.hanning(h.shape[1])
    S = abs(np.fft.rfft(h * w, axis=1)) ** 2 / (w ** 2).sum()
    s2 = S[:, (f > 60) & (f < 95)].mean(1)
    return (y, s2)

def dirs(azel):
    a, e = np.radians(np.asarray(azel, float)).T
    return np.c_[np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)]
