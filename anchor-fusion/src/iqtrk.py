"""Acquire up to two peaks per GPS C/A code in a real recording, track each, return averaged correlation curves."""
import numpy as np, scipy.fft as sf
from ca_code import ca
FC = 1575420000.0
LC = 1023000.0

def load(p, fs, t0, T, kind):
    n = int(T * fs)
    o = int(t0 * fs)
    a = np.fromfile(p, np.int16 if kind == 'i16' else np.int8, 2 * n, offset=2 * o * (2 if kind == 'i16' else 1)).astype(np.float32)
    x = a[::2] + 1j * a[1::2]
    return (x - x.mean()).astype(np.complex64)

def spec(prn, fs):
    N = int(round(fs * 0.001))
    k = np.round(sf.fftfreq(N, 1 / N)).astype(int)
    c = ca(prn)
    s = np.fft.fft(c)[k % 1023] * np.sinc(k / 1023) * np.exp(-1j * np.pi * k / 1023) / 1023
    return s

def acquire(x, fs, prn, dop=np.arange(-7000, 7001, 250), nc=10, nn=8):
    N = int(round(fs * 0.001))
    S = spec(prn, fs).conj()
    M = np.zeros((len(dop), N), np.float32)
    t = np.arange(N * nc * nn) / fs
    for i, d in enumerate(dop):
        for b in range(nn):
            y = x[b * nc * N:(b + 1) * nc * N] * np.exp(-2j * np.pi * d * np.arange(nc * N) / fs).astype(np.complex64)
            y = y.reshape(nc, N).mean(0)
            M[i] += abs(sf.ifft(sf.fft(y) * S) * N) ** 2
    return (M / nn, dop)

def peaks(M, dop, fs, k=4, thr=0):
    N = M.shape[1]
    m = M.copy()
    med = np.median(M)
    o = []
    w = int(np.ceil(1.3 * fs / LC))
    for _ in range(k):
        i, j = np.unravel_index(m.argmax(), m.shape)
        o.append((m[i, j] / med, float(dop[i]), j / fs))
        idx = np.arange(j - w, j + w + 1) % N
        m[:, idx] = 0
    return o

def track(x, fs, prn, dop, tau, taps, T=None):
    """carrier loop on 1 ms prompts, code by block-wise least squares; returns per-ms complex curves at taps (s)"""
    N = int(round(fs * 0.001))
    S = spec(prn, fs)
    f = sf.fftfreq(N, 1 / fs)
    K = len(x) // N if T is None else int(T * 1000)
    E = np.exp(2j * np.pi * np.outer(taps, f)).astype(np.complex64)
    t = np.arange(N) / fs

    def corr(k0, k1, fd, ta):
        out = []
        for k in range(k0, k1):
            y = x[k * N:(k + 1) * N] * np.exp(-2j * np.pi * fd * (k * 0.001 + t))
            tk = ta - fd / FC * k * 0.001
            out.append(E @ (sf.fft(y) * S.conj() * np.exp(2j * np.pi * f * tk)) / N)
        return np.array(out)
    c0 = len(taps) // 2
    best = None
    for off in range(0, 20):
        pass
    z = corr(0, 200, dop, tau)[:, c0]
    p = z ** 2
    F = abs(np.fft.fft(p, 8192))
    fr = np.fft.fftfreq(8192, 0.001)
    fd = dop + fr[F.argmax()] / 2
    ph = 0.0
    fq = fd
    cum = 0.0
    Z = np.empty((K, len(taps)), complex)
    sg = np.empty(K)
    ta = tau
    psi = 0.0
    Bn = 12.0
    wn = Bn / 0.53
    a2 = 1.414 * wn
    dly = 0.0
    last = 1
    W = np.empty(K)
    TA = np.empty(K)
    for k in range(K):
        car = np.exp(-2j * np.pi * (psi + fq * t))
        y = x[k * N:(k + 1) * N] * car
        F_ = sf.fft(y) * S.conj()
        z = E @ (F_ * np.exp(2j * np.pi * f * ta)) / N
        pr = z[c0]
        e = np.arctan(pr.imag / (pr.real if pr.real else 1e-09)) / 2 / np.pi
        Z[k] = z
        W[k] = fq
        TA[k] = ta
        psi = (psi + fq * 0.001 + a2 * e * 0.001) % 1
        fq += wn ** 2 * e * 0.001
        ta -= fq / FC * 0.001
        el = (abs(z[c0 - H]) - abs(z[c0 + H])) / (abs(z[c0 - H]) + abs(z[c0 + H]))
        ta -= 0.5 * el * 0.5 / LC * 0.001 * 2
    return (Z, W, TA)
H = 6
