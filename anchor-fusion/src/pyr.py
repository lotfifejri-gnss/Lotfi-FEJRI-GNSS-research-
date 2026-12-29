"""P(Y) presence behind a tracked C/A peak, without any key: strip carrier and the public P code, sum over 20 chips, square"""
import ctypes, pathlib, subprocess, numpy as np
from paths import WORK
LIB = WORK / 'libptrack.so'
SRC = pathlib.Path(__file__).with_name('ptrack.c')
if not LIB.exists():
    subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', '-o', str(LIB), str(SRC), '-lm'], check=True)
from ca_code import ca
import iqtrk as it, pcode
L = ctypes.CDLL(str(LIB))
dp = np.ctypeslib.ndpointer(np.float64)
fp = np.ctypeslib.ndpointer(np.float32)
bp = np.ctypeslib.ndpointer(np.int8)
cd, cl, ci = (ctypes.c_double, ctypes.c_long, ctypes.c_int)
L.track.argtypes = [fp, cl, cd, bp, cd, cd, ci, dp, dp, dp, dp]
L.track.restype = None
L.wrate.argtypes = [fp, cd, bp, cl, dp, dp, ci, ci, dp, ci, ci, dp, dp, dp]
L.wrate.restype = None
if not (WORK / 'pcode.npz').exists():
    X1, X2 = pcode.build()
    np.savez_compressed(WORK / 'pcode.npz', X1=X1, X2=X2)
Z = np.load(WORK / 'pcode.npz')
X1, X2 = (Z['X1'], Z['X2'])

def load(p, fs, t0, T, kind):
    x = it.load(p, fs, t0, T, kind)
    return x.view(np.float32).copy()

def fine(x, fs, prn, dop, tau):
    """refine Doppler from 40 ms, tau from fft correlation"""
    N = int(round(fs * 0.001))
    xc = x.view(np.complex64)
    S = it.spec(prn, fs).conj()
    best = (0,)
    for d in np.arange(dop - 120, dop + 121, 20.0):
        P = 0
        for k in range(20):
            y = xc[k * 10 * N:(k * 10 + 10) * N] * np.exp(-2j * np.pi * d * np.arange(10 * N) / fs)
            P = P + abs(np.fft.ifft(np.fft.fft(y.reshape(10, N).mean(0)) * S)) ** 2
        w = np.arange(int(round(tau * fs)) - 4, int(round(tau * fs)) + 5) % N
        j = w[P[w].argmax()]
        if P[j] > best[0]:
            best = (P[j], d, j / fs)
    return best[1:]

def track(x, fs, prn, dop, tau, K):
    I, Q, T, PH = [np.zeros(K) for _ in range(4)]
    L.track(x, len(x) // 2, fs, ca(prn).astype(np.int8), tau, dop, K, I, Q, T, PH)
    return (I, Q, T, PH)
PB = np.array([1, -1, -1, -1, 1, -1, 1, 1])

def tow(I, k0=900):
    """bit edge, preamble and time of week; returns (tow in s at the start of code period 0) or None"""
    s = I[k0:]
    e = [abs(s[o:o + (len(s) - o) // 20 * 20].reshape(-1, 20).sum(1)).sum() for o in range(20)]
    o = int(np.argmax(e))
    B = np.sign(s[o:o + (len(s) - o) // 20 * 20].reshape(-1, 20).sum(1))
    out = []
    for i in range(len(B) - 60):
        c = B[i:i + 8] @ PB
        if abs(c) == 8:
            d = (B[i:i + 60] * np.sign(c) > 0).astype(int)
            w = d[30:47] ^ d[29]
            v = int(''.join(map(str, w)), 2)
            tl = par(np.r_[0, 0, d[:30]]) or par(np.r_[1, 1, d[:30]])
            hw = par(d[28:60])
            if hw and tl and (v < 100800):
                out.append((v * 6 - 6 - (k0 + o + i * 20) * 0.001, v, i))
    return out
HP = [(29, (1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23)), (30, (2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24)), (29, (1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22)), (30, (2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23)), (30, (1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24)), (29, (3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24))]

def par(w):
    """w: D29*,D30*, then 30 transmitted bits"""
    a, bb = (w[0], w[1])
    d = w[2:26] ^ bb
    return all((({29: a, 30: bb}[q] + sum((d[j - 1] for j in js))) % 2 == w[26 + k] for k, (q, js) in enumerate(HP)))

def scan(x, fs, prn, T, PH, t0, k0, k1, lags, offs=(0,)):
    n0 = int(round((t0 + k0 * 0.001) * 1000)) * 10230
    p = pcode.chips(X1, X2, prn, n0 - 64, (k1 - k0) * 10230 + 400)
    r = []
    for o in offs:
        q, i, c = [np.zeros(len(lags)) for _ in range(3)]
        L.wrate(x, fs, p, len(p), T, PH, k0, k1, np.asarray(lags, float), len(lags), o, q, i, c)
        r.append((q / c, i / c, c))
    return r
