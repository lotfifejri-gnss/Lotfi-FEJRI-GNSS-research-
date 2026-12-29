"""From the raw SS-33 cut to the two data files used by the tests.

Usage: python raw_ss33.py phase|py     (needs work/ss33.i16, see fetch.py)
phase: acquire and track both peaks of eleven satellites, write work/ss33_phase.npz
py:    search for the P(Y) component behind each peak, write work/ss33_py.npz
The labels of the authentic peaks come from data/ss33_phase.npz. They were obtained by predicting the
code delay from one second of the recording taken at 60 s, before the spoofer starts.
"""
import sys

import numpy as np
import scipy.fft as sf

import iqtrk as it
from paths import DATA, WORK

FS = 12.5e6
RAW = WORK / 'ss33.i16'
REF = np.load(DATA / 'ss33_phase.npz')
PRNS = [int(p) for p in REF['prn']]


def acquire(x):
    y = x[:int(0.2 * FS)]
    out = {}
    for p in PRNS:
        M, dop = it.acquire(y, FS, p, dop=np.arange(-6000, 6001, 100), nc=10, nn=16)
        out[p] = it.peaks(M, dop, FS, 4)
    return out


def phase_grid(z, psi, s0=600, n=2040):
    """Carrier phase in cycles on a common 5 ms grid; squaring removes the data bits."""
    e = [abs(z[k:k + (len(z) - k) // 20 * 20].reshape(-1, 20).sum(1)).mean() for k in range(20)]
    k0 = s0 + (int(np.argmax(e)) - s0) % 5
    ks = range(k0, k0 + (n + 2) * 5, 5)
    v = np.array([z[i:i + 5].sum() for i in ks])
    q = psi[k0:k0 + (n + 2) * 5:5] + np.unwrap(2 * np.angle(v)) / 4 / np.pi
    return np.interp(s0 + 5 + 5 * np.arange(n), k0 + 5 * np.arange(n + 2), q)


def phase():
    x = it.load(RAW, FS, 0.3, 11.0, 'i16')
    acq = acquire(x)
    N = 12500
    f = sf.fftfreq(N, 1 / FS)
    t = np.arange(N) / FS
    taps = np.arange(-26, 27) / FS
    it.H = 6
    res = []
    for p in PRNS:
        row = []
        for a, d, tau in acq[p][:2]:
            Z, W, TA = it.track(x, FS, p, d, tau, taps)
            S = it.spec(p, FS).conj()
            K = min(len(W), len(x) // N)
            psi = np.r_[0, np.cumsum(W[:K] * 1e-3)[:-1]]
            z = np.empty(K, complex)
            for k in range(K):   # replay the loop to get the prompt with the total phase
                y = x[k * N:(k + 1) * N] * np.exp(-2j * np.pi * (psi[k] % 1 + W[k] * t)).astype(np.complex64)
                z[k] = np.sum(sf.fft(y) * S * np.exp(2j * np.pi * f * TA[k])) / N
            row.append(phase_grid(z, psi))
        res.append(row)
        print('PRN', p, flush=True)
    np.savez_compressed(WORK / 'ss33_phase.npz', prn=REF['prn'], true_peak=REF['true_peak'], phase=np.array(res))


def py():
    import pyr
    lag = np.load(DATA / 'py_energy.npz')['lag']
    acq = acquire(it.load(RAW, FS, 0.3, 0.2, 'i16'))
    x = pyr.load(RAW, FS, 0.3, 11.4, 'i16')
    E, tows = [], []
    for p in PRNS:
        row, tr = [], []
        for a, d, tau in acq[p][:2]:
            d, tau = pyr.fine(x, FS, p, d, tau)
            I, Q, T, PH = pyr.track(x, FS, p, d, tau, 11200)
            tow = pyr.tow(I)[0][0]
            q, i, c = pyr.scan(x, FS, p, T, PH, tow, 3000, 8000, lag)[0]
            row.append([q, c])
            tr.append(tow)
        E.append(row)
        tows.append(tr)
        print('PRN', p, np.round(tr, 3), flush=True)
    np.savez_compressed(WORK / 'ss33_py.npz', ss33=np.array(E), ss33_tow=np.array(tows))


if __name__ == '__main__':
    {'phase': phase, 'py': py}[sys.argv[1]]()
