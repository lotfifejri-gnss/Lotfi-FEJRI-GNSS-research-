"""Section 6.1: P(Y) energy behind authentic and false peaks, and its fusion with the carrier phase.

Uses data/py_energy.npz and work/ss33_phase_test.pkl (run ss33_phase_test.py first).
"""
import pickle

import numpy as np

import anchorfuse as af
from paths import DATA, WORK

Z = np.load(DATA / 'py_energy.npz')
LAG = Z['lag']
ZERO = int(np.flatnonzero(LAG == 0)[0])


def sigma(q, c):
    """q: mean square of the 20-chip sums per lag, c: their number. Energy above the level at lags of 30 to 60 chips, in standard deviations of the noise."""
    b = q[abs(LAG) >= 30].mean()
    return (q - b) / (b * np.sqrt(2 / c))


def ss33_sigma():
    return np.array([[sigma(*peak) for peak in sat] for sat in Z['ss33']])   # satellite, peak, lag


if __name__ == '__main__':
    print('rooftop, two windows of 1 s:')
    for p, w in zip(Z['rooftop_prn'], Z['rooftop']):
        print('  PRN', p, [round(float(sigma(*x)[ZERO]), 1) for x in w])
    s = ss33_sigma()[:, :, ZERO]
    k = Z['ss33_true_peak']
    i = np.arange(len(k))
    print('SS-33, 5 s:')
    for p, a, b in zip(Z['ss33_prn'], s[i, k], s[i, 1 - k]):
        print(f'  PRN {p:2d}  authentic {a:6.1f}  false {b:5.1f}')
    h = s >= 5
    print('above 5 sigma: authentic', int(h[i, k].sum()), 'false', int(h[i, 1 - k].sum()), 'of', len(k))
    l = pickle.load(open(WORK / 'ss33_phase_test.pkl', 'rb'))['l']
    S = af.grid(11)
    t = np.where(k == 0, 1, -1)
    P = af.robust(l, af.PR['phase'])
    for prior in ((.80, .19, .01), (.80, .198, .002)):
        x = af.marg(P + af.py_ll(h[:, 0], h[:, 1], S, True, prior), S)
        x = np.where(t > 0, x, 1 - x)
        print('inverted prior', prior[2], 'posterior of the right name, min and max:', round(x.min(), 4), round(x.max(), 4))
