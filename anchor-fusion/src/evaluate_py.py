"""Fusion with the P(Y) anchor (Table 3). Usage: python evaluate_py.py [inverted prior] [output name]; 0.002 gives the sensitivity check on 600 draws."""
import sys, pickle
import numpy as np, anchorfuse as af
from paths import WORK
if __name__ == '__main__':
    P0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
    PYP = (0.8, round(0.2 - P0, 6), P0)
    NMAX = 600 if P0 != 0.01 else None
    S = af.grid(8)
    R = [pickle.load(open(WORK / f'af_{k}.pkl', 'rb')) for k in (0, 1)]
    R = {k: R[0][k] + R[1][k] for k in R[0]}
    rng = np.random.default_rng(9100)
    T = {}
    P = {}
    CASES = [('L1', 'L1', 'clean'), ('dual', 'dual', 'clean'), ('dual+iono', 'dual+iono', 'clean'), ('seized', 'seized', 'clean'), ('repeater', 'repeater', 'both'), ('dual+iono, forged P(Y)', 'dual+iono', 'both'), ('seized, P(Y) inverted', 'seized', 'inv')]
    for nm, src, py in CASES:
        for mm in (0, 1.0):
            acc = {}
            for D in R[src, mm][:NMAX]:
                e1, e2, has = D['e']
                m = e1 & e2
                d1, d2, o, r = D['d']
                q1, q2, fs, c = D['q']
                t = D['t']
                gps = np.setdiff1d(np.arange(8), c)
                ng = len(gps)
                hA = rng.random(ng) > (1 - af.GF if py == 'inv' else af.GM)
                hF = rng.random(ng) < (af.GF if py == 'clean' else 1 - af.GM)
                k = t[gps] > 0
                h1, h2 = (np.where(k, hA, hF), np.where(k, hF, hA))
                lp = D['lp'].astype(float)
                g = lambda st: (af.twin_ll(e1, e2, has, S, st), af.iono_ll(d1[m], d2[m], o[m], r, S[:, m], st), af.py_ll(h1, h2, S[:, gps], st, PYP))
                a, n = (g(True), g(False))
                ph = af.robust(lp, af.PR['phase'])
                cy = af.cry_ll(q1, q2, fs, S[:, c], True)
                cn = af.cry_ll(q1, q2, fs, S[:, c], False)
                V = dict(civil=ph + a[0] + a[1], py=ph + a[2], civil_py=ph + sum(a), all=ph + sum(a) + cy, civil_crypto=ph + a[0] + a[1] + cy, indep=lp + sum(n), indep_all=lp + sum(n) + cn, nophase=sum(a))
                for kk, v in V.items():
                    x = af.marg(v, S)
                    acc.setdefault(kk, []).append(np.where(t > 0, x, 1 - x))
            for kk, v in acc.items():
                X = np.array(v)
                T[nm, mm, kk] = ((X >= 0.99).mean(), (X <= 0.01).mean(), (X <= 0.01).any(1).mean())
            print(nm, mm, ' '.join((f'{kk}: {100 * T[nm, mm, kk][0]:.1f}/{100 * T[nm, mm, kk][1]:.2f}/{100 * T[nm, mm, kk][2]:.1f}' for kk in acc)), flush=True)
    pickle.dump(T, open(WORK / (sys.argv[2] if len(sys.argv) > 2 else 'py_fusion.pkl'), 'wb'))
    lo = lambda f, n: (lambda L: L[0] - L[-1])(f(af.grid(n)))
    print('P(Y) log odds vs anchors', [round(float(lo(lambda s: af.py_ll(np.ones(m), np.zeros(m), s, True, PYP), m)), 2) for m in range(1, 7)], 'cap', np.log(PYP[0] / PYP[2]).round(2))
