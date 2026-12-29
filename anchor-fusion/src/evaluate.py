"""Fusion rules without P(Y): Table 2, Table 4 and the error counts of Section 5. Needs both parts of simulate.py."""
import sys, pickle, copy
from paths import WORK, DATA, RESULTS
import numpy as np, copy, anchorfuse as af
S = af.grid(8)
R = [pickle.load(open(WORK / f'af_{k}.pkl', 'rb')) for k in (0, 1)]
R = {k: R[0][k] + R[1][k] for k in R[0]}
PR0 = copy.deepcopy(af.PR)

def run(D, nc, methods):
    """posterior marginals, >.5 = right"""
    e1, e2, has = D['e']
    m = e1 & e2
    d1, d2, o, r = D['d']
    q1, q2, fs, c = [x[:nc] for x in D['q']]
    t = D['t']
    g = lambda st: (af.twin_ll(e1, e2, has, S, st), af.iono_ll(d1[m], d2[m], o[m], r, S[:, m], st), af.cry_ll(q1, q2, fs, S[:, c], st))
    out = {}
    lp, l1 = (D['lp'].astype(float), D['l1'].astype(float))
    for k in methods:
        if k == 'fused':
            x = af.marg(af.robust(lp, af.PR['phase']) + sum(g(True)), S)
        elif k == 'fusedL1':
            x = af.marg(af.robust(l1, af.PR['phase']) + sum(g(True)), S)
        elif k == 'indep':
            x = af.marg(lp + sum(g(False)), S)
        elif k == 'nophase':
            x = af.marg(sum(g(True)), S)
        elif k == 'phase':
            x = af.marg(af.robust(lp, af.PR['phase']), S)
        elif k == 'majority':
            s = S[np.argmax(np.logaddexp(lp, lp[::-1]))]
            v = np.sum(s * (e1.astype(int) - e2)) + np.sum(s[c] * (q1.astype(int) - q2))
            x = np.where(s * np.sign(v) > 0, 1.0, 0.0) if v else np.full(8, 0.5)
        out[k] = np.where(t > 0, x, 1 - x)
    return out

def score(X, a=0.01):
    X = np.array(X)
    return ((X >= 1 - a).mean(), (X <= a).mean(), (X <= a).any(1).mean())
if __name__ == '__main__':
    MT = ('fused', 'fusedL1', 'indep', 'majority', 'nophase', 'phase')
    T = {}
    P = {}
    for key in R:
        for nc in (0, 1, 2, 3):
            Z = [run(D, nc, MT if nc in (0, 3) else ('fused', 'indep', 'nophase')) for D in R[key]]
            P[key, nc] = {k: np.array([z[k] for z in Z]) for k in Z[0]}
            for k in Z[0]:
                T[key, nc, k] = score(P[key, nc][k])
            if nc in (0, 3):
                print(key, 'nc', nc, ' '.join((f'{k}: {T[key, nc, k][0]:.3f}/{T[key, nc, k][1]:.4f}/{T[key, nc, k][2]:.4f}' for k in Z[0])), flush=True)
    N = len(R['L1', 0])
    print('draws per condition', N)
    tot = [v['fused'] for v in P.values()]
    print('fused, all', sum((len(x) for x in tot)), 'any wrong', sum(((x <= 0.01).any(1).sum() for x in tot)), {k: int((v['fused'] <= 0.01).any(1).sum()) for k, v in P.items() if (v['fused'] <= 0.01).any()}, 'below .05 threshold wrong', sum(((x <= 0.05).any(1).sum() for x in tot)))
    print('calibration of fused: posterior bin, share right')
    x = np.concatenate([v['fused'].ravel() for v in P.values()])
    c = np.maximum(x, 1 - x)
    ok = x > 0.5
    for lo, hi in ((0.5, 0.7), (0.7, 0.9), (0.9, 0.99), (0.99, 0.999), (0.999, 1.01)):
        i = (c >= lo) & (c < hi)
        print('  ', lo, hi, int(i.sum()), round(ok[i].mean(), 4), 'mean posterior', round(c[i].mean(), 4))
    for key in R:
        print(key, 'authenticated sats 0..3, fused right/draws with a wrong one:', [(round(T[key, n, 'fused'][0], 3), round(T[key, n, 'fused'][2], 4)) for n in range(4)], 'no phase', [round(T[key, n, 'nophase'][0], 3) for n in range(4)])
    print('sensitivity to inverted-state priors')
    SE = {}
    for f in (0.2, 1, 5):
        af.PR = copy.deepcopy(PR0)
        for k, i, j in (('twin', 2, 0), ('iono', 2, 0), ('cry', 3, 0), ('cry', 2, 1), ('phase', 2, 0)):
            q = list(af.PR[k])
            d = q[i] * (f - 1)
            q[i] += d
            q[j] -= d
            af.PR[k] = tuple(q)
        for key in R:
            for nc in (0, 3):
                X = np.array([run(D, nc, ('fused',))['fused'] for D in R[key][:600]])
                SE[f, key, nc] = score(X)
        print(f, {(k[1], k[2]): (round(v[0], 3), round(v[2], 4)) for k, v in SE.items() if k[0] == f}, flush=True)
    af.PR = PR0
    pickle.dump((T, P, SE), open(WORK / 'evaluate.pkl', 'wb'))
