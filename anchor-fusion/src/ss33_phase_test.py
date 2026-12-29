"""Section 6.2: carrier phase of both peaks of eleven satellites in SS-33. Uses data/ss33_phase.npz."""
import pickle, numpy as np, anchorfuse as af
from itertools import combinations
from signals import features, G2
from paths import DATA, WORK
Z = np.load(DATA / 'ss33_phase.npz')
prns = [int(p) for p in Z['prn']]
tr = dict(zip(prns, Z['true_peak'].tolist()))
raw = {(p, j): Z['phase'][i, j] for i, p in enumerate(prns) for j in (0, 1)}
n = 2040
res = {}
t = np.array([1 if tr[p] == 0 else -1 for p in prns])
S = af.grid(11)
for sec in (3, 5, 7, 10.2):
    m = int(sec * 200)
    out = []
    for a in range(0, n - m + 1, m):
        (y1, v1), (y2, v2) = [features(np.array([raw[p, j] for p in prns])[:, a:a + m]) for j in (0, 1)]
        l, f = af.phase_ll(y1, v1 * G2, y2, v2 * G2, None, S, scale=True)
        l2 = np.logaddexp(l, l[::-1])[:1024]
        l2 = l2 - np.logaddexp.reduce(l2)
        s = S[np.argmax(l2)]
        out.append((int(max(np.sum(s == t), np.sum(s == -t))), round(float(np.exp(l2.max())), 5), round(float(f), 2)))
    print(sec, 's (right of 11, posterior of best split, noise factor)', out)
    res[sec] = out
rng = np.random.default_rng(1)

def gap(q):
    q = np.sort(np.logaddexp(q, q[::-1])[:1024])
    return q[-1] - q[-2]

def null(y1, y2, v1, v2, nn):
    o = []
    for _ in range(nn):
        sh = rng.integers(100, y1.shape[1] - 100, 11)
        r = lambda y: np.array([np.roll(a, k) for a, k in zip(y, sh)])
        o.append(gap(af.phase_ll(r(y1), v1 * G2, r(y2), v2 * G2, None, S, scale=True)[0]))
    return np.array(o)
top = null(y1, y2, v1, v2, 2000)
g0 = gap(l)
print('log gap best to second split: real', g0.round(2), 'shifted 50/95/99/100 %', np.percentile(top, [50, 95, 99, 100]).round(2), 'share above real', np.mean(top >= g0))
c = np.percentile(top, 99) / np.log(99)
print('calibration divisor', c.round(2))
l = l / c
l2 = np.logaddexp(l, l[::-1])[:1024]
print('calibrated posterior of best split', np.exp(l2.max() - np.logaddexp.reduce(l2)).round(4))
res['gap'] = (g0, top, c)
for sec in (5, 7):
    m = int(sec * 200)
    for a in range(0, n - m + 1, m):
        (z1, w1), (z2, w2) = [features(np.array([raw[p, j] for p in prns])[:, a:a + m]) for j in (0, 1)]
        q = af.phase_ll(z1, w1 * G2, z2, w2 * G2, None, S, scale=True)[0] / c
        q2 = np.logaddexp(q, q[::-1])[:1024]
        s_ = S[np.argmax(q2)]
        print(sec, 's calibrated posterior', np.exp(q2.max() - np.logaddexp.reduce(q2)).round(3), 'right', max(np.sum(s_ == t), np.sum(s_ == -t)))
P = af.robust(l, af.PR['phase'])

def post(idx, wrong=()):
    idx = list(idx)
    q1 = np.array([t[i] == 1 for i in idx])
    q2 = ~q1
    for w in wrong:
        j = idx.index(w)
        q1[j], q2[j] = (q2[j], q1[j])
    x = af.marg(P + af.cry_ll(q1, q2, np.ones(len(idx)), S[:, idx]), S)
    return np.where(t > 0, x, 1 - x)
for k in (0, 1, 2, 3):
    R = np.array([post(c) for c in combinations(range(11), k)]) if k else np.array([af.marg(P, S)])
    print('anchors', k, 'choices', len(R), 'min/median posterior', R.min().round(4), np.median(R).round(4), 'all 11 declared right', np.mean((R >= 0.99).all(1)).round(3))
    res['anch', k] = R
R = np.array([post(c, (c[j],)) for c in combinations(range(11), 3) for j in range(3)])
print('3 anchors, one wrong: any declared wrong', np.mean((R <= 0.01).any(1)), 'share of satellites declared right', np.mean(R >= 0.99).round(3), 'median', np.median(R).round(4))
res['wrong'] = R
res['l'] = l
pickle.dump(res, open(WORK / 'ss33_phase_test.pkl', 'wb'))
