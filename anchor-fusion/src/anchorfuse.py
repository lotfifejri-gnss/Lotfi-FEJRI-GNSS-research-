"""Weighted fusion of anchors with common-cause states, on top of a phase likelihood over all 2^n peak assignments.
s_i=+1: peak 1 of satellite i is authentic. All log-likelihoods are vectors over the 2^n assignments."""
import numpy as np, signals as tp, signals as sg
from signals import features, RHO2, G2
from scipy.special import logsumexp
RB = 1575.42 / 1176.45
ALPHA = 0.01
PR = dict(twin=(0.6, 0.35, 0.05), iono=(0.6, 0.38, 0.02), cry=(0.95, 0.0485, 0.0005, 0.001), phase=(0.998, 0.001, 0.001))
PM, PC, PV, PO, W, SD = (0.05, 0.001, 0.01, 0.01, 100.0, 1.4)

def grid(n):
    return 1 - 2 * (np.arange(2 ** n)[:, None] >> np.arange(n) & 1)
KAP = np.r_[0, 10 ** np.arange(-4, -0.9, 0.35)]
TAU = np.r_[0, 10 ** np.arange(-4, -0.9, 0.35)]

def phase_ll(y1, v1, y2, v2, U, S, scale=False, M_=None):
    """marginal likelihood of all 2n phases: one free common phase; false signals share an extra phase N(0,kappa^2);
    authentic ones add U p with p ~ N(0,tau^2 I); averaged over a grid of kappa and tau. tau=0 makes s and -s equal."""
    n, M = y1.shape
    Y = np.r_[y1, y2]
    w = 1 / np.r_[v1, v2]
    W = np.diag(w) - np.outer(w, w) / w.sum()
    C = Y @ Y.T
    f = 1.0
    A = np.concatenate([S > 0, S < 0], 1).astype(float)
    q = 0 if U is None else 3
    D = np.empty((len(S), 2 * n, 1 + q))
    D[:, :, 0] = 1 - A
    if q:
        D[:, :, 1:] = A[:, :, None] * np.r_[U, U][None]
    WD = np.einsum('ij,kjb->kib', W, D)
    N = np.einsum('kia,kib->kab', D, WD)
    Q = np.einsum('kia,ij,kjb->kab', WD, C, WD)
    if scale:
        x = np.sum(W * C) - np.einsum('kab,kba->k', np.linalg.inv(N), Q)
        f = max(1.0, x.min() / (M * (2 * n - 2 - q)))
    g = []
    for k in KAP:
        for t in TAU if q else TAU[:1]:
            L = np.r_[k, np.full(q, t)]
            K = np.eye(1 + q) + L[:, None] * N / f * L
            g.append((np.einsum('kab,kba->k', np.linalg.inv(K), L[:, None] * Q / f * L) - M * np.linalg.slogdet(K)[1]) / (2 * RHO2))
    return (logsumexp(np.array(g), axis=0) - np.log(len(g)), f)

def robust(l, p):
    """discounted phase evidence: with probability p[1] it says nothing, with p[2] it names the sets the wrong way round"""
    l = l - logsumexp(l)
    return np.logaddexp(np.logaddexp(np.log(p[0]) + l, np.log(p[2]) + l[::-1]), np.log(p[1] / len(l)))

def twin_ll(e1, e2, has, S, states=True):
    """e1,e2: does peak 1 / peak 2 have a companion on the second frequency"""
    g = np.where(S > 0, e1, e2)[:, has].astype(bool)
    f = np.where(S > 0, e2, e1)[:, has].astype(bool)
    lp = lambda x, p: np.log(np.where(x, p, 1 - p)).sum(1)
    c = lp(g, 1 - PM) + lp(f, PC)
    u = lp(g, 1 - PM) + lp(f, 1 - PM)
    r = lp(g, PC) + lp(f, 1 - PM)
    return logsumexp(np.c_[c, u, r] + np.log(PR['twin']), axis=1) if states else c

def iono_ll(d1, d2, o, rng_a, S, states=True):
    """d: code delay difference between bands of each peak (satellites with both pairs only), o: obliquity"""
    m = len(o)
    if m < 3:
        return np.zeros(len(S))
    x = o - o.mean()
    Sx = x @ x

    def chi(D):
        D = D - D.mean(1, keepdims=True)
        a = D @ x / Sx
        return ((D - a[:, None] * x) ** 2).sum(1) / SD ** 2 + Sx * (a - np.clip(a, *rng_a)) ** 2 / SD ** 2
    c = -chi(np.where(S > 0, d1, d2)) / 2
    r = -chi(np.where(S > 0, d2, d1)) / 2
    u = np.full(len(S), -m * np.log(W / (SD * np.sqrt(2 * np.pi))))
    return logsumexp(np.c_[c, u, r] + np.log(PR['iono']), axis=1) if states else c

def cry_ll(q1, q2, first, S, states=True):
    """q1,q2: message/code authentication passed; first: +1 if peak 1 arrives first"""
    if len(q1) == 0:
        return np.zeros(len(S))
    g = np.where(S > 0, q1, q2).astype(bool)
    f = np.where(S > 0, q2, q1).astype(bool)
    early = S * first > 0
    lp = lambda x, p: np.log(np.where(x, p, 1 - p)).sum(1)
    h = len(q1) * np.log(0.5)
    c = lp(g, 1 - PV) + lp(f, PV) + h
    rp = lp(g, 1 - PV) + lp(f, 1 - PV) + lp(early, 1 - PO)
    ri = lp(g, 1 - PV) + lp(f, 1 - PV) + lp(early, PO)
    i = lp(g, PV) + lp(f, 1 - PV) + h
    return logsumexp(np.c_[c, rp, ri, i] + np.log(PR['cry']), axis=1) if states else c

def marg(L, S):
    p = np.exp(L - logsumexp(L))
    return p @ (S > 0)

def ob(el):
    return 1 / np.sqrt(1 - (6371 * np.cos(el) / 6721) ** 2)

def draw(rng, att, mm, ncry, n=8, n2=6, T=20, q=None):
    N = int(T * 1000)
    el = np.arcsin(rng.uniform(np.sin(np.radians(10)), 1, n))
    U = sg.dirs(np.c_[rng.uniform(0, 360, n), np.degrees(el)])
    p = np.array([tp.colored(rng, N, 0.001, 3, 0.5, 30, (2, 30, mm * 0.001)) for _ in range(3)]) if mm else np.zeros((3, N))
    a = rng.uniform(0, 6.28)
    us = np.array([np.sin(a) * 0.98, np.cos(a) * 0.98, -0.2])
    if q is None:
        q = 0 if att == 'repeater' else 10 ** rng.uniform(-1.5, 0)
    rx = tp.osc(rng, N, -50)
    tx = tp.osc(rng, N, -50 + 20 * np.log10(q)) if q else 0 * rx
    A = U @ p / tp.lam + rx
    F = np.repeat((us @ p / tp.lam + tx + rx)[None], n, 0)
    ca = rng.uniform(38, 48, n)
    cf = ca + rng.uniform(-3, 8) + rng.normal(0, 1.5, n)
    has = np.zeros(n, bool)
    has[rng.permutation(n)[:n2]] = 1
    f = lambda X, c, k: X.reshape(n, -1, 5).mean(2) + k * rng.normal(size=(n, N // 5)) * np.sqrt(1 / (2 * 10 ** (c / 10) * 0.005) * (1 + 1 / (2 * 10 ** (c / 10) * 0.005)))[:, None] / 2 / np.pi
    eA = has & (rng.random(n) > (1.0 if att == 'seized' else PM))
    eF = has & (rng.random(n) < PC if att == 'L1' else rng.random(n) > PM)
    ch = []
    for X, c, e in ((A, ca, eA), (F, cf, eF)):
        y, v = features(f(X, c, 1))
        z, w = features(f(X, c + rng.normal(2, 1.5, n), RB))
        v = v * G2
        w = np.where(e, w * G2, np.inf)
        ch.append(((y / v[:, None] + z / w[:, None]) / (1 / v + 1 / w)[:, None], 1 / (1 / v + 1 / w), y, v))
    o = ob(el)
    I = rng.uniform(1, 8) * 0.793
    aref = I * np.clip(1 + 0.3 * rng.normal(), 0.45, 1.9)
    aF = {'L1': 0, 'dual': 0, 'dual+iono': I * rng.uniform(0.6, 1.4), 'seized': I * rng.uniform(0.6, 1.4), 'repeater': I}[att]
    dA = I * o + rng.normal(0, SD, n)
    dF = aF * o + rng.uniform(-5, 5) + rng.normal(0, SD, n)
    c = rng.permutation(n)[:ncry]
    qA = rng.random(ncry) > PV
    qF = rng.random(ncry) < (1 - PV if att == 'repeater' else PV)
    fst = np.where(rng.random(ncry) < PO, -1, 1) if att == 'repeater' else np.where(rng.random(ncry) < 0.5, -1, 1)
    sw = np.where(rng.random(n) < 0.5, -1, 1)
    k = sw > 0
    pick = lambda x, y: (np.where(k[:, None] if np.ndim(x) == 2 else k, x, y), np.where(k[:, None] if np.ndim(x) == 2 else k, y, x))
    y1, y2 = pick(ch[0][0], ch[1][0])
    v1, v2 = pick(ch[0][1], ch[1][1])
    z1, z2 = pick(ch[0][2], ch[1][2])
    w1, w2 = pick(ch[0][3], ch[1][3])
    e1, e2 = pick(eA, eF)
    d1, d2 = pick(dA, dF)
    q1, q2 = (np.where(k[c], qA, qF), np.where(k[c], qF, qA))
    return dict(U=U, y=(y1, v1, y2, v2), y0=(z1, w1, z2, w2), e=(e1, e2, has), d=(d1, d2, o, (0.4 * aref, 1.7 * aref)), q=(q1, q2, fst * sw[c], c), t=sw)
ATT = ('L1', 'dual', 'dual+iono', 'seized', 'repeater')

def parts(D, S):
    """everything the fusion needs, without the phase series"""
    lp = phase_ll(*D['y'], D['U'], S)[0]
    l1 = phase_ll(*D['y0'], D['U'], S)[0]
    return dict(lp=lp.astype(np.float32), l1=l1.astype(np.float32), **{k: D[k] for k in 'edqt'})
PYP = (0.8, 0.19, 0.01)
GM, GF = (0.05, 0.01)

def py_ll(h1, h2, S, states=True, pr=PYP):
    if len(h1) == 0:
        return np.zeros(len(S))
    g = np.where(S > 0, h1, h2).astype(bool)
    f = np.where(S > 0, h2, h1).astype(bool)
    lp = lambda x, p: np.log(np.where(x, p, 1 - p)).sum(1)
    c = lp(g, 1 - GM) + lp(f, GF)
    u = lp(g, 1 - GM) + lp(f, 1 - GM)
    i = lp(g, GF) + lp(f, 1 - GM)
    return logsumexp(np.c_[c, u, i] + np.log(pr), axis=1) if states else c
