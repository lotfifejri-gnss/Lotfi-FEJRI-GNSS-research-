"""GPS P code (IS-GPS-200): P_i(t)=X1(t) xor X2(t-i)"""
import numpy as np

def lfsr(taps, init, n):
    r = [int(c) for c in init[::-1]]
    o = np.empty(n, np.uint8)
    for k in range(n):
        o[k] = r[11]
        f = 0
        for t in taps:
            f ^= r[t - 1]
        r = [f] + r[:11]
    return o
N1 = 15345000
N2 = 15345037

def build():
    a = lfsr((6, 8, 11, 12), '001001001000', 4092)
    b = lfsr((1, 2, 5, 8, 9, 10, 11, 12), '010101010100', 4093)
    c = lfsr((1, 3, 4, 5, 7, 8, 9, 10, 11, 12), '100100100101', 4092)
    d = lfsr((2, 3, 4, 8, 9, 12), '010101010100', 4093)
    X1 = np.tile(a, 3750) ^ np.r_[np.tile(b, 3749), np.full(343, b[-1], np.uint8)]
    X2 = np.r_[np.tile(c, 3750) ^ np.r_[np.tile(d, 3749), np.full(343, d[-1], np.uint8)], np.full(37, c[-1] ^ d[-1], np.uint8)]
    return (X1, X2)

def chips(X1, X2, prn, n0, n):
    """+-1 chips n0..n0+n-1 counted from the start of the GPS week"""
    k = n0 + np.arange(n, dtype=np.int64)
    return 1 - 2 * (X1[k % N1] ^ X2[(k - prn) % N2]).astype(np.int8)
