"""Section 6.3: do second-band anchors fail together? Uses data/jammertest_labels.npz.

Labels: 1 authentic, -1 false, 0 between the limits, 9 not observed; axes: satellite, band, second.
"""
import numpy as np

from paths import DATA

Z = np.load(DATA / 'jammertest_labels.npz')


def verdicts(name):
    A = Z[name + '_label']
    both = (abs(A[:, 0]) == 1) & (abs(A[:, 1]) == 1)
    return np.where(both & (A[:, 0] != A[:, 1]), A[:, 1], 0)


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    for name in ('multiband', 'l1only'):
        V = verdicts(name)
        k, r = (V != 0).sum(0), (V == 1).sum(0)
        m = k >= 2
        un = (((r == k) | (r == 0)) & m).sum()
        null = []
        for _ in range(4000):   # shift the verdicts of each satellite along its own disagreement seconds
            W = V.copy()
            for i in range(len(V)):
                j = np.where(V[i] != 0)[0]
                if len(j) > 1:
                    W[i, j] = np.roll(V[i, j], rng.integers(len(j)))
            q = (W == 1).sum(0)
            null.append((((q == k) | (q == 0)) & m).sum())
        print(name, 'second band right', int(r.sum()), 'of', int(k.sum()), '| seconds with several', int(m.sum()),
              'unanimous', int(un), 'all wrong', int(((r == 0) & m).sum()),
              '| shifted: mean', round(np.mean(null), 1), 'share as high', round(np.mean(np.array(null) >= un), 4))
