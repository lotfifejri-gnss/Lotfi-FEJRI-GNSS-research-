"""Monte-Carlo draws of Section 5. Usage: python simulate.py PART DRAWS   (the article uses parts 0 and 1 with 1000 draws each)."""
import sys, pickle, numpy as np
from paths import WORK
from anchorfuse import *
if __name__ == '__main__':
    k, nd = (int(sys.argv[1]), int(sys.argv[2]))
    rng = np.random.default_rng(7100 + k)
    S = grid(8)
    out = {}
    for att in ATT:
        for mm in (0, 1.0):
            out[att, mm] = [parts(draw(rng, att, mm, 3), S) for _ in range(nd)]
            with open(WORK / f'af_{k}.pkl', 'wb') as f:
                pickle.dump(out, f)
            print(att, mm, flush=True)
