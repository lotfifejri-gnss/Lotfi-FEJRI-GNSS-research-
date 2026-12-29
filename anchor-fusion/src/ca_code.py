"""GPS C/A codes as +1/-1 chips."""
import numpy as np
dl = [5, 6, 7, 8, 17, 18, 139, 140, 141, 251, 252, 254, 255, 256, 257, 258, 469, 470, 471, 472, 473, 474, 509, 512, 513, 514, 515, 516, 859, 860, 861, 862]

def ca(prn):
    g1 = np.ones(10, int)
    g2 = np.ones(10, int)
    a = []
    q = []
    for _ in range(1023):
        a.append(g1[9])
        q.append(g2[9])
        n1 = g1[2] ^ g1[9]
        n2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1 = np.r_[n1, g1[:-1]]
        g2 = np.r_[n2, g2[:-1]]
    return 1 - 2.0 * (np.array(a) ^ np.roll(q, dl[prn - 1]))
