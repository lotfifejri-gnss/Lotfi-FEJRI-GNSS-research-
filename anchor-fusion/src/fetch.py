"""Stream part of recording SS-33 from Zenodo (50 MS/s, big-endian int16 I,Q) and keep it at 12.5 MS/s.

Usage: python fetch.py URL START_S DURATION_S OUTPUT [THREADS]
The article uses START 90 s, DURATION 12 s. The full file is 40 GB; this downloads about 2.4 GB.
"""
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import firwin, upfirdn

url, t0, T, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 4
fs = 50_000_000
h = firwin(97, 6.0e6, fs=fs).astype(np.float32)
D = 4
seg = fs // 5
n = int(round(T * 5))
O = np.memmap(out, dtype='<i2', mode='w+', shape=(n * seg // D * 2,))


def job(i):
    k = seg + 192
    p = (int(t0 * fs) + i * seg - 96) * 4
    e = p + k * 4 - 1
    buf = bytearray()
    for _ in range(12):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers={'Range': f'bytes={p + len(buf)}-{e}'}), timeout=60)
            assert r.status == 206
            while len(buf) < k * 4:
                c = r.read(1 << 20)
                if not c:
                    raise IOError('short read')
                buf += c
            break
        except Exception as ex:
            print('retry', i, repr(ex)[:80], flush=True)
            time.sleep(4)
    if len(buf) < k * 4:
        raise RuntimeError(f'segment {i} could not be downloaded')
    v = np.frombuffer(bytes(buf), '>i2').astype(np.float32)
    x = v[::2] + 1j * v[1::2]
    y = upfirdn(h, x, 1, 1)[48:48 + len(x)][96:96 + seg:D]
    q = np.empty(2 * len(y), '<i2')
    q[::2] = np.round(y.real * 64).clip(-32000, 32000)
    q[1::2] = np.round(y.imag * 64).clip(-32000, 32000)
    O[i * len(q):(i + 1) * len(q)] = q
    O.flush()


with ThreadPoolExecutor(threads) as ex:
    list(ex.map(job, range(n)))
print('done')
