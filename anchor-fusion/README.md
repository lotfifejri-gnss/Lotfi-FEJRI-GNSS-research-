# Which Set Is Real?

**Naming authentic GNSS signals by weighted fusion of multi-band anchors with common-cause failures**

Lotfi Fejri, December 2026. *Preprint, not peer reviewed.* Read the article: [paper/anchor_fusion.pdf](paper/anchor_fusion.pdf)

Under a spoofing attack, a receiver may track two signals per satellite, one authentic and one false. Consistency tests can split them into two sets but often cannot say which set is authentic. This work combines several kinds of outside evidence ("anchors") in one probability per satellite: a second frequency, the ionospheric delay, message authentication, the encrypted GPS P(Y) component and carrier phase. Each kind may be deceived as a whole, so its weight has a ceiling, however many satellites agree.

## Main results

| Test | Result |
|---|---|
| Simulation, false L1 signal, no authentication, still antenna | 92 % of satellites named correctly with P(Y), 6 % without |
| Simulation, second band seized, three authenticated satellites | proposed fusion 51 % right and 0.04 % wrong (99 % right with P(Y)); independent fusion 85 % wrong |
| Public recording SS-33, eleven spoofed satellites | P(Y) found without a key behind 10 of 11 authentic peaks and 0 of 11 false peaks |

## Limits

- The prior probabilities are engineering judgements. They set the ceilings.
- The simulation shares its probabilities with the method, which favours the method.
- The complete fusion has not been tested on one recording. Its parts were tested separately.
- If P(Y) and the second band are both deceived and nothing is authenticated, 88 % of satellites are named wrongly.
- On SS-33, P(Y) with carrier phase gives a posterior of 0.988, just below the decision threshold of 0.99.

This is research code. Do not use it for navigation or safety decisions.

## Reproduce

Python 3.10 or later with `pip install -r requirements.txt`. The P(Y) search on raw samples also needs `gcc`. Run everything from `src/`. Large intermediate files go to `work/`, or to the folder in the variable `GNSS_WORK`.

Tests on the recordings, from the small files in `data/` (a few minutes):

```
python jammertest_test.py     # Section 6.3
python ss33_phase_test.py     # Section 6.2
python py_test.py             # Section 6.1, after ss33_phase_test.py
```

Simulation (about 20 minutes for each part; the two parts can run in parallel):

```
python simulate.py 0 1000
python simulate.py 1 1000
python evaluate.py                       # Tables 2 and 4
python evaluate_py.py                    # Table 3
python evaluate_py.py 0.002 low.pkl      # lower inverted prior of P(Y)
```

Figures, after all of the above: `python figures.py`. They show the same data as in the article, with simpler labels.

From raw samples (downloads about 2.4 GB of the 40 GB file, then about 20 minutes):

```
python fetch.py "https://zenodo.org/api/records/17249727/files/SS-33%20GPS%20Delayed%20Spoofer%20Injection%20(All%20PRNs%20Spoofed).bin/content" 90 12 ../work/ss33.i16
python raw_ss33.py phase
python raw_ss33.py py
```

## Code

| File | Content |
|---|---|
| `anchorfuse.py` | the method: phase likelihood, anchors, common states, posterior, and the simulator |
| `signals.py` | phase noise, antenna vibration, band-pass filter |
| `simulate.py`, `evaluate.py`, `evaluate_py.py` | Section 5 |
| `ss33_phase_test.py`, `py_test.py`, `jammertest_test.py` | Section 6 |
| `pcode.py`, `pyr.py`, `ptrack.c` | public P code, time of week, keyless P(Y) search |
| `iqtrk.py`, `ca_code.py`, `fetch.py`, `raw_ss33.py` | processing of raw samples |

## Data

See [data/README.md](data/README.md) for sources, licences and what is not included.
