# Derived data

No raw recording is stored here. All three files were computed from public datasets.

| File | Content | Source | Licence of the source |
|---|---|---|---|
| `ss33_phase.npz` | carrier phase (cycles, 5 ms) of both peaks of eleven satellites, and which peak is authentic | [Tuni2025, SS-33](https://doi.org/10.5281/zenodo.17249727) | CC BY 4.0 |
| `py_energy.npz` | P(Y) energy against lag, for SS-33 and a rooftop recording | SS-33 and [A. Grenier, GNSS RF Recordings Dataset](https://doi.org/10.5281/zenodo.13683670) | CC BY 4.0 |
| `jammertest_labels.npz` | true/false label of each pseudorange, per satellite, band and second | [Sayyaf, Ortiz and Renaudin, JammerTest 2024](https://doi.org/10.5281/zenodo.15911589) | GPL-3.0-or-later |

Not included: the script that labelled the JammerTest pseudoranges (comparison with a BeiDou-only position and clock solution, limits of 25 and 120 m), the script that found the authentic peaks of SS-33 from samples taken before the attack, and the short script that ran `pyr.py` on the rooftop recording.
