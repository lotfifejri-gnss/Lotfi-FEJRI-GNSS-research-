"""Draw the five figures of the article into results/. Run the other scripts first (see README)."""
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import anchorfuse as af
from jammertest_test import Z as JT, verdicts
from paths import RESULTS, WORK
from py_test import LAG, Z as PY, ZERO, ss33_sigma

BLUE, ORANGE, DARK, GREY = '#0072B2', '#D55E00', '#333333', '#E4E4E4'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 8, 'legend.frameon': False, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})


def letters(ax):
    for a, c in zip(ax, 'ab'):
        a.text(-.18, 1.02, c, transform=a.transAxes, fontweight='bold', fontsize=10)


def save(fig, name):
    fig.savefig(RESULTS / f'{name}.pdf')
    plt.close(fig)


def odds(f, n):
    L = f(af.grid(n))
    return L[0] - L[-1]


def second_band(m, states):
    return odds(lambda S: af.twin_ll(np.ones(m, bool), np.zeros(m, bool), np.ones(m, bool), S, states), m)


def authentication(m, states):
    return odds(lambda S: af.cry_ll(np.ones(m, bool), np.zeros(m, bool), np.ones(m), S, states), m)


def fusion():
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.65), layout='constrained')
    m = np.arange(1, 9)
    ax[0].plot(m, [second_band(k, False) for k in m], '--s', c=ORANGE, ms=3.5, label='second band, independent')
    ax[0].plot(m, [authentication(k, True) for k in m], '-^', c=DARK, ms=4, label='authentication, common states')
    ax[0].plot(m, [second_band(k, True) for k in m], '-o', c=BLUE, ms=3.5, label='second band, common states')
    ax[0].axhline(np.log(99), c='#888', lw=.8, ls=':', label='decision threshold')
    ax[0].set(ylim=(0, 22), xlabel='Agreeing anchors of one kind', ylabel='Log odds for the set', xticks=m)
    ax[0].legend(fontsize=7)
    k = np.arange(12)
    for st, c, ls, lab in ((False, ORANGE, '--s', 'independent'), (True, BLUE, '-o', 'common states')):
        ax[1].plot(k, [(authentication(i, st) if i else 0) - second_band(6, st) for i in k], ls, c=c, ms=3.5, label=lab)
    ax[1].axhline(0, c='#444', lw=.7)
    ax[1].set(xlabel='Authenticated satellites that point right', ylabel='Log odds for the true set')
    ax[1].legend(fontsize=7)
    letters(ax)
    save(fig, 'fusion')


def outcomes():
    T = pickle.load(open(WORK / 'evaluate.pkl', 'rb'))[0]
    TP = pickle.load(open(WORK / 'py_fusion.pkl', 'rb'))
    rules = [('majority', 'majority vote'), ('indep', 'independent'), ('nophase', 'anchors, no phase'),
             ('fused', 'proposed'), ('py', 'proposed + P(Y)')]
    title = {'L1': 'false L1 only', 'dual': 'false L1 and\nsecond band', 'dual+iono': 'same, with\nionosphere',
             'seized': 'second band\nseized', 'repeater': 'repeater'}
    fig, ax = plt.subplots(2, 5, figsize=(6.2, 3.75), sharex=True, sharey=True, layout='constrained')
    for i, nc in enumerate((0, 3)):
        for j, att in enumerate(af.ATT):
            a = ax[i, j]
            for y, (rule, _) in enumerate(rules[::-1]):
                r, w, _d = TP[att, 0, 'civil_py' if nc == 0 else 'all'] if rule == 'py' else T[(att, 0), nc, rule]
                a.barh(y, 100 * r, color=BLUE, height=.68)
                a.barh(y, 100 * (1 - r - w), left=100 * r, color=GREY, height=.68)
                a.barh(y, 100 * w, left=100 * (1 - w), color=ORANGE, height=.68, hatch='////', edgecolor='white', lw=0)
            a.set(xlim=(0, 100), xticks=[0, 50, 100], yticks=range(5))
            a.set_yticklabels([n for _, n in rules[::-1]])
            if i == 0:
                a.set_title(title[att], fontsize=8)
    ax[0, 0].set_ylabel('No authenticated\nsatellite', fontsize=8)
    ax[1, 0].set_ylabel('Three authenticated\nsatellites', fontsize=8)
    ax[1, 2].set_xlabel('Share of satellites (%)')
    fig.legend(handles=[Patch(color=BLUE, label='named right'), Patch(color=GREY, label='undecided'),
                        Patch(facecolor=ORANGE, hatch='////', edgecolor='white', label='named wrong')],
               loc='outside lower center', ncols=3)
    save(fig, 'outcomes')


def py_real():
    z, k, n = ss33_sigma(), PY['ss33_true_peak'], len(PY['ss33_prn'])
    i = np.arange(n)
    m = abs(LAG) <= 4
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7), layout='constrained', width_ratios=[1, 1.35])
    ax[0].plot(LAG[m], z[i, k][:, m].mean(0), c=BLUE)
    ax[0].plot(LAG[m], z[i, 1 - k][:, m].mean(0), '--', c=ORANGE)
    ax[0].set(xlabel='Lag to C/A peak (P chips)', ylabel=r'P(Y) energy ($\sigma$)')
    ax[1].plot(i, z[i, k, ZERO], 'o', c=BLUE, ms=4.5, label='true peak')
    ax[1].plot(i, z[i, 1 - k, ZERO], 'x', c=ORANGE, ms=4, label='false peak')
    ax[1].set_yscale('symlog', linthresh=5, linscale=.8)
    ax[1].axhline(5, c='#666', ls=':', lw=.8)
    ax[1].set(xticks=i, xticklabels=PY['ss33_prn'], xlabel='GPS satellite (PRN)', yticks=[0, 5, 10, 30, 100], ylim=(-3.5, 220))
    ax[1].set_yticklabels(['0', '5', '10', '30', '100'])
    fig.legend(loc='outside upper right', ncols=2)
    letters(ax)
    save(fig, 'py_real')


def real_sort():
    R = pickle.load(open(WORK / 'ss33_phase_test.pkl', 'rb'))
    gap, shifted, _ = R['gap']
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), layout='constrained')
    ax[0].hist(shifted, bins=np.arange(0, 64, 2), color='#B5B5B5')
    ax[0].set_yscale('log')
    ax[0].axvline(gap, c=BLUE, lw=1.6, label='real recording')
    ax[0].set(xlabel='Log gap, best to second-best split', ylabel='Shifted copies')
    ax[0].legend(fontsize=7)
    rng = np.random.default_rng(0)
    for i, d in enumerate((R['anch', 1], R['anch', 2], R['anch', 3], R['wrong'])):
        v = np.sort(d.ravel())
        v = v[np.linspace(0, len(v) - 1, min(len(v), 121)).astype(int)]
        ax[1].plot(i + rng.uniform(-.2, .2, len(v)), v, 'o', ms=2, c=BLUE if i < 3 else ORANGE, alpha=.45, mew=0)
        ax[1].plot([i - .3, i + .3], [np.median(d)] * 2, c=DARK, lw=1.6)
    for y in (.01, .99):
        ax[1].axhline(y, c='#666', ls=':', lw=.8)
    ax[1].set(xticks=range(4), xticklabels=['1', '2', '3', '3, one\nwrong'], ylim=(-.04, 1.06),
              xlabel='Authenticated satellites', ylabel='Posterior of the right name')
    letters(ax)
    save(fig, 'real_sort')


def real_bands():
    V, sats, t = verdicts('multiband'), JT['multiband_sat'], JT['multiband_time']
    t = (t - t[0]) / 60
    keep = [i for i in range(len(V)) if V[i].any()][::-1]
    fig, ax = plt.subplots(figsize=(6.2, 2.5), layout='constrained')
    for y, i in enumerate(keep):
        for sign, c, mk in ((1, BLUE, '|'), (-1, ORANGE, 'x')):
            j = V[i] == sign
            ax.plot(t[j], np.full(j.sum(), y), mk, c=c, ms=6 if mk == '|' else 4,
                    label={1: 'second band true', -1: 'second band false'}[sign] if y == 0 else None)
    for g in np.where(np.diff(t) > 1)[0]:
        ax.axvspan(t[g], t[g + 1], color='#EFEFEF', lw=0)
    ax.set(yticks=range(len(keep)), yticklabels=sats[keep], xlabel='Minutes since the start of the attack')
    fig.legend(loc='outside upper center', ncols=2)
    save(fig, 'real_bands')


if __name__ == '__main__':
    for f in (fusion, outcomes, py_real, real_sort, real_bands):
        f()
