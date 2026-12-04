"""PRD Fig. 29: uncertainty budget of the half differences of the v2 headline delta map (step 05 section 5.3 run by final_delta.py;
numbers parsed from processed_data/complete_analysis_v3/logs/final_delta.log, where the table is printed -- final_delta_v1.pkl does not
store it).  stat = row bootstrap; structure = 6.4 mm block bootstrap beyond stat; calibration = rms deviation of the alternative scan
calibrations; pile-up = half of its effect; estimator = rms deviation of other estimators; total = quadrature sum.
(a) the terms as bars; (b) the values with stat-only and total errors."""
import re, numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; LOG = REPO + '/processed_data/complete_analysis_v3/logs/final_delta.log'
OUT = REPO + '/paper_figures/v3/prd/prd_29_uncertainty_budget'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
lines = open(LOG).read().splitlines(); i0 = next(i for i, l in enumerate(lines) if l.startswith('uncertainty budget'))
cols = lines[i0 + 1].split(); rows = []
for l in lines[i0 + 3:i0 + 7]:
    mm = re.match(r'(.+?)\s+([+-]\d.*)$', l); rows.append([mm.group(1).strip()] + [float(v) for v in mm.group(2).split()])
T = pd.DataFrame(rows, columns=['quantity'] + cols).set_index('quantity'); print(T.to_string())
assert np.allclose(T.total, np.sqrt(T.stat ** 2 + T.structure ** 2 + T.syst ** 2), atol=0.02)
Q = ['left - right', 'top - bottom', 'left - right, top half', 'left - right, bottom half']
QL = ['bare − Au', 'top − bottom', 'bare − Au, top half', 'bare − Au, bottom half']
TERMS = [('stat', 'statistical', '#3d7bbf'), ('structure', 'structure', '#a9c6e8'), ('calibration', 'calibration', '#e0a526'),
         ('pile-up', 'pile-up', '#5fa777'), ('estimator', 'estimator', '#8d99ae'), ('total', 'total', '#2b2d42')]
fig = plt.figure(figsize=(COL2, 2.5))
a = fig.add_axes([0.15, 0.15, 0.40, 0.80]); hb = 0.13
for j, (c, nm, col) in enumerate(TERMS):
    yy = np.arange(len(Q)) + (j - 2.5) * hb
    a.barh(yy, T.loc[Q, c], height=hb * 0.9, color=col, label=nm, lw=0)
a.set_yticks(np.arange(len(Q))); a.set_yticklabels(QL); a.invert_yaxis(); a.tick_params(left=False, right=False)
a.set_xlabel(r'uncertainty ($10^{-5}$ of $\delta$)', labelpad=1); a.set_xlim(0, 6.5); a.legend(loc='center right', fontsize=6, ncol=1, handlelength=1)
lo, hi = a.get_xlim(); a2 = a.twiny(); a2.set_xlim(lo * 1e-5 * EV_PER_DELTA * 1e13, hi * 1e-5 * EV_PER_DELTA * 1e13); a2.set_xlabel(r'$10^{-13}$ eV', labelpad=2); a.tick_params(top=False)
label(a, '(a)', x=-0.3, y=1.1)
b = fig.add_axes([0.66, 0.15, 0.30, 0.80]); yy = np.arange(len(Q))
b.errorbar(T.loc[Q, 'value'], yy + 0.12, xerr=T.loc[Q, 'total'], fmt='s', ms=3, color=C['fit'], elinewidth=0.9, capsize=2, label='total')
b.errorbar(T.loc[Q, 'value'], yy - 0.12, xerr=T.loc[Q, 'stat'], fmt='o', ms=3, color=C['band1'], elinewidth=0.9, capsize=2, label='statistical only')
for k, q in enumerate(Q):
    b.text(-6.7, k - 0.33, f"{T.loc[q, 'value']:+.2f}$\\pm${T.loc[q, 'total']:.2f}", fontsize=5.8, va='center', ha='left', color='#5f6368')
b.axvline(0, color=C['ink'], lw=0.4); b.set_yticks(yy); b.set_yticklabels([]); b.set_xlim(-7, 7); b.tick_params(left=False, right=False)
b.set_xlabel(r'difference ($10^{-5}$ of $\delta$)', labelpad=1); b.legend(loc='upper right', fontsize=6, handlelength=1); b.set_ylim(3.5, -0.6)
lo, hi = b.get_xlim(); b2 = b.twiny(); b2.set_xlim(lo * 1e-5 * EV_PER_DELTA * 1e13, hi * 1e-5 * EV_PER_DELTA * 1e13); b2.set_xlabel(r'$\Delta E$ ($10^{-13}$ eV)', labelpad=2); b.tick_params(top=False)
label(b, '(b)', x=-0.04, y=1.1)
for q in Q: print(f"{q}: {T.loc[q, 'value']:+.2f} +/- {T.loc[q, 'total']:.2f} e-5 = {T.loc[q, 'value'] * 1e-5 * EV_PER_DELTA:+.2e} +/- {T.loc[q, 'total'] * 1e-5 * EV_PER_DELTA:.1e} eV")
save(fig, OUT)
