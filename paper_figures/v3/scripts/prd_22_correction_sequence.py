"""PRD Fig. 22: the normalisation of the daily whole-detector delta step by step (tools/fig_correction_sequence.py, v2):
1 depth ratio, no night factor; 2 / night factor g_d; 3 x daily drive velocity; 4 x pile-up pattern of the depth (a); 5 x pile-up of delta to 18.54 mCi (b).
Daily delta against the day's activity for stages 1, 2, 5 with weighted lines.  (Panels (b) slope per stage and (c) mean per
stage removed 2026-11-22 at the user's request; their numbers are still printed.)"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_22_correction_sequence'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
B = pd.read_pickle(OD + 'daily_chord_v1.pkl')['days']; k = 'night factor, depth ratio'
A = B.activity_mci.to_numpy(); g = B.g_night.to_numpy(); d2, e2 = B[f'delta | {k}'].to_numpy(), B[f'err | {k}'].to_numpy()
ST = [('1 depth ratio', d2 * g), ('2 / night factor', d2), ('3 × drive velocity', B[f'delta | {k}, velocity'].to_numpy()),
      ('4 × pile-up (a)', B[f'delta | {k}, velocity, pile-up a'].to_numpy()), ('5 × pile-up (b)', B[f'delta | {k}, velocity, pile-up a+b'].to_numpy())]
COLS = ['#9aa0a6', '#3d7bbf', '#5fa777', '#e0a526', '#d1495b']
def line(y, e):
    w = 1 / e ** 2; X = np.stack([np.ones_like(A), A - A.mean()], 1); cv = np.linalg.inv(X.T @ (w[:, None] * X)); c = cv @ X.T @ (w * y)
    chi = float(np.sum(w * (y - X @ c) ** 2) / (len(y) - 2)); mu = np.sum(w * y) / w.sum(); chim = float(np.sum(w * (y - mu) ** 2) / (len(y) - 1))
    return c, 100 * c[1] / c[0], 100 * np.sqrt(cv[1, 1] * max(chi, 1)) / c[0], chi, mu, 1 / np.sqrt(w.sum()), chim
R = []
for (nm, d), col in zip(ST, COLS):
    e = e2 * d / d2; R.append((nm, d, e, col, *line(d, e)))
    r = R[-1]; print(f'{nm}: mean {r[8]:.5e} +/- {r[9]:.1e} ({r[8] * EV_PER_DELTA:.3e} eV), chi2/dof about mean {r[10]:.2f}; slope {r[5]:+.3f} +/- {r[6]:.3f} %/mCi, chi2/dof line {r[7]:.2f}')
fig = plt.figure(figsize=(0.55 * COL2, 2.35))
a = fig.add_axes([0.14, 0.17, 0.80, 0.78])
for i in (0, 1, 4):
    nm, d, e, col, c, sl, sle, chi, *_ = R[i]
    a.errorbar(A, 1e3 * d, 1e3 * e, fmt='o', ms=1.6, lw=0, elinewidth=0.4, color=col, alpha=0.8)
    xx = np.array([A.min(), A.max()]); a.plot(xx, 1e3 * (c[0] + c[1] * (xx - A.mean())), color=col, lw=1.0)
    a.text(28.1, 1e3 * (c[0] + c[1] * (28.1 - A.mean())), f'{nm[0]}', color=col, fontsize=7, va='center')
    a.plot([], [], 'o', ms=3, color=col, label=f'{nm}: {sl:+.2f} ± {sle:.2f} %/mCi, ' + r'$\chi^2/\nu$' + f' {chi:.2f}')
a.legend(loc='lower left', fontsize=5.5, handletextpad=0.3)
a.set_xlim(18.3, 28.8); a.set_xlabel('source activity of the day (mCi)', labelpad=1); a.set_ylabel(r'whole-detector $\delta$ ($10^{-3}$)', labelpad=1)
save(fig, OUT)
