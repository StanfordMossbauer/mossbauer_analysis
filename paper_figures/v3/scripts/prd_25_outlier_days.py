"""PRD Fig. 25: selection of outlier days (tools/fig_daily_outliers.py logic).  Per day and metric the score = deviation from the 15-day
running median in errors scaled to the typical scatter (metrics with an error) or in robust MAD units (without); |score| > 4 = outlier.
The selection was made once on the 153-day v1 products (processed_data/complete_analysis_v1_R4_fwbw_kfit/daily_outliers_v1.pkl) and the same
17 days (EXCLUDE_DAYS of daily_chord_delta.py) are left out of v2, which keeps 136 days.
(a) |score| of every metric and day; (b) the two metrics that flag most days: night-scan flagged pixels and main-data frames."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.colors import ListedColormap, BoundaryNorm
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'
OUT = REPO + '/paper_figures/v3/prd/prd_25_outlier_days'
setup()
O = pd.read_pickle(REPO + '/processed_data/complete_analysis_v1_R4_fwbw_kfit/daily_outliers_v1.pkl')
S, X, LIM = O['score'], O['days'], O['limit']
EXCL = pd.to_datetime(['20260419', '20260403', '20260415', '20260418', '20260510', '20260512', '20260517', '20260523', '20260528', '20260530',
                       '20260519', '20260521', '20260522', '20260527', '20260611', '20260622', '20260708'])
flag = (np.abs(S) > LIM).any(axis=1); print(f'{len(S)} days, flagged {flag.sum()}:', sorted(d.strftime('%m-%d') for d in S.index[flag]))
assert set(S.index[flag]) == set(EXCL), 'flagged days differ from EXCLUDE_DAYS'
NAMES = {'fwbw': 'fw − bw (raw)', 'delta': r'$\delta$ (full)', 'delta_fixed': r'$\delta$ (fixed chord)', 'g_night': 'night factor', 'ratio': 'night input',
         'spread': 'night spread', 'flagged': 'night flagged px', 'frames_main': 'main frames', 'frames_night': 'night frames',
         'lr': 'left − right', 'tb': 'top − bottom', 'D': 'slow piezo D'}
fig = plt.figure(figsize=(COL2, 2.9))
a = fig.add_axes([0.13, 0.42, 0.80, 0.55])
t = mdates.date2num(S.index.to_pydatetime()); dt = 1.0
cmap = ListedColormap(['#f4f6f9', '#c9d3e0', '#e0a526', '#d1495b']); norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
Z = np.abs(S.to_numpy().T); Z = np.digitize(np.where(np.isfinite(Z), Z, 0), [2, LIM, 20])     # category 0: < 2, 1: 2-4, 2: 4-20, 3: > 20
im = a.pcolormesh(np.r_[t - dt / 2, t[-1] + dt / 2], np.arange(len(NAMES) + 1), Z, cmap=cmap, norm=norm, shading='flat')
a.set_yticks(np.arange(len(NAMES)) + 0.5); a.set_yticklabels([NAMES[c] for c in S.columns], fontsize=6); a.invert_yaxis()
a.tick_params(left=False, right=False, top=False, labelbottom=False)
for d in EXCL: a.axvline(mdates.date2num(d), color=C['ink'], lw=0.3, alpha=0.35, zorder=0)
a.xaxis.set_major_locator(mdates.MonthLocator()); a.set_xlim(t[0] - 1, t[-1] + 1)
cax = fig.add_axes([0.945, 0.42, 0.012, 0.55]); cb = fig.colorbar(im, cax=cax, ticks=[0, 1, 2, 3]); cb.set_ticklabels(['<2', '2–4', '4–20', '>20'])
cax.tick_params(labelsize=5.5, length=0); cax.set_title('|score|', fontsize=5.5, pad=2); cb.outline.set_linewidth(0.4)
label(a, '(a)', x=-0.14, y=1.03)
b = fig.add_axes([0.13, 0.09, 0.80, 0.28], sharex=a)
keep = ~S.index.isin(EXCL)
b.plot(S.index[keep], X.frames_main[keep] / 1e6, 'o', ms=1.6, color=C['det'])
b.plot(S.index[~keep], X.frames_main[~keep] / 1e6, 'o', ms=3.2, mfc='none', mec=C['det'], mew=0.8)
b.set_ylabel('main frames\n(10$^6$)', fontsize=6.5, labelpad=1, color=C['det']); b.set_ylim(5, 18.5)
b2 = b.twinx(); b2.semilogy(S.index[keep], X.flagged[keep].clip(lower=0.5), 's', ms=1.4, color=C['fit'])
b2.semilogy(S.index[~keep], X.flagged[~keep].clip(lower=0.5), 's', ms=3.0, mfc='none', mec=C['fit'], mew=0.8)
b2.set_ylabel('night flagged\npixels', fontsize=6.5, labelpad=1, color=C['fit']); b2.set_ylim(0.3, 5000); b.tick_params(right=False)
b.xaxis.set_major_formatter(mdates.DateFormatter('%b')); b.set_xlabel('2026  (open symbols: the 17 days left out)', labelpad=1)
label(b, '(b)', x=-0.14, y=1.08)
save(fig, OUT)
