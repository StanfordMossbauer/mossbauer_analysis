"""PRD Fig. 15: the velocity axis. (a) drive velocity from the lock-in amplitude A against the set amplitude Vpp: main-data period
table (Apr - Sep, parked reading subtracted) and the fine big scan (Sep 9-11, per setting and the smooth curve used by the model);
velocity per volt below; (b) each day's lock-in velocity at the 1.8 V operating point, used by the v2 day loop."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
setup()
lv = pd.read_pickle(REPO + '/processed_data/whole_period_lockin_A_velocity.pkl')
A0, A18 = float(lv.A.iloc[0]), float(np.interp(1.8, lv.vpp, lv.A))
V1 = 0.15843479946727984                                                   # step 05 operating velocity at 1.8 V (lock-in, parked reading subtracted)
vt = (lv.A - A0) / (A18 - A0) * V1
ST = pd.read_pickle(OD + '03_measurement_model.pkl')['settings_table']
Z = np.load(OD + 'v2_normalisation_inputs.npz'); D = pd.read_pickle(OD + 'daily_chord_v1.pkl')['days']
dall = pd.to_datetime(Z['vday_dates']); vall = Z['vday'] * V1
kp = dall <= pd.Timestamp('2026-09-08'); dall, vall = dall[kp], vall[kp]          # Sep 9-11: big-scan days, no main data
used = pd.to_datetime(D.index.astype(str)); vu = D['v_day'].to_numpy() * V1

fig = plt.figure(figsize=(COL2, 2.3))
a = fig.add_axes([0.07, 0.42, 0.36, 0.55]); ab = fig.add_axes([0.07, 0.15, 0.36, 0.27], sharex=a)
a.plot(ST.vpp, ST.v_mms, color=C['fit'], lw=0.8, zorder=2, label='fine scan, smooth (model)')
a.plot(ST.vpp, ST.v_reading_mms, 'o', ms=1.6, mfc='none', mec=C['ink'], mew=0.4, zorder=3, label='fine scan, per setting')
a.plot(lv.vpp, vt, 's', ms=2.6, color=C['det'], zorder=4, label='main-data period')
a.set_ylabel('velocity (mm/s)'); a.tick_params(labelbottom=False); a.legend(loc='upper left', fontsize=6, handlelength=1.5)
ins = a.inset_axes([0.64, 0.10, 0.33, 0.38])
ins.plot(ST.vpp, ST.v_mms, color=C['fit'], lw=0.8); ins.plot(ST.vpp, ST.v_reading_mms, 'o', ms=1.6, mfc='none', mec=C['ink'], mew=0.4); ins.plot(lv.vpp, vt, 's', ms=2.4, color=C['det'])
ins.axvline(1.8, color=C['grey'], lw=0.5, ls=':'); ins.set_xlim(0, 3.2); ins.set_ylim(0, 0.31); ins.tick_params(labelsize=5.5, length=1.5); ins.set_xticks([0, 1.8, 3]); ins.set_xticklabels(['0', '1.8', '3'])
m = ST.vpp > 0.2
ab.plot(ST.vpp[m], 1e3 * ST.v_mms[m] / ST.vpp[m], color=C['fit'], lw=0.8)
ab.plot(ST.vpp[m], 1e3 * ST.v_reading_mms[m] / ST.vpp[m], 'o', ms=1.6, mfc='none', mec=C['ink'], mew=0.4)
mm = lv.vpp > 0.2; ab.plot(lv.vpp[mm], 1e3 * vt[mm] / lv.vpp[mm], 's', ms=2.6, color=C['det'])
ab.set_ylabel(r'$v$/$V_{pp}$ ($\mu$m/s/V)', labelpad=1); ab.set_xlabel('set amplitude $V_{pp}$ (V)', labelpad=1); ab.set_xlim(-0.5, 38.5)
label(a, '(a)', x=-0.13, y=1.03)

b = fig.add_axes([0.53, 0.15, 0.46, 0.82])
other = ~np.isin(dall, used)
b.plot(dall[other], 1e3 * vall[other], 'o', ms=2.0, mfc='none', mec=C['grey'], mew=0.5, label='other days')
b.plot(used, 1e3 * vu, 'o', ms=2.2, color=C['det'], mec='none', label=f'{len(used)} analysed days')
mon = pd.Series(vu, index=used).groupby(used.month).mean(); chg = mon.loc[8] / mon.loc[4] - 1
b.axhline(1e3 * V1, color=C['ink'], lw=0.5, ls='--'); b.text(dall[0], 1e3 * V1 + 0.05, 'whole-period value', fontsize=5.8, va='bottom')
b.set_ylabel(r'lock-in velocity at 1.8 V ($\mu$m/s)'); b.legend(loc='lower left', fontsize=6)
b.xaxis.set_major_locator(mdates.MonthLocator()); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
b.text(0.97, 0.95, f'April $\\to$ August mean: {100 * chg:+.2f}%', transform=b.transAxes, ha='right', va='top', fontsize=6)
label(b, '(b)', x=-0.13, y=1.0)
fig.align_ylabels([a, ab])
save(fig, REPO + '/paper_figures/v3/prd/prd_15_velocity_axis')
print('daily v (used) um/s', 1e3 * vu.min(), 1e3 * vu.max(), 'Apr->Aug', chg)
print('v/Vpp main table', (vt / lv.vpp)[mm].round(5).tolist())
