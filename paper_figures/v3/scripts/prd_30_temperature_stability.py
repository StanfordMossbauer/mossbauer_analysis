"""PRD Fig. 30: temperature stability over the whole run.
(a) daily means (+ daily spread) of chamber T, room T, camera T_cam and the sample temperature from the absolute RTD bridge channel;
(Allan deviation removed on request, 2026-11-23.)

Inputs: processed_data/slow_control_minutes_20260401_20260915.pkl (minute means of science_run1).
Slow-control TIME behaves as UTC but is local time + 7 h (PDT): local = TIME - 7 h.
RTD bridge: quarter bridge, dV = alpha V_exc dT / 4, alpha = 0.00385 /K, V_exc = 2 V -> 1.925 mV/K (thermal.ipynb).
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
setup()
PD = '/home/analysis/mossbauer_analysis/processed_data'
OUT = '/home/analysis/mossbauer_analysis/paper_figures/v3/prd/prd_30_temperature_stability'
K_PER_V = 4 / (0.00385 * 2.0)                    # 519.5 K per V
SOD = 7.30e-4                                    # mm/s per K, second-order Doppler of Fe-57 (3 k_B / 2 M c)
W_LINE = 1.371e-3 / 4.7156e-3                    # mm/s: headline shift 6.59e-11 eV = 1.371 um/s over delta 4.7156e-3 -> line width unit 0.291 mm/s
MK_PER_DELTA_E5 = 1e-5 * W_LINE / SOD * 1e3      # mK of absorber temperature per 1e-5 of delta (~4.0 mK)
MAIN = ('2026-04-03', '2026-09-08 23:59')
GAP = ('2026-04-24', '2026-04-28 23:59')

d = pd.read_pickle(f'{PD}/slow_control_minutes_20260401_20260915.pkl')
d['local'] = d.minute - pd.Timedelta(hours=7)
d = d.set_index('local').asfreq('1min')
d['sample_mK'] = d.rtd_abs_demod * K_PER_V * 1e3
d['scan'] = ((d.vpp_min < 1.79) | (d.vpp_max > 1.81) | (d.sp_abs_min < 1e-9)).fillna(True)
op = d[~d.scan]                                            # operating point only (drive 1.8 V, slow piezo on)
mainmask = (op.index >= MAIN[0]) & (op.index <= MAIN[1]) & ~((op.index >= GAP[0]) & (op.index <= GAP[1]))
opm = op[mainmask]
print(f'{len(d)} minutes, {len(opm)} operating minutes in the main period ({len(opm)/1440:.1f} d)')

# ---- daily statistics (local days, operating minutes) ----
cols = [('T', 'chamber $T$', C['hopg'], 1.0), ('T_room', 'room $T$', C['grey'], 1.0), ('T_cam', r'camera $T_\mathrm{cam}$', C['det'], 1.0),
        ('sample_mK', 'sample (RTD)', C['source'], 1e-3)]
day_mean = op.resample('1D').mean(numeric_only=True); day_sd = op.resample('1D').std(numeric_only=True)
day_n = op.resample('1D').size()
ok = day_n > 600
day_mean, day_sd = day_mean[ok], day_sd[ok]

fig = plt.figure(figsize=(COL2, 3.6))
gs = fig.add_gridspec(4, 1, hspace=0.12, left=0.085, right=0.98, bottom=0.10, top=0.97)
axs = [fig.add_subplot(gs[i, 0]) for i in range(4)]
stats = {}
for ax, (c, lab, col, scale) in zip(axs, cols):
    m = day_mean[c] * scale; s = day_sd[c] * scale
    ref = m[(m.index >= MAIN[0]) & (m.index <= MAIN[1])].mean()
    y = (m - ref) * 1e3; e = s * 1e3                     # mK
    ax.fill_between(y.index, y - e, y + e, color=col, alpha=0.22, lw=0, step='mid')
    ax.plot(y.index, y, color=col, lw=0.8, drawstyle='steps-mid')
    ax.axvspan(pd.Timestamp(GAP[0]), pd.Timestamp(GAP[1]) + pd.Timedelta(days=1), color=C['light'], lw=0, zorder=0)
    for t in MAIN: ax.axvline(pd.Timestamp(t), color=C['grey'], lw=0.5, ls=(0, (2, 2)))
    ax.text(0.985, 0.90, lab, transform=ax.transAxes, fontsize=7, va='top', ha='right', color=col, bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85))
    sel = (m.index >= MAIN[0]) & (m.index <= MAIN[1])
    stats[c] = dict(daily_mean_rms_mK=float(y[sel].std()), daily_sd_median_mK=float(e[sel].median()), mean=float(ref))
    ax.set_xlim(pd.Timestamp('2026-04-01'), pd.Timestamp('2026-09-15'))
    if ax is not axs[-1]: ax.tick_params(labelbottom=False)
    yl = max(np.nanpercentile(np.abs(np.r_[(y - e)[sel], (y + e)[sel]]), 99.5), 1) * 1.25
    ax.set_ylim(-yl, yl)
fig.text(0.015, 0.545, 'daily mean $-$ period mean (mK)', rotation=90, va='center', ha='center', fontsize=8)
axs[-1].set_xticks(pd.to_datetime(['2026-04-01', '2026-05-01', '2026-06-01', '2026-07-01', '2026-08-01', '2026-09-01']))
axs[-1].set_xticklabels(['Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep'])
for c, s in stats.items(): print(c, {k: round(v, 3) for k, v in s.items()})

save(fig, OUT)
