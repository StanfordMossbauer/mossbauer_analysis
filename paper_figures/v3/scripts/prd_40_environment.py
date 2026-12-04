"""PRD appendix: environmental and drive monitors of the slow control over the main period, daily means (line) and daily
5-95 % range (band), operating minutes only (Vpp = 1.8 V, slow-piezo current on). Slow-control TIME = local + 7 h; shown local.
Input processed_data/slow_control_minutes_20260401_20260915.pkl."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
setup()
d = pd.read_pickle('/home/analysis/mossbauer_analysis/processed_data/slow_control_minutes_20260401_20260915.pkl')
d['t'] = pd.to_datetime(d['minute']) - pd.Timedelta(hours=7); d = d.set_index('t').loc['2026-04-03':'2026-09-08']
op = (d.vpp_min > 1.79) & (d.vpp_max < 1.81) & (d.sp_abs_min > 1e-9); d = d[op]
d['v_um_s'] = np.nan
rows = [('T_room', 'room $T$ (°C)', C['grey'], 1), ('T', 'chamber $T$ (°C)', C['hopg'], 1), ('H_room', 'room humidity (%)', '#7f6a93', 1),
        ('H', 'humidity $H$ (%)', '#9b59b6', 1), ('P', 'pressure (hPa)', C['cu'], 1), ('sp_abs', 'slow-piezo $|I|$ (nA)', C['det'], 1e9),
        ('A', 'drive lock-in $A$ (rel.)', C['source'], None)]
fig, axs = plt.subplots(len(rows), 1, figsize=(COL2, 5.2), sharex=True, gridspec_kw=dict(hspace=0.12))
for ax, (c, lab, col, sc) in zip(axs, rows):
    x = d[c].astype(float)
    if sc is None: x = x / x.median()
    else: x = x * sc
    g = x.resample('1D'); m, lo, hi = g.mean(), g.quantile(0.05), g.quantile(0.95)
    ax.fill_between(m.index, lo, hi, color=col, alpha=0.2, lw=0, step='mid'); ax.plot(m.index, m, color=col, lw=0.8, drawstyle='steps-mid')
    ax.axvspan(pd.Timestamp('2026-04-24'), pd.Timestamp('2026-04-29'), color=C['light'], lw=0, zorder=0)
    ax.text(0.005, 0.92, lab, transform=ax.transAxes, fontsize=6.5, va='top', color=col, bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
    ax.tick_params(labelsize=6); print(f'{c}: mean {m.mean():.4g}, day-to-day rms {m.std():.3g}, range {m.min():.4g}-{m.max():.4g}')
axs[-1].set_xticks(pd.to_datetime(['2026-04-01', '2026-05-01', '2026-06-01', '2026-07-01', '2026-08-01', '2026-09-01'])); axs[-1].set_xticklabels(['Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep'])
save(fig, '/home/analysis/mossbauer_analysis/paper_figures/v3/prd/prd_40_environment')
