"""PRD Fig. 23: (a) whole-detector delta of each of the 136 days (v2 headline, pile-up to 18.54 mCi) with the weighted mean and
chi2/dof against a constant; (b) Allan deviation over calendar days with the counting-noise expectation (simulated, final_delta / daily_chord)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_23_daily_allan'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); KEY = FD['map_key'][6:]
T = FD['time']['days']; AL = FD['time']['allan']
t = pd.to_datetime(T.index); y, e = T[f'delta | {KEY}'].to_numpy(), T[f'err | {KEY}'].to_numpy()
w = 1 / e ** 2; mu = np.sum(w * y) / w.sum(); emu = 1 / np.sqrt(w.sum()); chi = np.sum(w * (y - mu) ** 2) / (len(y) - 1)
i0 = int(np.nanargmin(AL.allan)); amin, tmin, nmin = AL.allan[i0], AL.tau_days[i0], AL.counting_noise[i0]
print(f'{len(y)} days: mean {mu:.5e} +/- {emu:.1e} (stat) = {mu * EV_PER_DELTA:.4e} eV, chi2/dof {chi:.2f}; '
      f'Allan min {1e5 * amin:.2f}e-5 ({amin * EV_PER_DELTA:.2e} eV) at {tmin} d, counting {1e5 * nmin:.2f}e-5; scaled stat error {emu * np.sqrt(chi):.1e}')
fig = plt.figure(figsize=(COL2, 2.3))
a = fig.add_axes([0.07, 0.15, 0.50, 0.80])
a.axhspan(1e3 * (mu - emu * np.sqrt(chi)), 1e3 * (mu + emu * np.sqrt(chi)), color=C['fit'], alpha=0.25, lw=0)
a.axhline(1e3 * mu, color=C['fit'], lw=0.8)
a.errorbar(t, 1e3 * y, 1e3 * e, fmt='o', ms=1.8, lw=0, elinewidth=0.45, color=C['data'])
a.text(0.02, 0.96, rf'$\bar\delta$ = {1e3 * mu:.4f}$\times10^{{-3}}$ ({mu * EV_PER_DELTA * 1e11:.3f}$\times10^{{-11}}$ eV),  $\chi^2/\nu$ = {chi:.2f} ($\nu$ = {len(y) - 1})',
       transform=a.transAxes, fontsize=6.5, va='top')
a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
a.set_xlim(pd.Timestamp('2026-03-31'), pd.Timestamp('2026-09-12')); a.set_ylabel(r'whole-detector $\delta$ ($10^{-3}$)', labelpad=1); a.set_xlabel('2026', labelpad=1)
lo, hi = 4.59, 4.765; a.set_ylim(lo, hi)
a2 = a.twinx(); a2.set_ylim(lo * 1e-3 * EV_PER_DELTA * 1e11, hi * 1e-3 * EV_PER_DELTA * 1e11); a2.set_ylabel(r'$\Delta E$ ($10^{-11}$ eV)', labelpad=2); a.tick_params(right=False)
label(a, '(a)', x=-0.09, y=1.0)
b = fig.add_axes([0.71, 0.15, 0.22, 0.80])
ae = AL.allan / np.sqrt(np.maximum(AL.pairs, 1))                                   # rough error: sigma / sqrt(number of pairs)
b.loglog(AL.tau_days, 1e5 * AL.counting_noise, '--', color=C['grey'], lw=0.9, label='counting noise')
b.errorbar(AL.tau_days, 1e5 * AL.allan, 1e5 * ae, fmt='o-', ms=2.5, lw=0.8, elinewidth=0.6, color=C['fit'], label='measured')
b.plot(tmin, 1e5 * amin, 'o', ms=6, mfc='none', mec=C['ink'], mew=0.7)
b.annotate(f'{1e5 * amin:.2f}$\\times10^{{-5}}$\nat {tmin} d', (tmin, 1e5 * amin), xytext=(-30, -18), textcoords='offset points', fontsize=6, ha='center')
b.set_xlabel(r'$\tau$ (days)', labelpad=1); b.set_ylabel(r'Allan deviation ($10^{-5}$)', labelpad=1); b.set_xlim(0.8, 60); b.set_ylim(0.2, 3)
b.set_yticks([0.3, 1, 3]); b.set_yticklabels(['0.3', '1', '3']); b.legend(loc='upper right', fontsize=6)
l2, h2 = b.get_ylim(); b2 = b.twinx(); b2.set_yscale('log'); b2.set_ylim(l2 * 1e-5 * EV_PER_DELTA * 1e13, h2 * 1e-5 * EV_PER_DELTA * 1e13)
b2.set_ylabel(r'$\Delta E$ ($10^{-13}$ eV)', labelpad=1); b.tick_params(which='both', right=False)
from matplotlib.ticker import NullFormatter, FixedLocator
b2.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4])); b2.yaxis.set_minor_formatter(NullFormatter()); b2.set_yticklabels(['0.5', '1', '2', '4'])
b.set_xticks([1, 10]); b.set_xticklabels(['1', '10']); b.yaxis.set_minor_formatter(NullFormatter())
label(b, '(b)', x=-0.3, y=1.0)
save(fig, OUT)
