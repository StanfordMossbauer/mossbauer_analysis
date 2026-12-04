"""PRL Fig. 3 with panel (a) redone on a regular grid: (a) 8x8 pixel bins, the PSF-sized square filled with the mean
of the bins inside and the value printed in it; (b) the angle scan, unchanged. Same layout as prl_fig3.py's preview.

(a) is a mock-up from the stored prd_20 binned map (see prl_fig3_binned_options.py); (b) is the v3 angle scan from
figure_data/prl_fig3/b_angle_scan.pkl. Writes prl/fig3_binned_full.{pdf,png}."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from prl_fig3_binned_options import load, cell_mean, frame, outline, rect, SQ, PSF, CMAP, CLIM
from style import setup, C, COL2, label, save

N = 8
EGAMMA_EV = 14.4e3
B = pd.read_pickle('../figure_data/prl_fig3/b_angle_scan.pkl')

setup()
fig = plt.figure(figsize=(COL2, 2.75))

# ---- (a) binned map, PSF square filled with its mean ----
ax = fig.add_axes([0.05, 0.14, 0.30, 0.80])
img, ext, noise = load(N); mu, sd, nb = cell_mean(img, N, *SQ)
im = frame(ax, N, img, ext)
ax.add_patch(rect(fc=CMAP(im.norm(mu)), ec='none', zorder=4)); outline(ax)
ink = C['ink'] if abs(mu) < 0.6 * CLIM[N] else 'white'
for k, t in enumerate((f'${mu:+.1f}$', f'$\\pm{sd:.1f}$')):
    ax.text(SQ[0], SQ[1] + (k - 0.5) * 1.5, t, ha='center', va='center', fontsize=6, color=ink, zorder=6)
ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15]); ax.tick_params(labelsize=7)
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
cax = fig.add_axes([0.360, 0.21, 0.012, 0.66])
cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
cb.set_label(r'$(\Delta E-\overline{\Delta E})/E$ ($10^{-17}$)', fontsize=6.5, labelpad=2)
label(ax, '(a)', x=-0.13, y=1.07)

# ---- (b) angle scan (unchanged) ----
bx = fig.add_axes([0.545, 0.14, 0.385, 0.80])
th = B['theta_deg']; v = 1e17 * B['frac_per_delta'] * B['diff']; s = 1e17 * B['frac_per_delta'] * B['err']
bx.fill_between(th, v - 1.96 * s, v + 1.96 * s, color=C['band2'], alpha=0.45, lw=0, label='95%')
bx.fill_between(th, v - s, v + s, color=C['band2'], alpha=0.95, lw=0, label='68%  (PSF-block bootstrap)')
bx.plot(th, v, color=C['ink'], lw=1.0); bx.axhline(0, color=C['ink'], lw=0.5)
bx.set_xlim(0, 180); bx.set_xticks(np.arange(0, 181, 45)); bx.legend(loc='lower left', fontsize=6)
bx.set_xlabel(r'angle $\theta$ of the dividing line from the gold edge (deg)')
bx.set_ylabel(r'$(\Delta E_A-\Delta E_B)/E$  ($10^{-17}$)')
lo, hi = bx.get_ylim(); b2 = bx.twinx(); b2.set_ylim(lo * 1e-17 * EGAMMA_EV * 1e13, hi * 1e-17 * EGAMMA_EV * 1e13)
b2.set_ylabel(r'$\Delta E$ ($10^{-13}$ eV)'); bx.tick_params(right=False)
label(bx, '(b)', x=-0.11, y=1.07)

print(f'(a) {N}x{N} bins, noise {noise:.1f}e-17/bin, scale +/-{CLIM[N]:.0f}e-17, PSF square {mu:+.2f} +/- {sd:.2f}e-17 ({nb} bins)')
print(f'(b) theta=0: {v.iloc[0] if hasattr(v, "iloc") else v[0]:+.2f} +/- {s[0]:.2f} e-17 = '
      f'{1e13 * EGAMMA_EV * 1e-17 * v[0]:+.2f} +/- {1e13 * EGAMMA_EV * 1e-17 * s[0]:.2f} e-13 eV')
save(fig, '../prl/fig3_binned_full')
