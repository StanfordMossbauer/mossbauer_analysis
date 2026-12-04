"""PRL Fig. 3(a), 8x8 pixel bins, the PSF-sized square filled with the mean of the bins inside it and the value
printed in the square. Three ways of setting the label, at the printed panel size (0.30 x COL2, as prl_fig3.py).
Mock-up data as prl_fig3_binned_options.py: rerun from the pixel products for the paper figure.

Writes prl/fig3_binned_label.{pdf,png}."""
import numpy as np, matplotlib.pyplot as plt
from prl_fig3_binned_options import load, cell_mean, frame, outline, rect, SQ, PSF, CMAP, CLIM
from style import setup, C, COL2, save

N = 8
LABELS = [('one line', lambda mu, sd: (f'${mu:+.1f}\\pm{sd:.1f}$',), 5.5),
          ('value over error', lambda mu, sd: (f'${mu:+.1f}$', f'$\\pm{sd:.1f}$'), 6.0),
          ('value only', lambda mu, sd: (f'${mu:+.1f}$',), 7.5)]

setup()
fig = plt.figure(figsize=(COL2, 2.6))
img, ext, noise = load(N)
mu, sd, nb = cell_mean(img, N, *SQ)
for c, (name, fmt, fs) in enumerate(LABELS):
    ax = fig.add_axes([0.055 + c * 0.315, 0.13, 0.255, 0.76])
    im = frame(ax, N, img, ext)
    fc = CMAP(im.norm(mu))
    ax.add_patch(rect(fc=fc, ec='none', zorder=4))
    outline(ax)
    txt = fmt(mu, sd)
    ink = C['ink'] if abs(mu) < 0.6 * CLIM[N] else 'white'
    for k, t in enumerate(txt):
        ax.text(SQ[0], SQ[1] + (k - (len(txt) - 1) / 2) * 1.5, t, ha='center', va='center',
                fontsize=fs, color=ink, zorder=6)
    ax.set_title(name, fontsize=7.5, pad=3)
    ax.set_xlabel('x (mm)', labelpad=1)
    if c == 0:
        ax.set_ylabel('y (mm)', labelpad=1)
    else:
        ax.set_yticklabels([])
    if c == len(LABELS) - 1:
        cb = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.04)
        cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
        cb.set_label(r'$(\Delta E-\overline{\Delta E})/E$  ($10^{-17}$)', fontsize=6.5)
print(f'{N}x{N}: PSF square {mu:+.2f} +/- {sd:.2f}e-17 from {nb} bins, scale +/-{CLIM[N]:.0f}e-17')
save(fig, '../prl/fig3_binned_label')
