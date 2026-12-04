"""The same four candidates at the true size of PRL Fig. 3(a) (0.30 x COL2 wide, as prl_fig3.py), to judge legibility:
4x4 and 8x8 pixel bins, square filled with its mean vs outline only. Mock-up data as prl_fig3_binned_options.py."""
import numpy as np, matplotlib.pyplot as plt
from prl_fig3_binned_options import load, cell_mean, frame, outline, rect, SQ, PSF, CMAP, CLIM, HALF
from style import setup, C, COL2, save

setup()
fig = plt.figure(figsize=(COL2 * 0.78, 4.6))
W = 0.30 * COL2 / (COL2 * 0.78)            # the fig3 panel width, in figure fractions
for r, n in enumerate((4, 8)):
    img, ext, noise = load(n); mu, sd, nb = cell_mean(img, n, *SQ)
    for c, style in enumerate(('filled with mean', 'outline only')):
        ax = fig.add_axes([0.10 + c * 0.46, 0.55 - r * 0.47, W * 0.78, 0.38])
        im = frame(ax, n, img, ext)
        if style.startswith('filled'):
            ax.add_patch(rect(fc=CMAP(im.norm(mu)), ec='none', zorder=4))
        outline(ax)
        ax.set_title(f'{n}$\\times${n} px, {style}', fontsize=7.5, pad=3)
        ax.set_xlabel('x (mm)', fontsize=8, labelpad=1)
        if c == 0: ax.set_ylabel('y (mm)', fontsize=8, labelpad=1)
        else: ax.set_yticklabels([])
        if c == 1:
            cb = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.04)
            cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
            cb.set_label(r'$(\Delta E-\overline{\Delta E})/E$  ($10^{-17}$)', fontsize=6.5)
fig.text(0.02, 0.985, 'PRL Fig. 3(a) candidates at the printed size', fontsize=9, va='top')
save(fig, '../prl/fig3_binned_scale')
