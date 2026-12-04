"""PRD Fig. 13: step-03c per-pixel parameters of the fine-scan fit: amplitude s, Fe thickness, chi2/nu, fraction g of the drive
velocity seen (geometry, from the held drive tilt and the 122 keV distance)."""
import numpy as np, matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from style import setup, C, COL2, label, save
from prd_10_common import R03C, CH, OUTD
from utility.spatial_utils import convert_image
setup()
P = R03C['pixels']; EXT = (-19.2, 19.2, 17.6, -17.6)
def img(col):
    a = np.full((CH.NY, CH.NX), np.nan); a[P.pixel_x, P.pixel_y] = P[col]; return convert_image(a)
nu = int(round(R03C['ndof'] / len(P)))
PANELS = [('s', 1e4, r'$s$ ($10^{-4}$)'.replace(' ($10^{-4}$)', ''), 'viridis', (1.5, 5.5), f"$s$ ($10^{{-4}}$): median {np.median(P.s) * 1e4:.2f}, err. {np.median(P.s_err) / np.median(P.s) * 100:.1f}%"),
          ('thickness_nm', 1, 'Fe (nm)', 'YlGnBu', (440, 680), f"median {np.median(P.thickness_nm):.0f} nm, err. {np.median(P.tau_err) * 605:.0f} nm"),
          ('chi2_dof', 1, r'$\chi^2/\nu$', 'RdBu_r', (0.7, 1.3), f"median {np.median(P.chi2_dof):.3f}"),
          ('g', 1, '$g$', 'magma', (0.5, 1.12), f"{P.g.min():.2f} – {P.g.max():.2f}")]
fig = plt.figure(figsize=(COL2, 1.95))
w, gap, x0 = 0.19, 0.055, 0.055
for n, (col, sc, cbl, cm, (lo, hi), txt) in enumerate(PANELS):
    ax = fig.add_axes([x0 + n * (w + gap), 0.17, w, 0.72])
    im = ax.imshow(img(col) * sc, extent=EXT, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_xlim(-19.2, 19.2); ax.set_ylim(17.6, -17.6); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15])
    ax.set_xlabel('x (mm)', labelpad=1)
    if n == 0: ax.set_ylabel('y (mm)', labelpad=0)
    else: ax.tick_params(labelleft=False)
    ax.text(0.5, 1.02, txt, transform=ax.transAxes, fontsize=5.8, ha='center', va='bottom')
    cax = inset_axes(ax, width='5%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(im, cax=cax); cax.set_title(cbl, fontsize=6.3, pad=3, loc='left'); cb.outline.set_linewidth(0.4); cax.tick_params(length=2, labelsize=6)
    label(ax, f'({"abcd"[n]})', x=-0.03 if n else -0.2, y=1.12)
save(fig, OUTD + 'prd_13_pixel_maps')
print('pixels', len(P), 'nu per pixel', nu, 'whole chi2/nu', R03C['chi2'] / R03C['ndof'], 'chi2 p5/p95', np.percentile(P.chi2_dof, [5, 95]))
print(R03C['shared'])
