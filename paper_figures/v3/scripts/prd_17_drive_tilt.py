"""PRD: the source moves along the beam axis (piezo drive) and, in phase, laterally (vertical vibration of the mount); the sum is an
effective velocity vector tilted against the beam axis, so each pixel sees a different fraction g of the drive velocity. (a) side view
with the axial and lateral components (f_y of the step-03 satellite fit); (b) g per pixel (03c) with the formula; (c) schematic dip for a top and a bottom pixel."""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Arc, Polygon
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from style import setup, C, COL2, label, save, piezo
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
setup()
MM = pd.read_pickle(OD + '03_measurement_model.pkl'); gf = MM['global_fits']; r_ = gf.index[gf.index.str.startswith('satellite')][0]
FX, FY = float(gf.loc[r_, 'f_x']), float(gf.loc[r_, 'f_y']); D = 1e3 * float(MM['meta']['distance_sd'])
P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']
TILT_Y, TILT_X = np.degrees(np.arctan(-FY)), np.degrees(np.arctan(-FX))
print(f'D {D:.2f} mm, f_x {FX:+.4f}, f_y {FY:+.4f}: drive tilted {TILT_Y:.1f} deg toward the map top, {TILT_X:.1f} deg toward the bare side; g {P.g.min():.2f}-{P.g.max():.2f}')
gfun = lambda x, y: (D + FX * x + FY * y) / np.sqrt(x ** 2 + y ** 2 + D ** 2)

fig = plt.figure(figsize=(COL2, 2.55))
# ---------------- (a) side view; vertical axis = up on the maps (-y) ----------------
a = fig.add_axes([0.0, 0.02, 0.40, 0.96]); a.set_aspect('equal'); a.axis('off'); a.set_xlim(-9, 34); a.set_ylim(-21, 21)
ct, st = np.cos(np.radians(TILT_Y)), np.sin(np.radians(TILT_Y))
piezo(a, -0.6 * ct, -0.6 * st, 6.0, 2.4, angle_deg=TILT_Y, n=6)
a.add_patch(Polygon([[3 * s_ * st - d_ * ct, -3 * s_ * ct - d_ * st] for s_, d_ in ((1, 0), (1, 0.6), (-1, 0.6), (-1, 0))], fc=C['source'], ec='none', zorder=4))
a.text(-0.6, -5.2, r'$^{57}$Co', color=C['source'], fontsize=7, ha='center', va='top')
L = 9.0
a.add_patch(FancyArrowPatch((0.8 * ct, 0.8 * st), (L * ct, L * st), arrowstyle='<|-|>', mutation_scale=7, lw=1.2, color=C['ink'], zorder=5))
a.text(L * ct - 1.0, L * st + 1.2, 'effective drive axis\n(axial + in-phase lateral)', fontsize=6.5, ha='center', va='bottom')
a.add_patch(Arc((0, 0), 12, 12, theta1=0, theta2=TILT_Y, lw=0.6, color=C['ink'])); a.text(6.6, 1.0, f'{TILT_Y:.0f}°', fontsize=6.5)
a.add_patch(Rectangle((D, -17.5), 0.8, 35, fc=C['det'], ec='none')); a.text(D + 0.4, 18.6, 'camera', color=C['det'], fontsize=7, ha='center')
a.plot([-8, D], [0, 0], ls=(0, (4, 3)), lw=0.5, color=C['grey']); a.text(12.0, -0.6, 'beam axis', va='top', fontsize=6, color=C['grey'])
for ytop, col, name in ((14.0, C['fw'], 'top'), (-14.0, C['bw'], 'bottom')):
    a.add_patch(FancyArrowPatch((0.3, 0), (D - 0.2, ytop), arrowstyle='-|>', mutation_scale=5, lw=0.7, color=col, alpha=0.85))
    g = gfun(0.0, -ytop)                                                     # map y = -(up)
    a.text(D - 1.0, ytop + (1.3 if ytop > 0 else -1.3), f'{name}: $g$ = {g:.2f}', color=col, fontsize=6.5, ha='right', va='bottom' if ytop > 0 else 'top')
a.text(-8.5, 19.5, r'$g=\dfrac{\mathbf{u}\cdot\hat{\mathbf{n}}}{u_z}=\dfrac{D+f_x x+f_y y}{r}$', fontsize=7, ha='left', va='top')
label(a, '(a)', x=0.08, y=0.98)
# ---------------- (b) g per pixel (03c) ----------------
b = fig.add_axes([0.45, 0.15, 0.24, 0.78])
g0 = 0.1; n = 384; ix = np.floor((P.x_mm + 19.2) / g0).astype(int); iy = np.floor((P.y_mm + 19.2) / g0).astype(int)
IMG = np.full((n, n), np.nan); IMG[iy, ix] = P.g
im = b.imshow(IMG, extent=[-19.2, 19.2, 19.2, -19.2], cmap='viridis', vmin=0.5, vmax=1.1, interpolation='nearest')
xx = np.linspace(-19, 19, 200); XX, YY = np.meshgrid(xx, xx); cs = b.contour(xx, xx, gfun(XX, YY), levels=[0.6, 0.7, 0.8, 0.9, 1.0], colors='w', linewidths=0.5)
b.set_xlim(-18.6, 18.6); b.set_ylim(18.6, -18.6); b.set_xticks([-15, 0, 15]); b.set_yticks([-15, 0, 15])
b.set_xlabel('x (mm)', labelpad=1); b.set_ylabel('y (mm)', labelpad=0)
b.text(0.02, 1.015, 'top', transform=b.transAxes, fontsize=6.5, va='bottom')
cax = inset_axes(b, width='4%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=b.transAxes, borderpad=0)
fig.colorbar(im, cax=cax); cax.set_title('$g$', fontsize=7, pad=3, loc='left'); cax.tick_params(length=2)
label(b, '(b)', x=-0.2, y=1.07)
# ---------------- (c) schematic: same dip, different g ----------------
c = fig.add_axes([0.80, 0.15, 0.19, 0.78]); V = np.linspace(-1.2, 1.2, 600); GAM = 0.17
for gg, col, name in ((gfun(0.0, -14.0), C['fw'], 'top'), (gfun(0.0, 14.0), C['bw'], 'bottom')):
    c.plot(V, 1 - 0.18 / (1 + (gg * V / GAM) ** 2), color=col, lw=1.0, label=f'{name}: {gg:.2f}')
c.axvline(0.158, color=C['grey'], lw=0.5, ls=(0, (2, 2))); c.text(0.2, 1.003, 'operating point', fontsize=5.5, color=C['grey'], va='bottom', ha='left')
c.set_xlabel('drive velocity (mm/s)', labelpad=1); c.set_ylabel('transmission (schem.)', labelpad=1); c.set_yticks([0.85, 0.9, 0.95, 1.0])
c.legend(loc='lower left', fontsize=5.5, handlelength=0.8, title='$g$', title_fontsize=6, bbox_to_anchor=(0.0, 0.0), borderaxespad=0.2); c.set_xlim(-1.2, 1.2); c.set_ylim(0.8, 1.02)
label(c, '(c)', x=-0.32, y=1.07)
save(fig, REPO + '/paper_figures/v3/prd/prd_17_drive_tilt')
