"""PRL Fig. 3: (a) delta per pixel (v2 headline map, % from the detector mean, gold edge drawn),
(b) half - half difference against the angle of a dividing line pivoting on the gold edge, with the counting error and the
pixels with |x|, |y| < 15 mm only (dashed square), 16-84 / 2.5-97.5 percentile bands of the counting + structure bootstrap (blocks of the point-spread disc of one sample point on the detector, 5.45 mm, edges at 0), as tools/fig_gold_edge_polar.py."""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prl/fig3_delta_map_angle'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3                                          # eV per unit of delta (v1 conversion: 1e-5 = 1.40e-13 eV)
setup()
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl'); P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']
iy, ix = P.pixel_x.values.astype(int), P.pixel_y.values.astype(int)
d, e, ok = FD['delta'][iy, ix].astype(float), FD['err'][iy, ix].astype(float), FD['ok'][iy, ix]
m = ok & np.isfinite(d) & np.isfinite(e) & (e > 0)
x, y, d, w = P.x_mm.values[m], P.y_mm.values[m], d[m], 1 / e[m] ** 2
MEAN = np.sum(w * d) / np.sum(w)
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
print(f'detector mean delta {MEAN:.4e} = {MEAN * EV_PER_DELTA:.3e} eV, {m.sum()} pixels')
# ---- angle scan: only pixels with |x|, |y| < 15 mm (dashed square on the map) ----
IN = (np.abs(x) < 15) & (np.abs(y) < 15); xi, yi, di, wi = x[IN], y[IN], d[IN], w[IN]
print(f'angle scan on {IN.sum()} pixels inside the square')
TH = np.arange(0, 182, 2.0)
PSF = float(pd.read_pickle(OD + 'psf_block_map_v1.pkl')['psf_mm'])          # 2 R_src (d_sd - d_sa) / d_sa
blk = ((np.floor(xi / PSF) + 50) * 100 + np.floor(yi / PSF) + 50).astype(int); ub, bi = np.unique(blk, return_inverse=True); NB = len(ub)
rng = np.random.default_rng(5); boot = rng.integers(0, NB, (2000, NB)); cnt = np.stack([np.bincount(b, minlength=NB) for b in boot])
rows = []
for t in TH:
    a = np.deg2rad(PHI + t); A = (xi - X0) * np.cos(a) - (yi - Y0) * np.sin(a) < 0
    sw = np.stack([np.bincount(bi, wi * A * di, NB), np.bincount(bi, wi * A, NB), np.bincount(bi, wi * ~A * di, NB), np.bincount(bi, wi * ~A, NB)])
    diff = sw[0].sum() / sw[1].sum() - sw[2].sum() / sw[3].sum(); stat = np.hypot(1 / np.sqrt(sw[1].sum()), 1 / np.sqrt(sw[3].sum()))
    bs = cnt @ sw.T; bd = bs[:, 0] / bs[:, 1] - bs[:, 2] / bs[:, 3]; bd = bd - np.median(bd) + diff
    rows.append((t, diff, stat, *np.percentile(bd, [2.5, 16, 84, 97.5])))
R = pd.DataFrame(rows, columns=['theta', 'diff', 'stat', 'p025', 'p16', 'p84', 'p975'])
r0 = R.iloc[0]; print(f"theta 0 (gold edge): {1e5 * r0['diff']:+.2f} +/- {1e5 * r0['stat']:.2f} (counting), 68% [{1e5 * r0.p16:+.2f}, {1e5 * r0.p84:+.2f}] e-5")
R.to_pickle(REPO + '/paper_figures/v3/prl/fig3_angle_scan.pkl')
# ---- figure ----
fig = plt.figure(figsize=(COL2, 2.75))
a = fig.add_axes([0.05, 0.14, 0.30, 0.80])
g = 0.1; n = 384; gx = np.floor((x + 19.2) / g).astype(int); gy = np.floor((y + 19.2) / g).astype(int)
IMG = np.full((n, n), np.nan); IMG[gy, gx] = 100 * (d / MEAN - 1)
im = a.imshow(IMG, extent=[-19.2, 19.2, 19.2, -19.2], cmap='RdBu_r', vmin=-30, vmax=30, interpolation='nearest')
s_ = np.array([-25, 25]); a.plot(X0 + s_ * np.sin(np.deg2rad(PHI)), Y0 + s_ * np.cos(np.deg2rad(PHI)), color=C['ink'], lw=0.7, ls=(0, (4, 2)))
a.plot([-15, 15, 15, -15, -15], [-15, -15, 15, 15, -15], color=C['ink'], lw=0.6, ls=(0, (2, 1.5))); a.set_xlim(-18.6, 18.6); a.set_ylim(18.6, -18.6); a.set_xticks([-15, 0, 15]); a.set_yticks([-15, 0, 15])
a.set_xlabel('x (mm)', labelpad=1); a.set_ylabel('y (mm)', labelpad=0)
a.text(0.02, 1.015, 'bare', transform=a.transAxes, fontsize=7, va='bottom'); a.text(0.98, 1.015, 'Au side', transform=a.transAxes, fontsize=7, va='bottom', ha='right', color='#b07d0a')
cax = inset_axes(a, width='4%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=a.transAxes, borderpad=0)
cb = fig.colorbar(im, cax=cax, ticks=[-30, -15, 0, 15, 30]); cax.set_title(r'$\delta/\bar\delta-1$ (%)', fontsize=6.5, pad=3, loc='left'); cb.outline.set_linewidth(0.4); cax.tick_params(length=2)
label(a, '(a)', x=-0.13, y=1.07)
b = fig.add_axes([0.50, 0.14, 0.42, 0.80]); th = R.theta
b.fill_between(th, 1e5 * R.p025, 1e5 * R.p975, color=C['band2'], alpha=0.45, lw=0, label='95% (counting + structure)')
b.fill_between(th, 1e5 * R.p16, 1e5 * R.p84, color=C['band2'], alpha=0.95, lw=0, label='68% (counting + structure)')
b.fill_between(th, 1e5 * (R['diff'] - R.stat), 1e5 * (R['diff'] + R.stat), color=C['band1'], alpha=0.6, lw=0, label='counting only')
b.plot(th, 1e5 * R['diff'], color=C['ink'], lw=1.0)
b.axhline(0, color=C['ink'], lw=0.5)
for t, lab in ():
    b.axvline(t, color=C['au'], lw=0.8, ls=(0, (3, 2)))
b.text(2, 0.97, 'gold edge', transform=b.get_xaxis_transform(), fontsize=6.5, color='#b07d0a', va='top')
b.set_xlim(0, 180); b.set_xticks(np.arange(0, 181, 45))
b.set_xlabel(r'angle $\theta$ of the dividing line from the gold edge (deg)', labelpad=1)
b.set_ylabel(r'$\bar\delta_A-\bar\delta_B$  ($10^{-5}$)', labelpad=1)
b.legend(loc='lower left', fontsize=6, handlelength=1.2, ncol=1)
lo, hi = b.get_ylim(); b2 = b.twinx(); b2.set_ylim(lo * 1e-5 * EV_PER_DELTA * 1e13, hi * 1e-5 * EV_PER_DELTA * 1e13); b2.set_ylabel(r'$\Delta E$ ($10^{-13}$ eV)', labelpad=2)
b.tick_params(right=False); label(b, '(b)', x=-0.1, y=1.07)
save(fig, OUT)
