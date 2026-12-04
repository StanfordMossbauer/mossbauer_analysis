"""Check figure (2026-11-22): the Au map and its profile across the projected Au edge, with the partly-Au band.
(a) 14 keV data / step-04 model without Au (measured Au transmission), projected edge and the F = 0.1 / 0.5 / 0.9 contours of the
    gold fraction F (share of the 4 mm source disc seen through the Au; = 1 - model Au factor scaled to its full step);
(b) F per pixel with the same contours;
(c) profile across the edge (signed perpendicular distance u, 0.1 mm bins, |y| < 15 mm): measured ratio normalised to the bare side,
    the model Au factor, and F (right axis); chi2/nu of data vs model;
(d) delta (v2 headline map) against u, 0.25 mm bins, counting errors, with the F-weighted prediction a + Delta F of the gold-fraction fit.
Output paper_figures/v3/checks/gold_edge_overlap.png."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from prd_00_common import setup, C, COL2, label, OD, dmap, sides
setup()
OUT = '/home/analysis/mossbauer_analysis/paper_figures/v3/checks/gold_edge_overlap'
Z = np.load(OD + '04_gold_ratio_per_pixel.npz')
X, Y, V, RN, RF = Z['X'], Z['Y'], Z['valid'], Z['ratio_nogold'], Z['ratio_full']
GM = RN / RF
k = float(Z['d_sd'] / Z['d_sa']); xs, ys = float(Z['x_s']), float(Z['y_s']); phi = float(Z['phi_e']); xe = float(Z['x_e'])
cyg = np.linspace(-40, 40, 400); ex, ey = xs + (xe + cyg * np.tan(np.deg2rad(phi)) - xs) * k, ys + (cyg - ys) * k
xline = lambda y: np.interp(y, ey, ex)
U = (X - xline(Y)) * np.cos(np.deg2rad(phi))
ref = np.nanmedian(RN[V & (U < -3) & (np.abs(U) < 6) & (np.abs(Y) < 15)]); R = RN / ref
# gold fraction from the model Au factor: 1 - GM = F x (1 - T_pixel); T from the full-Au pixels nearby (u > 4 mm), smooth in y
full = V & (U > 4) & (U < 8)
step = np.nanmedian(1 - GM[full]); F = np.clip((1 - GM) / step, 0, 1)
fig = plt.figure(figsize=(COL2, 5.2))
a = fig.add_axes([0.06, 0.56, 0.36, 0.40])
dmap(fig, a, np.where(V, R, np.nan), 0.88, 1.04, cmap='viridis', cbl='14 keV data / model w/o Au', ticks=[0.88, 0.92, 0.96, 1.0, 1.04])
for lev, ls in ((0.1, ':'), (0.5, '--'), (0.9, ':')):
    a.contour(X, Y, np.where(V, F, np.nan), levels=[lev], colors='w', linewidths=0.7, linestyles=ls)
sides(a); a.set_title('measured Au map; lines F = 0.1 / 0.5 / 0.9', fontsize=7, pad=12); label(a, '(a)', x=-0.14, y=1.08)
b = fig.add_axes([0.56, 0.56, 0.36, 0.40])
dmap(fig, b, np.where(V, F, np.nan), 0, 1, cmap='cividis', cbl='gold fraction F', ticks=[0, 0.5, 1])
for lev, ls in ((0.1, ':'), (0.5, '--'), (0.9, ':')):
    b.contour(X, Y, np.where(V, F, np.nan), levels=[lev], colors='k', linewidths=0.7, linestyles=ls)
sides(b); b.set_title(f'model gold fraction F (4 mm source)', fontsize=7, pad=12); label(b, '(b)', x=-0.14, y=1.08)
# (c) profile
c = fig.add_axes([0.07, 0.08, 0.38, 0.38]); edges = np.arange(-6, 6.0001, 0.1); uc = 0.5 * (edges[1:] + edges[:-1])
m = V & (np.abs(Y) < 15) & np.isfinite(R) & (np.abs(U) < 6); bi = np.digitize(U[m], edges) - 1
n = np.bincount(bi, minlength=uc.size)[:uc.size].astype(float)
s1 = np.bincount(bi, R[m], uc.size)[:uc.size]; s2 = np.bincount(bi, R[m] ** 2, uc.size)[:uc.size]
mu = s1 / np.maximum(n, 1); er = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mu ** 2, 0) / np.maximum(n - 1, 1))
gm = np.bincount(bi, GM[m], uc.size)[:uc.size] / np.maximum(n, 1); fm = np.bincount(bi, F[m], uc.size)[:uc.size] / np.maximum(n, 1)
ok = n > 20; nb = np.nanmean(mu[ok & (uc < -3)]); mu, er = mu / nb, er / nb
chi = np.sum(((mu - gm) / er)[ok] ** 2) / ok.sum()
c.errorbar(uc[ok], mu[ok], er[ok], fmt='o', ms=1.6, color=C['data'], elinewidth=0.4, label='measured')
c.plot(uc[ok], gm[ok], color=C['fit'], lw=0.9, label=f'model Au factor ($\\chi^2/\\nu$ {chi:.1f})')
band = uc[ok & (fm > 0.1) & (fm < 0.9)]
c.axvspan(band.min(), band.max(), color=C['au'], alpha=0.12, lw=0, label=f'0.1 < F < 0.9 ({band.min():+.1f} to {band.max():+.1f} mm)')
c.axvline(0, color=C['au'], lw=0.7, ls=(0, (3, 2)))
c2 = c.twinx(); c2.plot(uc[ok], fm[ok], color=C['grey'], lw=0.9, ls='--'); c2.set_ylabel('F (dashed)', labelpad=1); c2.set_ylim(-0.05, 1.05)
c.set_xlabel('distance from the projected Au edge (mm)', labelpad=1); c.set_ylabel('14 keV ratio (norm. to bare)', labelpad=1)
c.legend(fontsize=5.5, loc='lower left'); label(c, '(c)', x=-0.14, y=1.05)
# (d) delta across the edge
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); MM = pd.read_pickle(OD + '03_measurement_model.pkl'); MP = MM['pixels']
NY, NX = FD['delta'].shape
G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl'); PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
RP = float(FD['sample_plane']['psf_radius_detector_mm'])
xd, yd = (MP[q].to_numpy(float).reshape(NY, NX) for q in ('x_mm', 'y_mm'))
a_ = np.deg2rad(PHI); DIST = (xd - X0) * np.cos(a_) - (yd - Y0) * np.sin(a_)
uu = np.clip(DIST / RP, -1, 1); Fd = 0.5 + (uu * np.sqrt(1 - uu * uu) + np.arcsin(uu)) / np.pi
dl, err, okd = FD['delta'].astype(float), FD['err'].astype(float), FD['ok']; MEAN = float(FD['mean'])
okd = okd & np.isfinite(dl) & np.isfinite(err) & (err > 0) & (np.abs(DIST) < 8) & (np.abs(yd) < 15)
yv = (dl / MEAN - 1)[okd] * 100; wv = 1 / (100 * err / MEAN)[okd] ** 2; dv = DIST[okd]; fv = Fd[okd]
Xf = np.stack([np.ones_like(fv), fv], 1); cv = np.linalg.inv(Xf.T @ (wv[:, None] * Xf)); p = cv @ Xf.T @ (wv * yv)
e2 = np.arange(-8, 8.0001, 0.5); uc2 = 0.5 * (e2[1:] + e2[:-1]); bi2 = np.digitize(dv, e2) - 1
sw = np.bincount(bi2, wv, uc2.size)[:uc2.size]; swy = np.bincount(bi2, wv * yv, uc2.size)[:uc2.size]
d_ = fig.add_axes([0.58, 0.08, 0.38, 0.38])
d_.errorbar(uc2, swy / sw, 1 / np.sqrt(sw), fmt='o', ms=2.2, color=C['data'], elinewidth=0.5, label='delta, 0.5 mm bins (counting)')
uu2 = np.linspace(-8, 8, 200); f2 = 0.5 + (np.clip(uu2 / RP, -1, 1) * np.sqrt(1 - np.clip(uu2 / RP, -1, 1) ** 2) + np.arcsin(np.clip(uu2 / RP, -1, 1))) / np.pi
d_.plot(uu2, p[0] + p[1] * f2, color=C['fit'], lw=0.9, label=f'a + $\\Delta$F: $\\Delta$ = {p[1]:+.2f} $\\pm$ {np.sqrt(cv[1, 1]):.2f} % (counting)')
d_.axvspan(-RP * 0.81, RP * 0.81, color=C['au'], alpha=0.12, lw=0); d_.axvline(0, color=C['au'], lw=0.7, ls=(0, (3, 2))); d_.axhline(0, color=C['ink'], lw=0.4)
d_.set_xlabel('distance from the Au edge (mm)', labelpad=1); d_.set_ylabel(r'$\delta/\bar\delta - 1$ (%)', labelpad=1)
d_.legend(fontsize=5.5, loc='upper left'); d_.set_title('delta across the edge (|y| < 15 mm, |u| < 8 mm)', fontsize=7); label(d_, '(d)', x=-0.14, y=1.05)
fig.savefig(OUT + '.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT + '.pdf', bbox_inches='tight')
print(f'Au step {step:.4f}; band 0.1 < F < 0.9 from {band.min():+.2f} to {band.max():+.2f} mm; chi2/nu ratio vs model {chi:.1f}; delta fit Delta {p[1]:+.3f} +/- {np.sqrt(cv[1, 1]):.3f} %')

# ---- contrast C with the MEASURED gold fraction profile (from (c)): F_meas(u) = (1 - ratio) / (1 - ratio on the Au plateau, u > 3 mm)
plateau = np.nanmean(mu[ok & (uc > 3)]); Fmeas_prof = np.clip((1 - mu) / (1 - plateau), 0, 1)
Fmeas_prof[uc < -6] = 0
dist_all = DIST; okc = FD['ok'] & np.isfinite(dl) & np.isfinite(err) & (err > 0)
Fm = np.interp(dist_all, uc[ok], Fmeas_prof[ok], left=0, right=1)
wc = 1 / (err / MEAN) ** 2
for nm, FF in (('model F (4 mm disc)', Fd), ('measured F profile', Fm)):
    g_ = okc & (Fd >= 0.5); b_ = okc & (Fd < 0.5)
    C_ = np.sum((wc * FF)[g_]) / wc[g_].sum() - np.sum((wc * FF)[b_]) / wc[b_].sum()
    print(f'{nm}: contrast C = {C_:.3f}; pixels with 0.1 < F < 0.9: {int(np.sum(okc & (FF > 0.1) & (FF < 0.9)))}')
