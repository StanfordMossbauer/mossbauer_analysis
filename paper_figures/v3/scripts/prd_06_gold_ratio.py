"""PRD Fig. 6 (chain step 04): the Au step in the 14.4 keV intensity. (a) per-pixel 14 keV data / (step-04 model without Au),
the projected Au edge dashed; (b) the same against the signed distance from the projected edge (perpendicular, detector plane),
|y| < 15 mm, whole detector (top and bottom together), 0.1 mm bins (mean +/- error of the mean), with the model's Au factor 1 - f_Au (1 - exp(-tau sec theta))
(f_Au = fraction of the 4 mm source disc seen through the Au). Input 04_gold_ratio_per_pixel.npz (tools/gold_ratio_per_pixel.py)."""
import numpy as np, matplotlib.pyplot as plt
from prd_00_common import setup, C, COL2, label, save, OD, OUTD, dmap, sides, chi2nu, AU_TXT
setup()
Z = np.load(OD + '04_gold_ratio_per_pixel.npz')
X, Y, V, RN, RF = Z['X'], Z['Y'], Z['valid'], Z['ratio_nogold'], Z['ratio_full']
GM = RN / RF                                                  # model Au factor (full model / model without Au)
k = float(Z['d_sd'] / Z['d_sa']); xs, ys = float(Z['x_s']), float(Z['y_s']); phi = float(Z['phi_e']); xe = float(Z['x_e'])
cyg = np.linspace(-40, 40, 400); ex, ey = xs + (xe + cyg * np.tan(np.deg2rad(phi)) - xs) * k, ys + (cyg - ys) * k
xline = lambda y: np.interp(y, ey, ex)
U = (X - xline(Y)) * np.cos(np.deg2rad(phi))                 # signed distance from the projected edge, > 0 on the Au side
ref = np.nanmedian(RN[V & (U < -3) & (np.abs(U) < 6) & (np.abs(Y) < 15)])
R = RN / ref
fig = plt.figure(figsize=(COL2, 2.6))
a = fig.add_axes([0.06, 0.15, 0.29, 0.78])
dmap(fig, a, np.where(V, R, np.nan), 0.88, 1.04, cmap='viridis', cbl='ratio', ticks=[0.88, 0.92, 0.96, 1.0, 1.04])
a.plot(ex, ey, color='w', lw=0.8, ls=(0, (4, 2))); a.plot(xs, ys, '+', color='w', ms=5, mew=0.8); sides(a); label(a, '(a)', x=-0.14, y=1.08)
b = fig.add_axes([0.51, 0.15, 0.46, 0.78]); edges = np.arange(-6, 6.0001, 0.1); uc = 0.5 * (edges[1:] + edges[:-1])
txt = []
for sel, col, lb, mk in ((np.abs(Y) > 0.5, C['ink'], 'whole detector', 'o'),):
    m = V & sel & (np.abs(Y) < 15) & np.isfinite(R) & (np.abs(U) < 6); bi = np.digitize(U[m], edges) - 1
    n = np.bincount(bi, minlength=uc.size)[:uc.size].astype(float)
    s1 = np.bincount(bi, R[m], uc.size)[:uc.size]; s2 = np.bincount(bi, R[m] ** 2, uc.size)[:uc.size]; g = np.bincount(bi, GM[m], uc.size)[:uc.size]
    mu = s1 / np.maximum(n, 1); er = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mu ** 2, 0) / np.maximum(n - 1, 1)); gm = g / np.maximum(n, 1)
    ok = n > 20; nb = np.nanmean(mu[ok & (uc < -3)]); mu, er = mu / nb, er / nb       # normalised to the bare side (-6 < u < -3 mm)
    b.errorbar(uc[ok], mu[ok], er[ok], fmt=mk, ms=1.8, mfc=col, mec='none', ecolor=col, elinewidth=0.4, capsize=0, label=lb, alpha=0.9)
    b.plot(uc[ok], gm[ok], color=C['fit'], lw=1.0)
    c2, nu = chi2nu(mu[ok], gm[ok], er[ok], 0); txt.append(f'$\\chi^2/\\nu$ = {c2:.0f} ($\\nu$ = {nu})')
    print(lb, 'chi2/nu', c2, nu, 'step', np.nanmean(mu[ok & (uc > 3)]) / np.nanmean(mu[ok & (uc < -3)]) - 1)
us = [(0 - xline(yy)) * np.cos(np.deg2rad(phi)) for yy in (-15, 15)]; b.axvspan(min(us), max(us), color=C['grey'], alpha=0.25, lw=0)
b.text(np.mean(us), 0.62, 'detector\nseam', transform=b.get_xaxis_transform(), ha='center', fontsize=5.5, color='0.35')
b.axvline(0, color=C['au'], lw=0.8, ls=(0, (3, 2))); b.axvspan(0, 6, color=C['au'], alpha=0.08, lw=0)
b.set_xlim(-6, 6); b.set_xlabel('distance from the projected Au edge on the detector (mm)', labelpad=1); b.set_ylabel('14 keV data / model w/o Au (norm.)', labelpad=1)
b.text(0.98, 0.97, 'Au side', transform=b.transAxes, ha='right', va='top', color=AU_TXT, fontsize=7)
b.text(0.02, 0.03, '\n'.join(txt) + f"\nline: model Au factor (Au abs. {100 * float(Z['gold_abs']):.2f}% on axis)", transform=b.transAxes, fontsize=6, va='bottom')
label(b, '(b)', x=-0.13, y=1.05)
save(fig, OUTD + 'prd_06_gold_ratio')
