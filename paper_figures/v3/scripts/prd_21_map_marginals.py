"""PRD Fig. 21: v2 headline delta in 8x8-pixel blocks (0.8 mm, % from the detector mean) with the column profile (top) and the row
profile (right), weighted means in bins of 8 lines with their counting errors; dashed: the gold edge fitted in step 4 (right = Au)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, C, COL1, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_21_map_marginals'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']; G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
iy, ix = P.pixel_x.values.astype(int), P.pixel_y.values.astype(int)
d, e, ok = FD['delta'][iy, ix].astype(float), FD['err'][iy, ix].astype(float), FD['ok'][iy, ix]
m = ok & np.isfinite(d) & np.isfinite(e) & (e > 0); x, y, d, e = P.x_mm.values[m], P.y_mm.values[m], d[m], e[m]
MEAN = float(FD['mean']); N, g, n = 384, 0.1, 8
gx = np.floor((x + 19.2) / g).astype(int); gy = np.floor((y + 19.2) / g).astype(int)
W = np.zeros((N, N)); V = np.zeros((N, N)); W[gy, gx] = 1 / e ** 2; V[gy, gx] = d
w4 = W.reshape(N // n, n, N // n, n); v4 = V.reshape(N // n, n, N // n, n); sw = w4.sum((1, 3)); full = (w4 > 0).sum((1, 3)) >= n * n // 2
MB = np.where(full, (w4 * v4).sum((1, 3)) / np.where(sw > 0, sw, 1), np.nan)
def profile(axis):
    s1 = W.sum(axis).reshape(-1, n).sum(1); s2 = (W * V).sum(axis).reshape(-1, n).sum(1); k = s1 > 100
    return np.where(k, 100 * (s2 / np.where(k, s1, 1) / MEAN - 1), np.nan), np.where(k, 100 / np.sqrt(np.where(k, s1, 1)) / MEAN, np.nan)
cc = -19.2 + g * n * (np.arange(N // n) + 0.5)
pc, ec = profile(0); pr, er = profile(1)
for nm, p_, e_ in (('column', pc, ec), ('row', pr, er)):
    k = np.isfinite(p_); w_ = 1 / e_[k] ** 2; mu = np.sum(w_ * p_[k]) / w_.sum()
    print(f'{nm} profile (8-line bins): chi2/dof against constant {np.sum(w_ * (p_[k] - mu) ** 2) / (k.sum() - 1):.1f} ({k.sum()} bins), error median {np.median(e_[k]):.2f}%')
print(f'detector mean {MEAN:.4e} = {MEAN * EV_PER_DELTA:.3e} eV; 1% of delta = {0.01 * MEAN * EV_PER_DELTA:.2e} eV')
fig = plt.figure(figsize=(COL1, 3.2))
L, B, S = 0.15, 0.10, 0.58; H = S * COL1 / 3.2
a = fig.add_axes([L, B, S, H])
im = a.imshow(100 * (MB / MEAN - 1), extent=[-19.2, 19.2, 19.2, -19.2], cmap='RdBu_r', vmin=-5, vmax=5, interpolation='nearest')
s_ = np.array([-25, 25]); a.plot(X0 + s_ * np.sin(np.deg2rad(PHI)), Y0 + s_ * np.cos(np.deg2rad(PHI)), color=C['ink'], lw=0.7, ls=(0, (4, 2)))
a.plot([-15, 15, 15, -15, -15], [-15, -15, 15, 15, -15], color=C['ink'], lw=0.6, ls=(0, (2, 1.5))); a.set_xlim(-18.6, 18.6); a.set_ylim(18.6, -18.6); a.set_xticks([-15, 0, 15]); a.set_yticks([-15, 0, 15])
a.set_xlabel('x (mm)', labelpad=0); a.set_ylabel('y (mm)', labelpad=0)
at = fig.add_axes([L, B + H + 0.015, S, 0.20], sharex=a)
at.fill_between(cc, pc - ec, pc + ec, color=C['band2'], lw=0, step=None); at.plot(cc, pc, 'o-', ms=1.5, lw=0.6, color=C['band1'])
at.axhline(0, color=C['ink'], lw=0.4); at.axvline(X0, color=C['au'], lw=0.7, ls=(0, (3, 2))); at.set_ylim(-2.5, 2.5); at.set_yticks([-2, 0, 2])
at.tick_params(labelbottom=False); at.text(0.02, 0.05, 'bare', transform=at.transAxes, fontsize=6.5); at.text(0.98, 0.05, 'Au', transform=at.transAxes, fontsize=6.5, ha='right', color='#b07d0a'); at.set_ylabel(r'$\delta/\bar\delta-1$ (%)', labelpad=1, fontsize=6.5)
ar = fig.add_axes([L + S + 0.015, B, 0.20, H], sharey=a)
ar.fill_betweenx(cc, pr - er, pr + er, color=C['band2'], lw=0); ar.plot(pr, cc, 'o-', ms=1.5, lw=0.6, color=C['band1'])
ar.axvline(0, color=C['ink'], lw=0.4); ar.set_xlim(-2.5, 2.5); ar.set_xticks([-2, 0, 2]); ar.tick_params(labelleft=False)
ar.set_xlabel(r'$\delta/\bar\delta-1$ (%)', labelpad=1, fontsize=6.5)
cax = fig.add_axes([L + S + 0.04, B + H + 0.08, 0.15, 0.025])
cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-5, 0, 5]); cb.outline.set_linewidth(0.4); cax.tick_params(length=1.5, labelsize=6)
cax.set_title(r'$\delta/\bar\delta-1$ (%)', fontsize=6, pad=2)
save(fig, OUT)
