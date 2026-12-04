"""PRD Fig. 20: v2 headline delta map at 1x1, 4x4, 8x8, 16x16 pixel averaging (% from the detector mean), noise and real variation
annotated (as final_delta.py section 1), with the column / row marginals at each averaging below."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_20_maps_averaging'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']
G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
iy, ix = P.pixel_x.values.astype(int), P.pixel_y.values.astype(int)
d, e, ok = FD['delta'][iy, ix].astype(float), FD['err'][iy, ix].astype(float), FD['ok'][iy, ix]
m = ok & np.isfinite(d) & np.isfinite(e) & (e > 0)
x, y, d, e = P.x_mm.values[m], P.y_mm.values[m], d[m], e[m]
MEAN = float(FD['mean'])
N = 384; g = 0.1; gx = np.floor((x + 19.2) / g).astype(int); gy = np.floor((y + 19.2) / g).astype(int)
W = np.zeros((N, N)); V = np.zeros((N, N)); W[gy, gx] = 1 / e ** 2; V[gy, gx] = d
def block(n):
    w = W.reshape(N // n, n, N // n, n); v = V.reshape(N // n, n, N // n, n); sw = w.sum((1, 3)); full = (w > 0).sum((1, 3)) >= max(1, n * n // 2)
    return np.where(full, (w * v).sum((1, 3)) / np.where(sw > 0, sw, 1), np.nan), np.where(full, 1 / np.sqrt(np.where(sw > 0, sw, 1)), np.nan)
def real_var(mb, eb):
    k = np.isfinite(mb); r = (mb[k] - np.average(mb[k], weights=1 / eb[k] ** 2)) / MEAN
    return 100 * np.sqrt(max(np.var(r) - np.mean((eb[k] / MEAN) ** 2), 0)), 100 * np.sqrt(np.mean((eb[k] / MEAN) ** 2))
def profile(axis, n):                         # axis 0: column profile (mean over rows) in bins of n columns
    sw = W.sum(axis); sv = (W * V).sum(axis); sw, sv = sw.reshape(-1, n).sum(1), sv.reshape(-1, n).sum(1); k = sw > 0
    return np.where(k, sv / np.where(k, sw, 1), np.nan), np.where(k, 1 / np.sqrt(np.where(k, sw, 1)), np.nan)
BINS = [(1, 30), (4, 10), (8, 5), (16, 4)]
fig = plt.figure(figsize=(COL2, 3.55))
VAR = {}
for j, (n, rng) in enumerate(BINS):
    a = fig.add_axes([0.035 + j * 0.245, 0.36, 0.19, 0.56])
    mb, eb = block(n); VAR[n] = real_var(mb, eb); rv, ns = FD["variation_by_bin"][n]   # annotate the chain numbers (final_delta.py)
    im = a.imshow(100 * (mb / MEAN - 1), extent=[-19.2, 19.2, 19.2, -19.2], cmap='RdBu_r', vmin=-rng, vmax=rng, interpolation='nearest')
    s_ = np.array([-25, 25]); a.plot(X0 + s_ * np.sin(np.deg2rad(PHI)), Y0 + s_ * np.cos(np.deg2rad(PHI)), color=C['ink'], lw=0.5, ls=(0, (4, 2)))
    a.plot([-15, 15, 15, -15, -15], [-15, -15, 15, 15, -15], color=C['ink'], lw=0.6, ls=(0, (2, 1.5))); a.set_xlim(-18.6, 18.6); a.set_ylim(18.6, -18.6); a.set_xticks([-15, 0, 15]); a.set_yticks([-15, 0, 15])
    a.set_xlabel('x (mm)', labelpad=0)
    if j == 0: a.set_ylabel('y (mm)', labelpad=0)
    else: a.set_yticklabels([])
    a.text(0.0, 1.10, (f'{n}$\\times${n} pixels' if n > 1 else 'per pixel'), transform=a.transAxes, fontsize=7, va='bottom')
    a.text(0.0, 1.015, f'noise {ns:.2f}%, real {rv:.2f}%', transform=a.transAxes, fontsize=6, va='bottom', color='#5f6368')
    cax = inset_axes(a, width='5%', height='60%', loc='lower left', bbox_to_anchor=(1.03, 0.0, 1, 1), bbox_transform=a.transAxes, borderpad=0)
    cb = fig.colorbar(im, cax=cax, ticks=[-rng, 0, rng]); cb.outline.set_linewidth(0.4); cax.tick_params(length=1.5, labelsize=6); cax.set_title('%', fontsize=6, pad=2)
    label(a, f'({"abcd"[j]})', x=-0.04 if j else -0.16, y=1.2)
print(f'detector mean {MEAN:.4e} = {MEAN * EV_PER_DELTA:.3e} eV;', {k: tuple(round(v, 2) for v in t) for k, t in VAR.items()}, '(final_delta:', FD['variation_by_bin'], ')')
cols = {1: C['grey'], 4: C['band2'], 8: C['band1'], 16: C['fit']}
xc = -19.2 + g * (np.arange(N) + 0.5)
for k, (axis, xl) in enumerate(((0, 'x (mm): bare | Au'), (1, 'y (mm): top | bottom'))):
    a = fig.add_axes([0.07 + k * 0.49, 0.07, 0.42, 0.19])
    for n, _ in BINS:
        pm, pe = profile(axis, n); cc = xc.reshape(-1, n).mean(1)
        if n == 1: a.fill_between(cc, 100 * ((pm - pe) / MEAN - 1), 100 * ((pm + pe) / MEAN - 1), color=cols[n], alpha=0.35, lw=0, label='per pixel line')
        else: a.errorbar(cc, 100 * (pm / MEAN - 1), 100 * pe / MEAN, fmt='o-', ms=1.6, lw=0.6, elinewidth=0.5, color=cols[n], label=f'{n} lines')
    a.axhline(0, color=C['ink'], lw=0.4); a.set_xlim(-18.6, 18.6); a.set_ylim(-4, 4); a.set_yticks([-3, 0, 3])
    if axis == 0: a.axvline(X0, color=C['au'], lw=0.7, ls=(0, (3, 2)))
    a.set_xlabel(xl, labelpad=0); a.set_ylabel(r'$\delta/\bar\delta-1$ (%)' if k == 0 else '', labelpad=0)
    label(a, f'({"ef"[k]})', x=-0.08 if k == 0 else -0.04, y=1.12)
    a.text(0.01, 0.97, 'column profile' if axis == 0 else 'row profile', transform=a.transAxes, fontsize=6.5, va='top')
    if k == 1: a.legend(fontsize=5.5, ncol=4, loc='lower right', handlelength=1.2, columnspacing=0.8)
save(fig, OUT)
