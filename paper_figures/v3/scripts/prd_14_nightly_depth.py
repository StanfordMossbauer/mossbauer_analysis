"""PRD Fig. 14: (a) the nightly 12-step velocity scan (Apr - Aug, whole detector, fw at +v and bw at -v) with the measurement model
of step 05 (joint calibration, per-pixel amplitudes from the fine scan; one overall scale and offset fitted), (b) the v2 spatial
response: nightly depth (6.1-9.8 V minus parked) measured / model per 8x8 tile, (c) the tile ratios against their counting error."""
import sys, numpy as np, matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; sys.path[:0] = [REPO + '/complete_analysis_v3/tools']
from v2_common import load05
setup()
G = load05(); CH = G['CH']; NY, NX = G['NY'], G['NX']
J = G['delta_for']('joint', pileup=False); S, ok = J['S'], J['ok']
cal = dict(G['CALS']['joint']); okp = G['ok_pix']; k_ = G['K_JOINT'].reshape(-1)[okp]
R = G['rays'](G['PX'][0][okp], G['PX'][1][okp], cal, G['TAU_PIX'].reshape(-1)[okp]); g_ = R['g'] * k_[:, None]
U = np.arange(-1.5, 1.5 + 0.00025, 0.0005); m = ok.reshape(-1)[okp]; s_ = S.reshape(-1)[okp][m]
zn = np.load(CH.OUT['model_cache'] / 'nightly_window_counts_v1.npz'); cnt = zn['counts'].reshape(NY * NX, 2, 12)[okp][m]; nf = zn['nframes'].astype(float)
W = nf * CH.EXPOSURE_MS * G['ACT_N'][None, :]                                   # (2, 12) exposure x activity
v, y, e, mod = [], [], [], []
for kk in range(12):
    for j, sg in ((0, 1), (1, -1)):                                           # fw = +V, bw = -V
        vt = float(G['true_velocity'](np.array([sg * G['V_N'][kk]]), cal)[0]); vp = float(G['true_velocity'](np.array([G['V_N'][kk]]), cal)[0])
        tab = G['make_table'](U, G['PHI_N'][kk], vp, cal['smear'], CH.nightly_line_shift(cal), G['T0_BASE'])
        T = G['read'](R, U, tab, vt * g_)[m]
        c = cnt[:, j, kk].sum(); v.append(sg * G['V_N'][kk]); y.append(c / W[j, kk]); e.append(np.sqrt(c) / W[j, kk]); mod.append((s_ * T).sum())
v, y, e, mod = map(np.array, (v, y, e, mod))
X = np.c_[mod, np.ones_like(mod)]; wts = 1 / e ** 2
infit = np.abs(v) < 0.5 * (G['V_N'][8] + G['V_N'][9])                           # steps 9-11 (11.0-13.5 V) left out: their frame counts are known to be ~1-2 % off (CLAUDE.md, 2026-09-30)
coef = np.linalg.solve(X[infit].T @ (X[infit] * wts[infit, None]), X[infit].T @ (wts * y)[infit]); fit = X @ coef
NU = int(infit.sum()) - 2; chi = float(np.sum((((y - fit) / e) ** 2)[infit]) / NU)
flat = fit.max(); o = np.argsort(v)
used = np.isin(np.round(np.abs(v), 4), np.round(G['V_N'][[0, 5, 6, 7, 8]], 4))
print('chi2/nu', chi, 'coef', coef, 'max |res| %', 100 * np.max(np.abs(y - fit) / flat), 'err/pt %', 100 * np.median(e) / flat)
# smooth model curve: evaluate on a fine velocity grid with the phase interpolated
vf = np.linspace(0, G['V_N'][-1], 60); mf = {1: [], -1: []}
for vv in vf:
    ph = float(np.interp(vv, G['V_N'], G['PHI_N'])); vp = float(G['true_velocity'](np.array([vv]), cal)[0])
    tab = G['make_table'](U, ph, vp, cal['smear'], CH.nightly_line_shift(cal), G['T0_BASE'])
    for sg in (1, -1):
        vt = float(G['true_velocity'](np.array([sg * vv]), cal)[0]); mf[sg].append(coef[0] * (s_ * G['read'](R, U, tab, vt * g_)[m]).sum() + coef[1])
VF = np.r_[-vf[::-1], vf]; MF = np.r_[np.array(mf[-1])[::-1], mf[1]]

Z = np.load(G['CH'].OUT_DIR / 'v2_normalisation_inputs.npz')
rt, rte = Z['depth_ratio_tile'], Z['depth_ratio_tile_err']; gd = np.isfinite(rt)
from utility.spatial_utils import convert_image
img = convert_image(np.where(np.isfinite(np.repeat(np.repeat(rt, 8, 0), 8, 1)), np.repeat(np.repeat(rt, 8, 0), 8, 1), np.nan))
pull = ((rt - 1) / rte)[gd]; real = np.sqrt(max(np.var(rt[gd]) - np.mean(rte[gd] ** 2), 0))
print('tiles', gd.sum(), 'sd', np.std(rt[gd]), 'median err', np.median(rte[gd]), 'real', real)

fig = plt.figure(figsize=(COL2, 2.35))
a = fig.add_axes([0.065, 0.40, 0.33, 0.56]); ar = fig.add_axes([0.065, 0.15, 0.33, 0.25], sharex=a)
a.plot(VF, MF / flat, color=C['fit'], lw=0.8, zorder=2)
for u, mfc, mec in ((used, C['data'], C['data']), (infit & ~used, C['grey'], C['grey']), (~infit, 'w', C['grey'])):
    a.errorbar(v[u], y[u] / flat, e[u] / flat, fmt='o', ms=2.5, mfc=mfc, mec=mec, mew=0.6, ecolor=C['grey'], elinewidth=0.5, capsize=0, zorder=3)
a.set_ylabel('rate / off-res. level'); a.tick_params(labelbottom=False)
a.text(0.97, 0.06, f'whole detector\n$\\chi^2/\\nu$ = {chi:.0f} ($\\nu$ = {NU})', transform=a.transAxes, ha='right', va='bottom', fontsize=6.3)
a.text(0.03, 0.06, 'black: depth steps\nopen: not fitted', transform=a.transAxes, fontsize=5.8, va='bottom')
ar.plot(v[infit], 100 * ((y - fit) / flat)[infit], 'o', ms=2.0, color=C['data'], mec='none'); ar.plot(v[~infit], 100 * ((y - fit) / flat)[~infit], 'o', ms=2.0, mfc='w', mec=C['grey'], mew=0.6); ar.axhline(0, color=C['fit'], lw=0.6)
ar.set_ylabel('res. (%)'); ar.set_xlabel('velocity (mm/s)', labelpad=1)
label(a, '(a)', x=-0.16, y=1.04)

b = fig.add_axes([0.49, 0.15, 0.22, 0.81])
EXT = (-19.2, 19.2, 17.6, -17.6)
im = b.imshow(100 * (img - 1), extent=EXT, cmap='RdBu_r', vmin=-3, vmax=3, interpolation='nearest')
b.set_xlim(-19.2, 19.2); b.set_ylim(17.6, -17.6); b.set_xticks([-15, 0, 15]); b.set_yticks([-15, 0, 15]); b.set_xlabel('x (mm)', labelpad=1); b.set_ylabel('y (mm)', labelpad=0)
cax = inset_axes(b, width='5%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=b.transAxes, borderpad=0)
cb = fig.colorbar(im, cax=cax); cax.set_title('%', fontsize=6.3, pad=3, loc='left'); cb.outline.set_linewidth(0.4); cax.tick_params(length=2, labelsize=6)
b.text(0.5, 1.01, 'depth: measured / model', transform=b.transAxes, ha='center', va='bottom', fontsize=6.3)
label(b, '(b)', x=-0.2, y=1.06)

cc = fig.add_axes([0.82, 0.15, 0.17, 0.81])
cc.hist(pull, bins=np.linspace(-16, 16, 65), density=True, color=C['band2'], ec='none')
xx = np.linspace(-16, 16, 400); cc.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color=C['ink'], lw=0.7)
cc.set_xlabel('(ratio $-$ 1) / error', labelpad=1); cc.set_ylabel('tiles (norm.)', labelpad=1); cc.set_yticks([0, 0.2, 0.4]); cc.set_ylim(0, 0.56)
cc.text(0.03, 0.97, f'tile error {100 * np.median(rte[gd]):.2f}%\nstructure {100 * real:.2f}%', transform=cc.transAxes, va='top', fontsize=5.8)
label(cc, '(c)', x=-0.2, y=1.06)
save(fig, REPO + '/paper_figures/v3/prd/prd_14_nightly_depth')
