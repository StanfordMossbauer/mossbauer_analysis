"""PRD Fig. 2 (chain step 01a): fw/bw energy offset and width difference. Per 8x8 tile, fw - bw of the main data is fitted over
100-400 ADU as k T + q rho + eps (-rho') + (w/2) rho'' (T = nightly OFF - ON of the same pixels). (a) offset eps, (b) width
difference w (negative: bw wider), main data; (c, d) detector means of eps and w by month and for the two velocity scans."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from prd_00_common import setup, C, COL2, label, save, OD, OUTD, dmap, sides, phys
setup()
S = pd.read_pickle(OD + '01a_fw_bw_shape.pkl'); M = S['products']['main']; ok = S['tile_ok']
big = lambda t: phys(np.kron(np.where(ok, t, np.nan), np.ones((8, 8))))
Q = S['quadrants']; QA = Q[Q.quadrant == 'all'].set_index('product')
chi = M['chi2_tile'][ok]; print('chi2/dof per tile median', np.median(chi), 'all', QA.loc['main', ['chi2_dof', 'chi2_dof_without_shape']].values)
fig = plt.figure(figsize=(COL2, 2.45))
a = fig.add_axes([0.055, 0.15, 0.235, 0.75]); dmap(fig, a, 1e3 * big(M['eps_tile']), -40, 40, 'RdBu_r', r'$\epsilon$ (mADU)', ticks=[-40, -20, 0, 20, 40])
sides(a); label(a, '(a)', x=-0.14, y=1.1)
b = fig.add_axes([0.385, 0.15, 0.235, 0.75]); dmap(fig, b, big(M['w_tile']), -0.12, 0.12, 'RdBu_r', r'$w$ (ADU$^2$)', ticks=[-0.1, -0.05, 0, 0.05, 0.1], yl=False)
sides(b); label(b, '(b)', x=-0.03, y=1.1)
names = ['month:2026%02d' % m for m in range(4, 10)] + ['nightly', 'big_scan']; lab = ['Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'night', 'fine']
xs = np.arange(len(names)); xs = np.where(xs >= 6, xs + 0.5, xs)
c = fig.add_axes([0.785, 0.555, 0.205, 0.37]); d = fig.add_axes([0.785, 0.15, 0.205, 0.37], sharex=c)
for ax, key, err, sc, yl, ref in ((c, 'eps_mADU', 'eps_err_mADU', 1, r'$\epsilon$ (mADU)', QA.loc['main', 'eps_mADU']), (d, 'w', 'w_err', 1, r'$w$ (ADU$^2$)', QA.loc['main', 'w'])):
    v, e = QA.loc[names, key].values * sc, QA.loc[names, err].values * sc
    ax.errorbar(xs[:6], v[:6], e[:6], fmt='o', ms=2.5, color=C['data'], elinewidth=0.6, capsize=0)
    ax.errorbar(xs[6:], v[6:], e[6:], fmt='s', ms=2.5, color=C['det'], elinewidth=0.6, capsize=0)
    ax.axhline(ref, color=C['fit'], lw=0.7, ls=(0, (3, 2))); ax.axhline(0, color=C['grey'], lw=0.4); ax.set_ylabel(yl, labelpad=1)
c.text(0.03, 0.05, 'dashed: whole main data', transform=c.transAxes, fontsize=5.5, va='bottom', color=C['fit'])
c.tick_params(labelbottom=False); d.set_xticks(xs); d.set_xticklabels(lab, fontsize=5.5); label(c, '(c)', x=-0.3, y=1.12); label(d, '(d)', x=-0.3, y=1.08)
a.text(0.0, -0.2, f"tile fit $\\chi^2/\\nu$: median {np.median(chi):.3f} (detector {QA.loc['main', 'chi2_dof']:.3f}; {QA.loc['main', 'chi2_dof_without_shape']:.2f} without $\\epsilon$, $w$)",
       transform=a.transAxes, fontsize=6, va='top')
save(fig, OUTD + 'prd_02_fwbw_shape')
