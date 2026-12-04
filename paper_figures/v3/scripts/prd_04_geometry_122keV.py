"""PRD Fig. 4 (chain step 02): 122 keV photopeak intensity and its geometry fit (source-detector distance d_sd, source centre).
(a) data, (b) model, (c) data/model - 1 per pixel; (d, e) column / row marginals (median over |y|, |x| < 15 mm) with the model and
their residuals; (f) residual against the distance from the source foot, bare and Au side. Saved products only."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from prd_00_common import setup, C, COL2, label, save, OD, OUTD, dmap, sides
setup()
G2 = pd.read_pickle(OD + '02_geometry_122keV.pkl')
X, Y, V = G2['x_physical_mm'], G2['y_physical_mm'], G2['valid_physical']
D, EFF = G2['counts_122_physical'], G2['efficiency_122_physical']
MOD = D / EFF                                                  # model of step 02 (EFF = data / model)
SQ = 15.0; SQUARE = V & (np.abs(X) < SQ) & (np.abs(Y) < SQ)
med = np.nanmedian(D[SQUARE]); dat = np.where(V, D, np.nan) / med; mod = np.where(V, MOD, np.nan) / med; res = dat / mod
p, e, fit = G2['fit']['p'], G2['fit']['err'], G2['fit']
print(f"d_sd {p['d_sd']:.3f}+/-{e['d_sd']:.3f}, src ({p['x_s']:+.3f}, {p['y_s']:+.3f}), chi2/dof {fit['chi2_dof']:.2f}, rms {fit['rms_pct']:.2f}%, median {med:.4g} counts/pixel")
OUT = OUTD + 'prd_04_geometry_122keV'


def draw(dat, mod, res, src, OUT, lim=(0.4, 1.3), annot='', edge=None, edge_x0=None, ylim_f=(-3, 3)):
    fig = plt.figure(figsize=(COL2, 4.3))
    W, H, y0 = 0.235, 0.42, 0.545
    axs = [fig.add_axes([0.06 + j * 0.325, y0, W, H]) for j in range(3)]
    for j, (ax, img, vv, cm, cbl) in enumerate(zip(axs, (dat, mod, 100 * (res - 1)), (lim, lim, (-3, 3)), ('viridis', 'viridis', 'RdBu_r'),
                                                ('data', 'model', 'res. (%)'))):
        dmap(fig, ax, img, *vv, cmap=cm, cbl=cbl, yl=(j == 0))
        ax.plot(SQ * np.array([-1, 1, 1, -1, -1]), SQ * np.array([-1, -1, 1, 1, -1]), color=C['ink'], lw=0.5, ls=(0, (3, 2)))
        ax.plot(*src, '+', color='k' if j < 2 else C['ink'], ms=5, mew=0.8)
        if edge is not None: ax.plot(*edge, color=C['au'] if j < 2 else C['ink'], lw=0.7, ls=(0, (4, 2)))
        sides(ax); label(ax, '(%s)' % 'abc'[j], x=-0.12 if j == 0 else -0.04, y=1.09)
    # marginals
    for j, (axis, coord, xl) in enumerate(((0, X[0], 'x (mm)'), (1, Y[:, 0], 'y (mm)'))):
        M = V & np.isfinite(mod) & (np.abs(Y if axis == 0 else X) < SQ)
        dd, mm, rr = (np.where(M, a, np.nan) for a in (dat, mod, res))
        qd = np.nanpercentile(dd, (10, 50, 90), axis=axis); qm = np.nanmedian(mm, axis=axis); qr = np.nanmedian(rr, axis=axis)
        ax = fig.add_axes([0.075 + j * 0.325, 0.215, W, 0.25]); ar = fig.add_axes([0.075 + j * 0.325, 0.085, W, 0.12], sharex=ax)
        ax.fill_between(coord, qd[0], qd[2], color=C['band2'], alpha=0.6, lw=0, label='data 10-90%')
        ax.plot(coord, qd[1], color=C['data'], lw=0.9, label='data median'); ax.plot(coord, qm, color=C['fit'], lw=0.8, label='model median')
        ar.plot(coord, 100 * (qr - 1), color=C['data'], lw=0.6); ar.axhline(0, color=C['fit'], lw=0.6)
        for a in (ax, ar):
            [a.axvline(s, color=C['grey'], lw=0.5, ls=':') for s in (-SQ, SQ)]
            if edge is not None and axis == 0: a.axvspan(edge_x0, 19.2, color=C['au'], alpha=0.08, lw=0)
        ax.set_xlim(np.nanmin(coord), np.nanmax(coord)); ar.set_ylim(-3, 3); ar.set_yticks([-2, 0, 2]); ax.tick_params(labelbottom=False)
        ax.set_ylabel('intensity / med.', labelpad=1); ar.set_ylabel('res. (%)', labelpad=1); ar.set_xlabel(xl, labelpad=1)
        ax.text(0.5, 0.04, 'median over |%s| < 15 mm' % ('y' if axis == 0 else 'x'), transform=ax.transAxes, ha='center', fontsize=6)
        if j == 0: ax.legend(loc='upper left', fontsize=5.5, handlelength=1.2, borderaxespad=0.2)
        label(ax, '(%s)' % 'de'[j], x=-0.2, y=1.08)
    # residual against radius
    ax = fig.add_axes([0.735, 0.085, 0.235, 0.38]); r0 = np.hypot(X - src[0], Y - src[1])
    for side, col, lb in ((X < -1, C['bw'], 'bare (x < -1 mm)'), (X > 1, C['au'], 'Au side (x > 1 mm)')):
        m = V & side & np.isfinite(res); rb = np.round(r0[m] / 0.5) * 0.5; ur = np.unique(rb)
        ax.plot(ur, [100 * (np.nanmedian(res[m][rb == u]) - 1) for u in ur], '.-', color=col, ms=2, lw=0.7, label=lb)
    [ax.axvline(s, color=C['grey'], lw=0.5, ls=':') for s in (SQ, SQ * np.sqrt(2))]
    ax.axhline(0, color=C['ink'], lw=0.5); ax.set_ylim(*ylim_f); ax.set_xlim(0, 24.5)
    ax.set_xlabel('distance from source foot (mm)', labelpad=1); ax.set_ylabel('data/model - 1 (%)', labelpad=1)
    ax.legend(loc='lower left', fontsize=5.5, handlelength=1.2); label(ax, '(f)', x=-0.16, y=1.06)
    ax.text(0.03, 0.97, annot, transform=ax.transAxes, va='top', fontsize=6, linespacing=1.3)
    save(fig, OUT)


if __name__ == '__main__':
    annot = (f"$d_{{sd}}$ = {p['d_sd']:.3f} $\\pm$ {e['d_sd']:.3f} mm\nsource ({p['x_s']:+.3f}, {p['y_s']:+.3f}) mm\n"
             f"$\\chi^2/\\nu$ = {fit['chi2_dof']:.1f}, rms {fit['rms_pct']:.2f}%")
    draw(dat, mod, res, (p['x_s'], p['y_s']), OUT, lim=(0.65, 1.2), annot=annot)
