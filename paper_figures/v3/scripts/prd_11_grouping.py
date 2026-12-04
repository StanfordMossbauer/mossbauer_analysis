"""PRD Fig. 11: the same place of the detector fitted as one pixel and as 4x4, 8x8 and 16x16 tiles (nested, sharing their centre):
the counting noise shrinks with the tile size while the measurement model keeps describing the scan."""
import numpy as np, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
from prd_10_common import load_group, pick, fit_units, OUTD, CH
setup()
TARGET = (-6.0, -6.0)                                                     # mm, bare side, upper half
I16 = load_group(16); ok = I16['npix'] == 256
i16 = np.where(ok, np.hypot(I16['xc'] * 1e3 - TARGET[0], I16['yc'] * 1e3 - TARGET[1]), np.inf).argmin()
a, b = int(I16['iy'][i16]), int(I16['ix'][i16])
want = {1: (16 * a + 8, 16 * b + 8), 4: (4 * a + 2, 4 * b + 2), 8: (2 * a + 1, 2 * b + 1), 16: (a, b)}
U = {}
for g in (1, 4, 8, 16):
    I = I16 if g == 16 else load_group(g)
    j = np.nonzero((I['iy'] == want[g][0]) & (I['ix'] == want[g][1]))[0]; assert j.size == 1, g
    J = pick(I, j); U[g] = (J, fit_units(J))
    print(g, 'centre', J['xc'] * 1e3, J['yc'] * 1e3, 'pixels', J['npix'], 'g', U[g][1]['g'], 'Fe', U[g][1]['tau'] * 605, 'chi2/nu', U[g][1]['chi2_dof'], U[g][1]['nu'])

fig = plt.figure(figsize=(COL2, 2.55))
gs = fig.add_gridspec(1, 4, wspace=0.08, left=0.075, right=0.995, top=0.98, bottom=0.16)
axm = None
for n, g in enumerate((1, 4, 8, 16)):
    J, F = U[g]; keep = F['keep']; v = F['vt'] * F['g'][0]; o = np.argsort(v); o = o[keep[o]]
    sub = gs[n].subgridspec(2, 1, height_ratios=[3, 1.3], hspace=0.0)
    ax = fig.add_subplot(sub[0], sharex=axm, sharey=axm); axm = axm or ax; ar = fig.add_subplot(sub[1], sharex=axm)
    flat = F['model'][0][keep].max(); y, e, m = J['rate'][0] / flat, np.sqrt(J['var'][0]) / flat, F['model'][0] / flat
    ax.errorbar(v[o], y[o], e[o], fmt='o', ms=1.2, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.35, capsize=0, zorder=2)
    ax.plot(v[o], m[o], color=C['fit'], lw=0.8, zorder=3)
    res = (y - m) / e; pct = 100 * np.median(e[keep])
    ar.plot(v[o], res[o], 'o', ms=1.0, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.6)
    ar.set_ylim(-4.5, 4.5); ar.set_yticks([-3, 0, 3])
    name = 'single pixel' if g == 1 else f'{g}$\\times${g} tile'
    ax.text(0.04, 0.05, f"{name}\n$\\chi^2/\\nu$ = {F['chi2_dof'][0]:.2f}", transform=ax.transAxes, fontsize=6.3, va='bottom')
    ax.text(0.96, 0.05, f"error/point\n{pct:.2g}%", transform=ax.transAxes, fontsize=6.3, va='bottom', ha='right')
    ax.tick_params(labelbottom=False)
    if n:
        ax.tick_params(labelleft=False); ar.tick_params(labelleft=False)
    else:
        ax.set_ylabel('rate / off-res. level'); ar.set_ylabel('res. ($\\sigma$)')
    ar.set_xlabel('velocity seen (mm/s)', labelpad=1)
axm.set_xlim(-4.6, 4.6); axm.set_ylim(0.77, 1.10)
J, F = U[16]
ax.text(0.5, 0.97, f"centre ({J['xc'][0] * 1e3:+.1f}, {J['yc'][0] * 1e3:+.1f}) mm, $g$ = {F['g'][0]:.2f}", transform=ax.transAxes, fontsize=6, va='top', ha='center')
save(fig, OUTD + 'prd_11_grouping')
