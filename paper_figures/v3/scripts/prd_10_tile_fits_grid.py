"""PRD Fig. 10: fine big velocity scan on nine 8x8-pixel tiles spread over the detector, with the measurement model
(step-03c shared parameters; per tile amplitude s and Fe thickness fitted), residuals in % of the off-resonance level."""
import numpy as np, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
from prd_10_common import load_group, nearest_units, pick, fit_units, OUTD
setup()
G = 8; XS, YS = (-12, 0, 12), (-12, 0, 12)
I = load_group(G); sel = nearest_units(I, [(x, y) for y in YS for x in XS]); J = pick(I, sel); F = fit_units(J)
keep = F['keep']; vt = F['vt']; o = np.argsort(vt); o = o[keep[o]]

fig = plt.figure(figsize=(COL2, 6.0))
gs = fig.add_gridspec(3, 3, hspace=0.10, wspace=0.07, left=0.085, right=0.99, top=0.99, bottom=0.065)
axm = None
for n in range(9):
    r, cidx = divmod(n, 3)
    sub = gs[r, cidx].subgridspec(2, 1, height_ratios=[3, 1.15], hspace=0.0)
    a = fig.add_subplot(sub[0], sharex=axm, sharey=axm); axm = axm or a
    ar = fig.add_subplot(sub[1], sharex=axm)
    flat = F['model'][n][keep].max()
    y, e, m = J['rate'][n] / flat, np.sqrt(J['var'][n]) / flat, F['model'][n] / flat
    a.errorbar(vt[o], y[o], e[o], fmt='o', ms=1.3, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.4, capsize=0, zorder=2)
    a.plot(vt[o], m[o], color=C['fit'], lw=0.8, zorder=3)
    ar.plot(vt[o], 100 * (y - m)[o], 'o', ms=1.0, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.6)
    ar.set_ylim(-1.3, 1.3); ar.set_yticks([-1, 0, 1])
    a.text(0.03, 0.05, f"({round(J['xc'][n] * 1e3) + 0:+d}, {round(J['yc'][n] * 1e3) + 0:+d}) mm\n$g$ = {F['g'][n]:.2f}", transform=a.transAxes, fontsize=6, va='bottom')
    a.text(0.97, 0.05, f"Fe {F['tau'][n] * 605:.0f} nm\n$\\chi^2/\\nu$ = {F['chi2_dof'][n]:.2f}", transform=a.transAxes, fontsize=6, va='bottom', ha='right')
    a.tick_params(labelbottom=False)
    if cidx:
        a.tick_params(labelleft=False); ar.tick_params(labelleft=False)
    else:
        a.set_ylabel('rate / off-res. level'); ar.set_ylabel('res. (%)')
    if r < 2:
        ar.tick_params(labelbottom=False)
    else:
        ar.set_xlabel('drive velocity (mm/s)')
    a.set_xlim(-5.2, 5.2)
axm.set_ylim(0.71, 1.06)
save(fig, OUTD + 'prd_10_tile_fits_grid')
for n in range(9):
    print(f"tile ({J['xc'][n]*1e3:+.1f},{J['yc'][n]*1e3:+.1f}) g {F['g'][n]:.3f} Fe {F['tau'][n]*605:.0f} chi2/nu {F['chi2_dof'][n]:.3f} (nu {F['nu']}) dip {1 - (F['model'][n]/F['model'][n][keep].max())[keep].min():.3f}")
