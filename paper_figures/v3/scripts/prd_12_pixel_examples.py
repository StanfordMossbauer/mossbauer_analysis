"""PRD Fig. 12: step-03c per-pixel fit of the fine scan, six example pixels (low / median / high fraction g of the drive velocity seen,
bare and Au side), and the six models on the drive axis and on the axis each pixel sees."""
import numpy as np, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
from prd_10_common import load_inputs, Model, CH, R03C, P03C, OUTD
from joint_pixel_fit import predict
setup()
PX, p = R03C['pixels'], P03C
left = CH.LEFT[PX.pixel_x, PX.pixel_y]; ok = ~PX.at_limit.to_numpy() & (PX.s > 0)
picks = []
for side, m in (('bare', left & ok), ('Au', ~left & ok)):
    g = PX.g[m]
    for lab, q in (('low $g$', 0.02), ('median $g$', 0.5), ('high $g$', 0.98)):
        picks.append(((g - g.quantile(q)).abs().idxmin(), side, lab))
idx = np.array([i for i, _, _ in picks])
I = load_inputs(slice(None), slice(None))
pos = {(a, b): n for n, (a, b) in enumerate(zip(I['iy'], I['ix']))}
sel = np.array([pos[(PX.pixel_x[i], PX.pixel_y[i])] for i in idx])
for key in ('iy', 'ix', 'x', 'y', 'xc', 'yc', 'pw', 'bg', 'rate', 'var', 'tau0', 'k0'):
    I[key] = I[key][sel]
M = Model(I); n = idx.size
s, tau, k = PX.s.to_numpy()[idx], PX.tau.to_numpy()[idx], PX.k.to_numpy()[idx]; c = s * p['dilution']
mod = predict(M, p, s, c, tau, k, slice(0, n))
vt = np.concatenate([M.true_velocity(I['v_drive'], p), M.true_velocity(-I['v_drive'], p)]); keep = I['keep']; gp = PX.g.to_numpy()[idx]
nu = int(keep.sum()) - 3

fig = plt.figure(figsize=(COL2, 6.3))
outer = fig.add_gridspec(3, 1, height_ratios=[1, 1, 0.85], hspace=0.30, left=0.08, right=0.99, top=0.975, bottom=0.065)
top = outer[0:2].subgridspec(2, 3, hspace=0.12, wspace=0.07)
axm = None
for j, (i, side, lab) in enumerate(picks):
    sub = top[j // 3, j % 3].subgridspec(2, 1, height_ratios=[3, 1.2], hspace=0)
    a = fig.add_subplot(sub[0], sharex=axm, sharey=axm); axm = axm or a; ar = fig.add_subplot(sub[1], sharex=axm)
    v = vt * gp[j] * k[j]; o = np.argsort(v); o = o[keep[o]]
    flat = mod[j][keep].max(); y, e, m = I['rate'][j] / flat, np.sqrt(I['var'][j]) / flat, mod[j] / flat
    a.errorbar(v[o], y[o], e[o], fmt='o', ms=1.1, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, capsize=0, zorder=2)
    a.plot(v[o], m[o], color=C['fit'], lw=0.8, zorder=3)
    ar.plot(v[o], ((y - m) / e)[o], 'o', ms=0.9, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.6)
    ar.set_ylim(-4.5, 4.5); ar.set_yticks([-3, 0, 3])
    col = C['au'] if side == 'Au' else C['ink']
    a.text(0.03, 0.04, f"{side}, {lab}\n({PX.x_mm[i]:+.1f}, {PX.y_mm[i]:+.1f}) mm", transform=a.transAxes, fontsize=5.8, va='bottom', color=col)
    a.text(0.97, 0.04, f"$g$ = {gp[j]:.2f}, Fe {PX.thickness_nm[i]:.0f} nm\n$\\chi^2/\\nu$ = {PX.chi2_dof[i]:.2f}", transform=a.transAxes, fontsize=5.8, va='bottom', ha='right')
    a.tick_params(labelbottom=False)
    if j % 3:
        a.tick_params(labelleft=False); ar.tick_params(labelleft=False)
    else:
        a.set_ylabel('rate / off-res.'); ar.set_ylabel('res. ($\\sigma$)')
    if j < 3:
        ar.tick_params(labelbottom=False)
    else:
        ar.set_xlabel('velocity seen by the pixel (mm/s)', labelpad=1)
axm.set_xlim(-5.3, 5.3); axm.set_xticks([-4, -2, 0, 2, 4]); axm.set_ylim(0.72, 1.12)
label(axm, '(a)', x=-0.2, y=1.02)
bot = outer[2].subgridspec(1, 2, wspace=0.07)
b1 = fig.add_subplot(bot[0]); b2 = fig.add_subplot(bot[1], sharey=b1)
cols = plt.cm.viridis(np.linspace(0.0, 0.85, 3))
for j, (i, side, lab) in enumerate(picks):
    T = (mod[j] - I['bg'][j]) / s[j] - p['dilution']; T = T / T[keep].max()
    for ax, v in ((b1, vt), (b2, vt * gp[j] * k[j])):
        o = np.argsort(v); o = o[keep[o]]
        ax.plot(v[o], T[o], lw=0.8, color=cols[j % 3], ls='-' if side == 'bare' else (0, (3, 1.5)), label=f'{side}, $g$ = {gp[j]:.2f}')
b1.set_xlabel('drive velocity (mm/s)', labelpad=1); b2.set_xlabel('velocity seen by the pixel (mm/s)', labelpad=1)
b1.set_ylabel('model (norm.)'); b2.tick_params(labelleft=False)
hs, ls = b1.get_legend_handles_labels()
b1.legend(hs[:3], ls[:3], loc='lower left', fontsize=5.8, handlelength=2.2)
b2.legend(hs[3:], ls[3:], loc='lower right', fontsize=5.8, handlelength=2.2)
for ax in (b1, b2):
    ax.set_xlim(-5.2, 5.2)
label(b1, '(b)', x=-0.11, y=1.06); label(b2, '(c)', x=-0.01, y=1.06)
save(fig, OUTD + 'prd_12_pixel_examples')
for j, (i, side, lab) in enumerate(picks):
    print(side, lab, PX.x_mm[i].round(1), PX.y_mm[i].round(1), gp[j].round(3), PX.thickness_nm[i].round(0), PX.chi2_dof[i].round(3))
print('whole fit chi2/nu', R03C['chi2'] / R03C['ndof'])
