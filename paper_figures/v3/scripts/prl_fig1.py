"""PRL Fig. 1: (a) set-up sketch, (b) absorber stack, (c) drive velocity and camera exposures. Drawn, no data."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch
from style import setup, C, COL2, label, save, piezo
setup()
OUT = '/home/analysis/mossbauer_analysis/paper_figures/v3/prl/fig1_setup'
fig = plt.figure(figsize=(COL2, 3.0))
axa = fig.add_axes([0.0, 0.0, 0.50, 1.0]); axb = fig.add_axes([0.53, 0.43, 0.46, 0.57]); axc = fig.add_axes([0.585, 0.08, 0.40, 0.30])

# ---------------- (a) set-up ----------------
a = axa; a.set_aspect('equal'); a.axis('off'); a.set_xlim(-13, 41); a.set_ylim(-29, 27)
XS, XA, XH, XD = 0.0, 22.0, 24.5, 32.0
a.add_patch(Rectangle((-10, -21), 34.5, 42, fc='#fbf4ef', ec=C['cu'], lw=0.9, joinstyle='miter'))
a.text(-9, 19.2, 'Cu enclosure', color=C['cu'], fontsize=7, va='top')
cone = Polygon([[XS, 3], [XD, 19], [XD, -19], [XS, -3]], closed=True, fc='#dde6f2', ec='none', alpha=0.75, zorder=1); a.add_patch(cone)
for yy in (-12, 0, 9):                                                        # a few photons
    a.add_patch(FancyArrowPatch((XS + 0.6, yy * 3 / 19 * 0.0 + yy * 0.12), (XD - 0.8, yy), arrowstyle='-|>', mutation_scale=5, lw=0.5, color=C['source'], alpha=0.55, zorder=2))
TL = 24.5; ct, st = np.cos(np.radians(TL)), np.sin(np.radians(TL))          # effective drive axis (axial + in-phase lateral), step-03 fit
piezo(a, -0.9 * ct, -0.9 * st, 7.0, 2.6, angle_deg=TL, n=7); a.text(-5.2, -4.4, 'piezo', ha='center', va='top', fontsize=7)
a.add_patch(Polygon([[3 * s_ * st - d_ * ct, -3 * s_ * ct - d_ * st] for s_, d_ in ((1, 0), (1, 0.9), (-1, 0.9), (-1, 0))], closed=True, fc=C['source'], ec='none', zorder=4))
a.add_patch(FancyArrowPatch((1.0 * ct, 1.0 * st), (8.5 * ct, 8.5 * st), arrowstyle='<|-|>', mutation_scale=6, lw=0.9, color=C['ink'], zorder=5))
a.text(8.5 * ct - 0.2, 8.5 * st + 0.8, '200 Hz drive', ha='center', va='bottom', fontsize=6.5)
a.text(0.5, -4.6, r'$^{57}$Co source', color=C['source'], fontsize=7, va='top')
a.add_patch(Rectangle((XA - 0.5, -15), 0.5, 30, fc=C['fe'], ec='none', zorder=4))
a.add_patch(Rectangle((XA, -15), 0.45, 15, fc=C['au'], ec='none', zorder=4))
a.text(XA - 0.6, 16.0, r'$^{57}$Fe absorber', color='#5c677d', fontsize=7, ha='right')
a.text(XA - 0.8, -16.4, 'Au half', color='#b07d0a', fontsize=7, ha='right', va='top')
a.add_patch(Rectangle((XH - 0.25, -20), 0.5, 40, fc=C['hopg'], ec='none', zorder=4, alpha=0.9))
a.text(XH + 0.2, 22.2, 'HOPG\nwindow', color=C['hopg'], fontsize=7, ha='center', va='bottom', linespacing=0.95)
a.add_patch(Rectangle((XD, -19), 0.9, 38, fc=C['det'], ec='none', zorder=4))
a.text(XD + 0.5, 20.4, 'ePix10k', color=C['det'], fontsize=7, ha='center', va='bottom')
a.annotate('', (XD + 3.2, 19), (XD + 3.2, -19), arrowprops=dict(arrowstyle='<|-|>', lw=0.6, color=C['ink'], mutation_scale=5))
a.text(XD + 4.2, 0, '35 × 38 mm$^2$', rotation=90, va='center', fontsize=7)
a.plot([-12, XD + 1], [0, 0], ls=(0, (4, 3)), lw=0.5, color=C['grey'], zorder=0)
for x0, x1, t in ((XS, XA, '22 mm'), (XA, XD, '10 mm')):
    a.annotate('', (x0, -24.5), (x1, -24.5), arrowprops=dict(arrowstyle='|-|', lw=0.6, color=C['ink'], mutation_scale=2.5))
    a.text((x0 + x1) / 2, -25.8, t, ha='center', va='top', fontsize=7)
label(a, '(a)', x=0.06, y=0.98)

# ---------------- (b) absorber stack (not to scale) ----------------
b = axb; b.axis('off'); b.set_xlim(0, 10); b.set_ylim(-0.6, 6.6)
X0, X1, XM = 1.4, 5.4, 3.4
layers = [('quartz substrate', '200 µm', '#e8f0f8', 0.0, 1.35), (r'$^{57}$Fe', '600 nm', C['fe'], 1.35, 2.75),
          ('Ti / Au cap', '2 / 20 nm', '#d9c48c', 2.75, 3.3), ('graphene', '10 nm', '#ffffff', 3.3, 3.85)]
for name, t, col, y0, y1 in layers:
    b.add_patch(Rectangle((X0, y0), X1 - X0, y1 - y0, fc=col, ec=C['ink'] if name != 'quartz substrate' else 'none', lw=0.5))
    b.text(X1 + 0.35, (y0 + y1) / 2, f'{name}', va='center', fontsize=7); b.text(9.95, (y0 + y1) / 2, t, va='center', ha='right', fontsize=7, color='#5c677d')
for k in range(6):                                                           # fade the substrate downward (broken scale)
    b.add_patch(Rectangle((X0, -0.1 * k - 0.1), X1 - X0, 0.1, fc='#e8f0f8', ec='none', alpha=1 - k / 6))
b.plot([X0, X0], [-0.55, 1.35], color=C['ink'], lw=0.5); b.plot([X1, X1], [-0.55, 1.35], color=C['ink'], lw=0.5)
b.add_patch(Rectangle((XM, 3.85), X1 - XM, 1.4, fc=C['au'], ec=C['ink'], lw=0.5))
b.text(X1 + 0.35, 4.55, 'Au attractor', va='center', fontsize=7); b.text(9.95, 4.55, '200 nm', va='center', ha='right', fontsize=7, color='#5c677d')
b.plot([XM, XM], [1.35, 3.85], ls=(0, (2, 2)), lw=0.5, color=C['ink'])
b.text((X0 + XM) / 2, 5.6, 'bare', ha='center', fontsize=7); b.text((XM + X1) / 2, 5.6, 'Au side', ha='center', fontsize=7, color='#b07d0a')
b.add_patch(FancyArrowPatch((0.6, -0.4), (0.6, 5.2), arrowstyle='-|>', mutation_scale=6, lw=0.8, color=C['source']))
b.text(0.25, 2.4, r'$\gamma$, 14.4 keV', rotation=90, color=C['source'], fontsize=7, va='center', ha='center')
b.text(9.95, -0.55, 'not to scale', ha='right', fontsize=6, color=C['grey'], style='italic')
label(b, '(b)', x=0.03, y=1.0)

# ---------------- (c) drive velocity and exposures ----------------
c = axc; T, TAU, V0 = 5.0, 1.6, 0.158
t = np.linspace(-1.3, 11.3, 2000); v = V0 * np.cos(2 * np.pi * t / T)
c.plot(t, v, color=C['grey'], lw=0.8)
for k in range(3):
    for t0, col in ((k * T, C['fw']), (k * T + T / 2, C['bw'])):
        if t0 > 11: continue
        c.axvspan(t0 - TAU / 2, t0 + TAU / 2, color=col, alpha=0.12, lw=0)
        m = np.abs(t - t0) <= TAU / 2; c.plot(t[m], v[m], color=col, lw=1.8, solid_capstyle='round')
c.text(0, V0 * 1.22, 'fw', color=C['fw'], ha='center', fontsize=7); c.text(T / 2, -V0 * 1.42, 'bw', color=C['bw'], ha='center', fontsize=7)
c.annotate('', (T + T / 2 - TAU / 2, -V0 * 1.32), (T + T / 2 + TAU / 2, -V0 * 1.32), arrowprops=dict(arrowstyle='<|-|>', lw=0.5, color=C['ink'], mutation_scale=4))
c.text(T + T / 2, -V0 * 1.42, '1.6 ms', va='top', ha='center', fontsize=6.5)
c.annotate('', (T, V0 * 1.25), (2 * T, V0 * 1.25), arrowprops=dict(arrowstyle='<|-|>', lw=0.5, color=C['ink'], mutation_scale=4))
c.text(1.5 * T, V0 * 1.35, '5 ms', ha='center', fontsize=6.5)
c.axhline(0, color=C['grey'], lw=0.4, ls=(0, (2, 2)))
c.set_xlim(-1.3, 11.3); c.set_ylim(-0.33, 0.25); c.set_yticks([-0.16, 0, 0.16]); c.set_xticks([0, 2.5, 5, 7.5, 10])
c.set_xlabel('time (ms)', labelpad=1); c.set_ylabel('source velocity\n(mm/s)', labelpad=1)
c.spines[['top', 'right']].set_visible(False); c.tick_params(top=False, right=False)
label(c, '(c)', x=-0.2, y=1.12)
save(fig, OUT)
