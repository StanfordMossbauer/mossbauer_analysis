"""Drawn sketches (vector, for the Illustrator files): set-up and absorber stack of PRL Fig. 1. Text 6 pt, small notes 5 pt.
Each function draws into a given axes in data units; aspect is fixed by the caller's panel size."""
import numpy as np
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
from figkit import C
from style import piezo

SETUP_MM = (84.0, 87.0)     # printed size of the set-up sketch (w, h) in mm, matches its data aspect 54 x 56
STACK_MM = (80.0, 44.0)


def draw_setup(ax):
    a = ax; a.axis('off'); a.set_xlim(-13, 37.5); a.set_ylim(-30, 24)            # not to scale (aspect free); space for the timing inset at lower left
    XS, XA, XH, XD = 0.0, 16.9, 19.4, 28.4                   # fitted: d_sa 16.87 mm (14 keV gold shadow), d_sd 28.37 mm (122 keV)
    a.add_patch(Rectangle((-10, -25.0), XH + 0.25 + 10, 45.0, fc='#fbf4ef', ec=C['cu'], lw=0.9, joinstyle='miter'))
    a.text(-9, 18.8, 'Cu enclosure', color=C['cu'], fontsize=6, va='top')
    cone = Polygon([[XS, 3], [XD, 19], [XD, -19], [XS, -3]], closed=True, fc='#dde6f2', ec='none', alpha=0.75, zorder=1); a.add_patch(cone)
    for yy in (-12, 0, 9):                                                        # a few photons
        a.add_patch(FancyArrowPatch((XS + 0.6, yy * 3 / 19 * 0.0 + yy * 0.12), (XD - 0.8, yy), arrowstyle='-|>', mutation_scale=5, lw=0.5, color=C['source'], alpha=0.55, zorder=2))
    TL = 0.0; ct, st = 1.0, 0.0                                                # PRL: piezo drawn straight along the beam axis (tilt explained in the PRD, prd_17)
    piezo(a, -0.9 * ct, -0.9 * st, 7.0, 2.6, angle_deg=TL, n=7); a.text(-4.4, -2.0, 'piezo', ha='center', va='top', fontsize=6)
    a.add_patch(Polygon([[3 * s_ * st - d_ * ct, -3 * s_ * ct - d_ * st] for s_, d_ in ((1, 0), (1, 0.9), (-1, 0.9), (-1, 0))], closed=True, fc=C['source'], ec='none', zorder=4))
    a.add_patch(FancyArrowPatch((-6.6, 3.6), (-2.2, 3.6), arrowstyle='<|-|>', mutation_scale=6, lw=0.8, color=C['ink'], zorder=5))
    a.text(-4.4, 4.4, '200 Hz drive', ha='center', va='bottom', fontsize=5)
    a.text(0.5, 4.6, r'$^{57}$Co source', color=C['source'], fontsize=6, va='bottom')
    a.add_patch(Rectangle((XA - 0.5, -15), 0.5, 30, fc=C['fe'], ec='none', zorder=4))
    a.add_patch(Rectangle((XA, -15), 0.45, 15, fc=C['au'], ec='none', zorder=4))
    a.text(XA - 0.6, 16.0, r'$^{57}$Fe absorber', color='#5c677d', fontsize=6, ha='right')
    a.text(XA + 0.45, -18.3, 'Au\nattractor', color='#b07d0a', fontsize=6, ha='right', va='center', linespacing=0.95)
    a.add_patch(Rectangle((XH - 0.25, -24.0), 0.5, 43.0, fc=C['hopg'], ec='none', zorder=4, alpha=0.9))
    a.text(XH + 0.2, 20.8, 'HOPG\nwindow', color=C['hopg'], fontsize=6, ha='center', va='bottom', linespacing=0.95)
    a.add_patch(Rectangle((XD, -19), 0.9, 38, fc=C['det'], ec='none', zorder=4))
    a.text(XD + 0.5, 19.6, 'ePix10k', color=C['det'], fontsize=6, ha='center', va='bottom')
    a.annotate('', (XD + 3.2, 19), (XD + 3.2, -19), arrowprops=dict(arrowstyle='<|-|>', lw=0.6, color=C['ink'], mutation_scale=5))
    a.text(XD + 4.2, 0, '35 × 38 mm$^2$', rotation=90, va='center', fontsize=6)
    a.plot([-12, XD + 1], [0, 0], ls=(0, (4, 3)), lw=0.5, color=C['grey'], zorder=0)
    for x0, x1, t in ((XS, XA, '16.9 mm'), (XA, XD, '11.5 mm')):
        a.annotate('', (x0, -27.3), (x1, -27.3), arrowprops=dict(arrowstyle='|-|', lw=0.6, color=C['ink'], mutation_scale=2.5))
        a.text((x0 + x1) / 2, -28.1, t, ha='center', va='top', fontsize=6)


def draw_stack(ax):
    """Compact absorber stack (not to scale): thin quartz and Au, labels on the right; drawn for a ~46 x 30 mm panel."""
    b = ax; b.axis('off'); b.set_xlim(0, 10); b.set_ylim(-0.5, 4.9)
    X0, X1, XM = 1.0, 3.6, 2.3
    layers = [('quartz', '200 µm', '#e8f0f8', 0.0, 0.6), (r'$^{57}$Fe', '600 nm', C['fe'], 0.6, 1.9),
              ('Ti / Au cap', '2 / 20 nm', '#d9c48c', 1.9, 2.35), ('graphene', '10 nm', '#ffffff', 2.35, 2.8)]
    for name, t, col, y0, y1 in layers:
        b.add_patch(Rectangle((X0, y0), X1 - X0, y1 - y0, fc=col, ec=C['ink'] if name != 'quartz' else 'none', lw=0.4))
        b.text(X1 + 0.3, (y0 + y1) / 2, name, va='center', fontsize=5); b.text(9.95, (y0 + y1) / 2, t, va='center', ha='right', fontsize=5, color='#5c677d')
    for k in range(4):                                                           # fade the substrate downward (broken scale)
        b.add_patch(Rectangle((X0, -0.1 * k - 0.1), X1 - X0, 0.1, fc='#e8f0f8', ec='none', alpha=1 - k / 4))
    b.plot([X0, X0], [-0.4, 0.6], color=C['ink'], lw=0.4); b.plot([X1, X1], [-0.4, 0.6], color=C['ink'], lw=0.4)
    b.add_patch(Rectangle((XM, 2.8), X1 - XM, 0.8, fc=C['au'], ec=C['ink'], lw=0.4))
    b.text(X1 + 0.3, 3.2, 'Au attractor', va='center', fontsize=5); b.text(9.95, 3.2, '200 nm', va='center', ha='right', fontsize=5, color='#5c677d')
    b.plot([XM, XM], [0.6, 2.8], ls=(0, (2, 2)), lw=0.4, color=C['ink'])
    b.text((X0 + XM) / 2, 4.0, 'bare', ha='center', fontsize=5); b.text((XM + X1) / 2, 4.0, 'Au', ha='center', fontsize=5, color='#b07d0a')
    b.add_patch(FancyArrowPatch((0.45, -0.3), (0.45, 3.7), arrowstyle='-|>', mutation_scale=5, lw=0.6, color=C['source']))
    b.text(0.05, 1.7, r'$\gamma$', rotation=0, color=C['source'], fontsize=6, va='center', ha='center')
    b.text(9.95, -0.45, 'not to scale', ha='right', fontsize=5, color=C['grey'], style='italic')


def draw_stack_sem(ax, D):
    """Absorber stack drawing (left, not to scale) and SEM cross-section (right) sharing one column of labels in the middle.
    D = figure_data prl_fig1/c_sem. Axes units: mm (panel W_SS x H_SS)."""
    from figkit import FS, FS_SMALL
    W, H = STACK_SEM_MM; ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    img = D['image']; ny, nx = img.shape; S = np.sin(np.radians(D['tilt_deg']))
    xs0, xs1 = W - 37.0, W; ys0 = 1.0; ys1 = ys0 + 37.0 * ny / nx                  # SEM 36 mm wide
    ax.imshow(img, cmap='gray', extent=(xs0, xs1, ys0, ys1), interpolation='bilinear', aspect='auto', zorder=1)
    ax.add_patch(Rectangle((xs0, ys0), xs1 - xs0, ys1 - ys0, fill=False, ec=C['ink'], lw=0.4, zorder=3))
    ysem = lambda r: ys1 - r / ny * (ys1 - ys0)
    E = D['edges']; xe = xs0 + (E['x'] + 0.5) * (xs1 - xs0) / nx              # traced interfaces (not straight)
    # (interface lines not drawn, user 2026-11-23)
    mm_per_px = (xs1 - xs0) / nx
    Lh = 500 / D['nm_per_px'] * mm_per_px; ax.plot([xs1 - 1.5 - Lh, xs1 - 1.5], [ys0 + 1.4] * 2, color='white', lw=1.0, solid_capstyle='butt', zorder=4)
    ax.text(xs1 - 1.5 - Lh / 2, ys0 + 1.9, '500 nm', color='white', ha='center', va='bottom', fontsize=FS_SMALL, zorder=4)
    Lv = 200 * S / D['nm_per_px'] * mm_per_px; ax.plot([xs0 + 1.5] * 2, [ys0 + 1.0, ys0 + 1.0 + Lv], color='white', lw=1.0, solid_capstyle='butt', zorder=4)
    ax.text(xs0 + 2.3, ys0 + 1.0 + Lv / 2, '200 nm\n(52° tilt)', color='white', ha='left', va='center', fontsize=FS_SMALL, linespacing=0.9, zorder=4)
    # stack drawing (left), same vertical span as the SEM
    X0, X1 = 1.5, 25.0; XM = (X0 + X1) / 2; h = ys1 - ys0
    q0, q1 = ys0, ys0 + 0.22 * h; f1 = ys0 + 0.62 * h; c1 = f1 + 0.07 * h; g1 = c1 + 0.07 * h; a1 = ys1
    bands = dict(quartz=(q0, q1, '#e8f0f8', X0), Fe=(q1, f1, C['fe'], X0), cap=(f1, c1, '#d9c48c', X0), graphene=(c1, g1, '#ffffff', X0), Au=(g1, a1, C['au'], XM))
    for k, (y0, y1, col, xl) in bands.items():
        ax.add_patch(Rectangle((xl, y0), X1 - xl, y1 - y0, fc=col, ec=C['ink'] if k != 'quartz' else 'none', lw=0.4, zorder=2))
    ax.plot([X0, X0], [q0, q1], color=C['ink'], lw=0.4); ax.plot([X1, X1], [q0, q1], color=C['ink'], lw=0.4)
    ax.plot([XM, XM], [q1, g1], ls=(0, (2, 2)), lw=0.4, color=C['ink'])
    ax.text((X0 + XM) / 2, g1 + 0.6, 'bare', ha='center', va='bottom', fontsize=FS_SMALL); ax.text((XM + X1) / 2, a1 + 0.6, 'Au side', ha='center', va='bottom', fontsize=FS_SMALL, color='#b07d0a')
    # shared labels in the middle: (text, design thickness, stack band, SEM layer)
    th = D['thickness_nm']; xm = (X1 + xs0) / 2; hw = 6.0          # label column centred between drawing and SEM
    labels = [('Au attractor', f"~{D['label_thickness_nm']['Au']} nm", 'Au', 'Au'), ('graphene', '10 nm', 'graphene', 'gap'), ('Ti / Au cap', '2 / 20 nm', 'cap', 'gap'),
              (r'$^{57}$Fe', f"~{D['label_thickness_nm']['Fe']} nm", 'Fe', 'Fe'), ('quartz', '200 µm', 'quartz', 'quartz')]
    ylab = np.linspace(ys1 - 0.8, ys0 + 1.2, len(labels))
    for (name, t, sb, lay), yl in zip(labels, ylab):
        ax.text(xm, yl + 0.25, name, ha='center', va='bottom', fontsize=FS_SMALL)
        ax.text(xm, yl - 0.15, t, ha='center', va='top', fontsize=FS_SMALL, color='#5c677d')
        y0, y1 = bands[sb][:2]; ax.plot([X1, xm - hw], [(y0 + y1) / 2, yl], color=C['ink'], lw=0.3)
        a, b = D['layers'][lay]; ax.plot([xm + hw, xs0], [yl, ysem((a + b) / 2)], color=C['ink'], lw=0.3)


STACK_SEM_MM = (80.0, 27.0)
