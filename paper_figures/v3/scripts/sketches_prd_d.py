"""Drawn sketches (vector, for the Illustrator files) of PRD Figs. 32 (RTD bridges + polarity timing) and 33 (technical scheme).
Text 6 pt, small notes 5 pt. Each function draws into a given axes in data units; the printed size (w, h) in mm is given
next to it and matches the data aspect.
Facts: quarter bridge dV = alpha V_exc dT / 4, alpha 0.00385 /K, V_exc 2 V -> 1.925 mV/K (thermal.ipynb); +/-2 V reversed every ~21 s,
demodulated (V+ - V-)/2; component values undocumented (generic labels). Scheme facts: CLAUDE.md, thermal.ipynb, sql.py."""
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch, Circle
from figkit import C, FS, FS_SMALL
from style import piezo

LW = 0.6
BRIDGE_MM = (84.0, 49.0)       # data 10.8 x 6.3
TIMING_MM = (170.0, 22.0)      # data free (aspect auto)
SCHEME_MM = (178.0, 86.3)      # data 100 x 48.5


# ======================= Fig. 32 =======================
def _resistor(ax, p, q, col=C['ink'], lab=None, side=1.0, fc=None, n=6, amp=0.16, frac=0.42):
    p, q = np.array(p, float), np.array(q, float); v = q - p; L = np.hypot(*v); u = v / L; nrm = np.array([-u[1], u[0]])
    a, b = p + u * L * (0.5 - frac / 2), p + u * L * (0.5 + frac / 2)
    ax.plot(*np.c_[p, a], color=C['ink'], lw=LW); ax.plot(*np.c_[b, q], color=C['ink'], lw=LW)
    if fc is not None:                                          # RTD: shaded body
        w = amp * 1.25; cs = np.array([a + nrm * w, b + nrm * w, b - nrm * w, a - nrm * w])
        ax.fill(cs[:, 0], cs[:, 1], color=fc, alpha=0.35, lw=0, zorder=1)
    t = np.linspace(0, 1, 2 * n + 1); off = np.r_[0, np.tile([1, -1], n)[:2 * n - 1], 0] * amp
    pts = a[None] + (b - a)[None] * t[:, None] + nrm[None] * off[:, None]
    ax.plot(pts[:, 0], pts[:, 1], color=col, lw=LW * 1.2, zorder=2, solid_joinstyle='miter')
    if lab:
        ax.text(*((a + b) / 2 + nrm * side * 0.55), lab, ha='center', va='center', fontsize=FS, color=col)


def _bridge(ax, arms, title, out_lab, formula):
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-4.5, 6.3); ax.set_ylim(-3.0, 3.3)
    A, Rn, B, Ln = (0, 1.6), (1.6, 0), (0, -1.6), (-1.6, 0)
    (l1, c1, f1), (l2, c2, f2), (l3, c3, f3), (l4, c4, f4) = arms
    _resistor(ax, A, Ln, c1, l1, -1.25, f1); _resistor(ax, A, Rn, c2, l2, 1.25, f2)
    _resistor(ax, Ln, B, c3, l3, -1.25, f3); _resistor(ax, Rn, B, c4, l4, 1.25, f4)
    for p in (A, Rn, B, Ln): ax.add_patch(Circle(p, 0.06, fc=C['ink'], ec='none', zorder=4))
    xs = -3.0                                                    # excitation between top and bottom node
    ax.plot([0, 0, xs, xs], [1.6, 2.3, 2.3, 0.42], color=C['ink'], lw=LW)
    ax.plot([0, 0, xs, xs], [-1.6, -2.3, -2.3, -0.42], color=C['ink'], lw=LW)
    ax.add_patch(Circle((xs, 0), 0.42, fc='white', ec=C['ink'], lw=LW, zorder=3))
    sq = np.array([[-0.24, -0.12], [-0.24, 0.12], [0, 0.12], [0, -0.12], [0.24, -0.12], [0.24, 0.12]])
    ax.plot(xs + sq[:, 0], sq[:, 1], color=C['source'], lw=0.8, zorder=4)
    ax.text(xs - 0.55, 0, r'$\pm V_\mathrm{exc}$' + '\n2 V', ha='right', va='center', fontsize=FS)
    YO = -2.0; dash = dict(color=C['det'], lw=LW, ls=(0, (2.5, 1.5)))          # output between left and right node
    ax.plot([-1.6, -1.6, -0.14], [0, YO, YO], **dash)
    th = np.linspace(np.pi, 0, 20); ax.plot(0.14 * np.cos(th), YO + 0.14 * np.sin(th), **dash)   # hop over the bottom wire
    ax.plot([0.14, 2.35], [YO, YO], **dash); ax.plot([1.6, 2.35], [0, 0], **dash)
    ax.add_patch(Rectangle((2.35, -2.3), 1.1, 2.6, fc='#eef3fa', ec=C['det'], lw=LW))
    ax.text(2.9, -1.0, r'$V$', ha='center', va='center', fontsize=FS + 1, color=C['det'])
    ax.annotate('', (4.25, -1.0), (3.45, -1.0), arrowprops=dict(arrowstyle='-|>', lw=LW, color=C['det'], mutation_scale=5))
    ax.text(4.35, -1.0, out_lab, ha='left', va='center', fontsize=FS, color=C['det'])
    ax.text(-3.4, 2.95, title, ha='left', va='center', fontsize=FS)
    ax.text(0, -2.8, formula, ha='center', fontsize=FS_SMALL)


def draw_abs_bridge(ax):
    _bridge(ax, [(r'$R_\mathrm{RTD}$', C['source'], C['source']), (r'$R_\mathrm{ref}$', C['ink'], None),
                 (r'$R_\mathrm{ref}$', C['ink'], None), (r'$R_\mathrm{ref}$', C['ink'], None)], 'absolute bridge',
            '$V_\\mathrm{abs}$\n(rtd_abs)', r'$\Delta V \simeq \frac{1}{4}\,\alpha\,V_\mathrm{exc}\,\Delta T = 1.925$ mV/K')


def draw_diff_bridge(ax):
    _bridge(ax, [(r'$R_\mathrm{RTD,1}$', C['source'], C['source']), (r'$R_\mathrm{ref}$', C['ink'], None),
                 (r'$R_\mathrm{RTD,2}$', C['source'], C['source']), (r'$R_\mathrm{ref}$', C['ink'], None)], 'differential bridge',
            '$V_\\mathrm{diff}$\n(rtd_diff)', r'$\Delta V \propto T_1 - T_2$')


def draw_timing(ax):
    c = ax; P = 21.0; t = np.linspace(0, 130, 2600); pol = np.where((t // P) % 2 == 0, 1, -1)
    c.plot(t, 2 * pol, color=C['source'], lw=0.8, drawstyle='steps-post')
    c.plot(t, 0.9 * pol, color=C['det'], lw=0.8, drawstyle='steps-post')
    c.axhline(0, color=C['grey'], lw=0.3, ls=(0, (2, 2)))
    c.text(132, 2, r'$V_\mathrm{exc}$ = $\pm$2 V', color=C['source'], fontsize=FS, va='center')
    c.text(132, -0.9, 'bridge output', color=C['det'], fontsize=FS, va='center')
    c.annotate('', (0, 2.75), (P, 2.75), arrowprops=dict(arrowstyle='<|-|>', lw=0.4, color=C['ink'], mutation_scale=3))
    c.text(P / 2, 3.0, '~21 s', ha='center', va='bottom', fontsize=FS_SMALL)
    c.annotate('', (P, -1.75), (3 * P, -1.75), arrowprops=dict(arrowstyle='<|-|>', lw=0.4, color=C['ink'], mutation_scale=3))
    c.text(2 * P, -1.95, r'one $(+,-)$ pair:  $V = (V_+ - V_-)/2$', ha='center', va='top', fontsize=FS_SMALL)
    c.set_xlim(0, 150); c.set_ylim(-3.4, 3.6); c.axis('off')


# ======================= Fig. 33 =======================
def draw_scheme(ax):
    ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(-0.5, 48); ax.set_aspect('equal')

    def box(x, y, w, h, title, lines=(), ec=C['ink'], fc='white'):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=LW))
        ax.text(x + 0.9, y + h - 0.9, title, fontsize=FS, va='top', ha='left', color=ec, fontweight='bold')
        for i, s in enumerate(lines):
            ax.text(x + 0.9, y + h - 3.4 - 2.15 * i, s, fontsize=FS_SMALL, va='top', ha='left', color=C['ink'])

    def arrow(p, q, col=C['grey'], txt=None, toff=(0, 0.8), both=False, rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='<|-|>' if both else '-|>', mutation_scale=4, lw=0.5, color=col,
                                     connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
        if txt:
            m = (np.array(p) + np.array(q)) / 2 + np.array(toff)
            ax.text(*m, txt, fontsize=FS_SMALL, ha='center', va='center', color=C['ink'])

    # apparatus
    ax.add_patch(Rectangle((1.5, 19.5), 38.5, 27, fc='#fbf4ef', ec=C['cu'], lw=0.8, joinstyle='miter'))
    ax.text(2.6, 45.6, 'Cu enclosure', color=C['cu'], fontsize=FS, va='top')
    YC = 33.0; XS, XA, XH, XD = 10.5, 25.0, 28.0, 34.5
    ax.add_patch(Polygon([[XS, YC + 1.2], [XD, YC + 9.5], [XD, YC - 9.5], [XS, YC - 1.2]], fc='#dde6f2', ec='none', alpha=0.8))
    piezo(ax, 7.0, YC, 3.0, 4.4, n=5)                    # fast piezo (face at x = 7)
    piezo(ax, 9.8, YC, 2.6, 3.2, n=4, fc='#f4f1e8')      # slow piezo, carries the source
    ax.add_patch(Rectangle((9.8, YC - 1.8), 0.7, 3.6, fc=C['source'], ec='none', zorder=4))
    ax.text(5.5, YC + 2.9, 'fast', fontsize=FS_SMALL, ha='center'); ax.text(8.5, YC + 2.3, 'slow', fontsize=FS_SMALL, ha='center')
    ax.text(7.0, YC + 5.4, 'piezo stage', fontsize=FS, ha='center')
    ax.text(11.0, YC + 2.0, r'$^{57}$Co', fontsize=FS, ha='left', va='bottom', color=C['source'])
    ax.add_patch(Rectangle((XA - 0.4, YC - 7.5), 0.4, 15, fc=C['fe'], ec='none'))
    ax.add_patch(Rectangle((XA, YC - 7.5), 0.35, 7.5, fc=C['au'], ec='none'))
    ax.text(XA - 0.2, YC + 10.5, r'$^{57}$Fe absorber' + '\n(Au half)', fontsize=FS, ha='center', va='bottom', color='#5c677d', linespacing=0.95)
    for yy in (YC + 6.0, YC + 3.6, YC - 5.0):            # the three RTDs on the sample
        ax.add_patch(Rectangle((XA - 1.4, yy - 0.35), 0.9, 0.7, fc='white', ec=C['source'], lw=0.5))
    ax.text(XA - 1.9, YC + 4.8, 'RTDs', fontsize=FS_SMALL, ha='right', va='center', color=C['source'])
    ax.add_patch(Rectangle((XH - 0.25, YC - 9.5), 0.5, 19, fc=C['hopg'], ec='none', alpha=0.9))
    ax.text(XH + 0.3, YC - 10.2, 'HOPG\nwindow', fontsize=FS_SMALL, ha='center', va='top', color=C['hopg'], linespacing=0.95)
    ax.add_patch(Rectangle((XD, YC - 9.5), 0.9, 19, fc=C['det'], ec='none'))
    ax.text(XD + 0.4, YC + 10.3, 'ePix10k', fontsize=FS, ha='center', color=C['det'])

    # instruments and the 1 Hz slow-control bus
    BY, BH = 3.2, 12.3
    inst = [(1.5, 12.6, 'fast drive', [r'200 Hz, 1.8 V$_\mathrm{pp}$', '= 0.158 mm/s peak', r'lock-in: $A$, $\varphi$'], C['ink'], 'white'),
            (15.3, 12.4, 'slow piezo', ['current source,', r'$\pm$19 nA; sign', 'flips every 300 s'], C['ink'], 'white'),
            (28.1, 11.6, 'RTD bridges', ['abs. + diff.', r'$\pm$2 V, reversed', 'every ~21 s'], C['source'], '#fbeef0'),
            (40.9, 10.0, 'chiller', [r'$T_\mathrm{cam}$', '= 22.000 °C'], C['det'], '#eef3fa'),
            (52.1, 12.6, 'environment', ['chamber, room T,', 'humidity,', 'pressure'], C['hopg'], '#eef6f0')]
    for x, w, t, L, ec, fc in inst:
        box(x, BY, w, BH, t, L, ec=ec, fc=fc)
        ax.plot([x + w / 2, x + w / 2], [BY, 1.3], color=C['grey'], lw=0.5)
    ax.add_patch(FancyArrowPatch((8.0, 1.3), (71.0, 1.3), arrowstyle='-|>', mutation_scale=4, lw=0.5, color=C['grey'], shrinkA=0, shrinkB=0))
    ax.text(67.0, 2.1, '1 Hz', fontsize=FS_SMALL, ha='center', color=C['grey'])
    arrow((5.5, BY + BH), (5.5, YC - 2.2), C['ink'], both=True)
    arrow((21.5, BY + BH), (8.5, YC - 1.6), C['ink'], rad=-0.2)
    arrow((33.9, BY + BH), (XA - 1.4, YC - 5.0), C['source'], both=True, rad=0.2)
    arrow((45.9, BY + BH), (XD + 0.9, YC - 8.0), C['det'], both=True, rad=-0.15)

    # data side
    box(46.0, 33.0, 21.0, 13.5, 'DAQ host (.4)', ['exposures 1.6 ms; fw / bw', 'alternate every 2.5 ms', 'L1: zero-suppressed, 50 ADU', 'raw 1/100, L0 1/s'], ec=C['det'], fc='#eef3fa')
    arrow((35.4, 37.0), (46.0, 40.0), C['det'], txt='frames', toff=(0, 1.3))
    box(46.0, 19.5, 21.0, 9.5, '/data (local)', ['10-disk RAID5', 'raw / L0 / L1 files'], ec=C['det'])
    arrow((56.5, 33.0), (56.5, 29.0), C['det'])
    box(71.0, 19.5, 27.5, 27.0, 'analysis host (.2)', ['two 2.5 GbE links', '/data2: local disk, NFS-exported', '/data3, /data4: NAS stores',
                                                        'histograms, blocks, fits,', 'this analysis'], ec=C['ink'])
    arrow((67.0, 24.0), (71.0, 24.0), C['det'], both=True, txt='NFS', toff=(0, 1.1))
    box(71.0, -0.2, 27.5, 15.7, 'slow control (MySQL)', ['slowcontrol.science_run1', r'$V_\mathrm{pp}$, $A$, $\varphi$, $I_\mathrm{sp}$, RTD polarity,',
                                                         r'rtd_abs, rtd_diff, $T$, $T_\mathrm{cam}$, ...', '1 record / s'], ec=C['ink'], fc=C['light'])
    arrow((84.75, 15.5), (84.75, 19.5), C['grey'], txt='SELECT', toff=(4.0, 0))
