"""PRD Fig. 32: RTD Wheatstone bridges on the sample. Drawn, no data (except the timing panel, which is schematic).
(a) absolute bridge: one RTD against three reference resistors;  (b) differential bridge: two RTDs in adjacent arms;
(c) excitation polarity reversal and demodulation.
Circuit facts: quarter-bridge small-signal conversion dV = V_exc alpha dT / 4 with alpha = 0.00385 /K (Pt), V_exc = 2 V
-> 1.925 mV/K (/data/analysis/other_things/thermal.ipynb, V2T); excitation rtd_voltage_set = +/-2 V reversed every ~21 s;
outputs rtd_abs / rtd_diff in the slow control, demodulated as (V+ - V-)/2 over adjacent opposite-polarity blocks.
Component values are not documented: labelled generically.
"""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from style import setup, C, COL2, label, save
setup()
OUT = '/home/analysis/mossbauer_analysis/paper_figures/v3/prd/prd_32_rtd_bridge'
LW = 0.7

def resistor(ax, p, q, col=C['ink'], lab=None, side=1, fc=None, n=6, amp=0.16, frac=0.42):
    p, q = np.array(p, float), np.array(q, float); v = q - p; L = np.hypot(*v); u = v / L; nrm = np.array([-u[1], u[0]])
    a, b = p + u * L * (0.5 - frac / 2), p + u * L * (0.5 + frac / 2)
    ax.plot(*np.c_[p, a], color=C['ink'], lw=LW); ax.plot(*np.c_[b, q], color=C['ink'], lw=LW)
    if fc is not None:                                          # RTD: shaded body
        w = amp * 1.25; cs = np.array([a + nrm * w, b + nrm * w, b - nrm * w, a - nrm * w])
        ax.fill(cs[:, 0], cs[:, 1], color=fc, alpha=0.35, lw=0, zorder=1)
    t = np.linspace(0, 1, 2 * n + 1); off = np.r_[0, np.tile([1, -1], n)[:2 * n - 1], 0] * amp
    pts = a[None] + (b - a)[None] * t[:, None] + nrm[None] * off[:, None]
    ax.plot(pts[:, 0], pts[:, 1], color=col, lw=LW * 1.2, zorder=2)
    if lab:
        m = (a + b) / 2 + nrm * side * 0.55
        ax.text(*m, lab, ha='center', va='center', fontsize=7, color=col)

def dot(ax, p): ax.add_patch(Circle(p, 0.06, fc=C['ink'], ec='none', zorder=4))

def bridge(ax, arms, title, out_lab):
    """diamond: top A, right R, bottom B, left L. Excitation between A and B, output between L and R."""
    A, Rn, B, Ln = (0, 1.6), (1.6, 0), (0, -1.6), (-1.6, 0)
    (lab1, c1, f1), (lab2, c2, f2), (lab3, c3, f3), (lab4, c4, f4) = arms
    resistor(ax, A, Ln, c1, lab1, side=-1.25, fc=f1); resistor(ax, A, Rn, c2, lab2, side=1.25, fc=f2)
    resistor(ax, Ln, B, c3, lab3, side=-1.25, fc=f3); resistor(ax, Rn, B, c4, lab4, side=1.25, fc=f4)
    for p in (A, Rn, B, Ln): dot(ax, p)
    # excitation source on the far left, wired to A and B
    xs = -3.0
    ax.plot([0, 0, xs, xs], [1.6, 2.3, 2.3, 0.42], color=C['ink'], lw=LW)
    ax.plot([0, 0, xs, xs], [-1.6, -2.3, -2.3, -0.42], color=C['ink'], lw=LW)
    ax.add_patch(Circle((xs, 0), 0.42, fc='white', ec=C['ink'], lw=LW, zorder=3))
    sq = np.array([[-0.24, -0.12], [-0.24, 0.12], [0, 0.12], [0, -0.12], [0.24, -0.12], [0.24, 0.12]])
    ax.plot(xs + sq[:, 0], sq[:, 1], color=C['source'], lw=0.9, zorder=4)
    ax.text(xs - 0.55, 0, r'$\pm V_\mathrm{exc}$' + '\n2 V', ha='right', va='center', fontsize=7)
    # output to the voltmeter on the right
    xm = 3.0
    YO = -2.0; dash = dict(color=C['det'], lw=LW, ls=(0, (2.5, 1.5)))
    ax.plot([-1.6, -1.6, -0.14], [0, YO, YO], **dash)                      # left node down, under the bridge
    th = np.linspace(np.pi, 0, 20); ax.plot(0.14 * np.cos(th), YO + 0.14 * np.sin(th), **dash)   # hop over the B wire
    ax.plot([0.14, 2.35], [YO, YO], **dash)
    ax.plot([1.6, 2.35], [0, 0], **dash)
    ax.add_patch(FancyBboxPatch((2.35, -2.3), 1.1, 2.6, boxstyle='round,pad=0,rounding_size=0.15', fc='#eef3fa', ec=C['det'], lw=LW))
    ax.text(2.9, -1.0, r'$V$', ha='center', va='center', fontsize=9, color=C['det'])
    ax.annotate('', (4.25, -1.0), (3.45, -1.0), arrowprops=dict(arrowstyle='-|>', lw=LW, color=C['det'], mutation_scale=6))
    ax.text(4.35, -1.0, out_lab, ha='left', va='center', fontsize=7, color=C['det'])
    ax.text(-3.4, 2.95, title, ha='left', va='center', fontsize=7.5)

fig = plt.figure(figsize=(COL2, 2.75))
axa = fig.add_axes([0.0, 0.30, 0.47, 0.70]); axb = fig.add_axes([0.50, 0.30, 0.47, 0.70]); axc = fig.add_axes([0.07, 0.07, 0.88, 0.20])
for ax in (axa, axb):
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-4.5, 6.3); ax.set_ylim(-3.0, 3.3)
ref = (C['ink'], None)
bridge(axa, [(r'$R_\mathrm{RTD}$', C['source'], C['source']), (r'$R_\mathrm{ref}$', C['ink'], None),
             (r'$R_\mathrm{ref}$', C['ink'], None), (r'$R_\mathrm{ref}$', C['ink'], None)], 'absolute bridge', '$V_\\mathrm{abs}$\n(rtd_abs)')
bridge(axb, [(r'$R_\mathrm{RTD,1}$', C['source'], C['source']), (r'$R_\mathrm{ref}$', C['ink'], None),
             (r'$R_\mathrm{RTD,2}$', C['source'], C['source']), (r'$R_\mathrm{ref}$', C['ink'], None)], 'differential bridge', '$V_\\mathrm{diff}$\n(rtd_diff)')
axa.text(0, -2.8, r'$\Delta V \simeq \frac{1}{4}\,\alpha\,V_\mathrm{exc}\,\Delta T = 1.925$ mV/K', ha='center', fontsize=7)
axb.text(0, -2.8, r'$\Delta V \propto T_1 - T_2$', ha='center', fontsize=7)
label(axa, '(a)', x=0.05, y=1.0); label(axb, '(b)', x=0.05, y=1.0)

# (c) timing: excitation polarity and demodulation
c = axc; t = np.linspace(0, 130, 2600); P = 21.0
pol = np.where((t // P) % 2 == 0, 1, -1)
c.plot(t, 2 * pol, color=C['source'], lw=0.9, drawstyle='steps-post')
vb = 0.9; c.plot(t, pol * vb * 1.0 + 0.0, color=C['det'], lw=0.9, drawstyle='steps-post')
c.axhline(0, color=C['grey'], lw=0.4, ls=(0, (2, 2)))
c.text(131, 2, r'$V_\mathrm{exc}$ = $\pm$2 V', color=C['source'], fontsize=7, va='center')
c.text(131, -0.9, 'bridge output', color=C['det'], fontsize=7, va='center')
c.annotate('', (0, 2.75), (P, 2.75), arrowprops=dict(arrowstyle='<|-|>', lw=0.5, color=C['ink'], mutation_scale=4))
c.text(P / 2, 3.05, '~21 s', ha='center', va='bottom', fontsize=6.5)
c.annotate('', (P, -1.75), (3 * P, -1.75), arrowprops=dict(arrowstyle='<|-|>', lw=0.5, color=C['ink'], mutation_scale=4))
c.text(2 * P, -1.95, r'one $(+,-)$ pair:  $V = (V_+ - V_-)/2$', ha='center', va='top', fontsize=6.5)
c.set_xlim(0, 130); c.set_ylim(-3.2, 3.4); c.axis('off')
label(c, '(c)', x=-0.02, y=1.15)
save(fig, OUT)
