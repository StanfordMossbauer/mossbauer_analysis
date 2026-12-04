"""The fw / bw bands of PRL Figs. 1(c) and 2(a) at several points along the brick / teal map and at several
alphas, to pick how extreme they should be. The map's own characteristic colours are its bins at +/-1 sigma of the per-bin noise (7 of the 20
colour limit at 8x8), i.e. BRICKTEAL at 0.325 and 0.675. Each pair is lightness-matched (brick and teal within L* 0.4 of each other); the row label gives the
fractions, the hexes, L* and C*. Panel (a) of Fig. 2 is drawn at its printed size from the real figure_data, four
times, with a swatch strip showing the pure colour and the alpha 0.16 wash the bands actually use.

Writes prl/fig2a_band_options.{pdf,png}."""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cmap_brickteal import BRICKTEAL
from figkit import load, style, C, FS_SMALL, MM

# (brick f, teal f, alpha, label pair or None = same as the band, tag). Every pair is lightness-matched.
PAIRS = [(0.84, 0.121, 0.16, None, 'current'),
         (0.80, 0.164, 0.16, None, 'brighter'),
         (0.76, 0.199, 0.16, None, 'brighter still (max-chroma brick)'),
         (0.72, 0.223, 0.16, None, 'brighter again'),
         (0.68, 0.246, 0.16, None, 'the map itself: its +/-1 sigma bins'),
         (0.72, 0.223, 0.30, (0.84, 0.121), 'bright band, alpha 0.30, darker labels')]


def lab(c):
    f = lambda x: x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    r, g, b = [f(v) for v in c[:3]]
    X, Y, Z = 0.4124 * r + 0.3576 * g + 0.1805 * b, 0.2126 * r + 0.7152 * g + 0.0722 * b, 0.0193 * r + 0.1192 * g + 0.9505 * b
    t = lambda u: u ** (1 / 3) if u > 0.008856 else 7.787 * u + 16 / 116
    fx, fy, fz = t(X / 0.95047), t(Y), t(Z / 1.08883)
    return 116 * fy - 16, np.hypot(500 * (fx - fy), 200 * (fy - fz))


hexs = lambda c: '#%02x%02x%02x' % tuple((np.array(c[:3]) * 255).round().astype(int))
D = load('prl_fig2', 'a_pixel_spectrum')
style()
ROW, SW = 30.0, 16.0                                   # row height and swatch strip width (mm)
W, H = 92.0, len(PAIRS) * ROW + 6
fig = plt.figure(figsize=(W * MM, H * MM))
for i, (fb, ft, ALPHA, lp, tag) in enumerate(PAIRS):
    brick, teal = BRICKTEAL(fb), BRICKTEAL(ft)
    tbrick, tteal = (BRICKTEAL(lp[0]), BRICKTEAL(lp[1])) if lp else (brick, teal)
    y0 = 1 - ((i + 1) * ROW) / H
    a = fig.add_axes([(SW + 9) / W, y0 + 0.30 * ROW / H, (W - SW - 12) / W, 0.60 * ROW / H])
    for d_, (lo_, hi_) in D['main_band_mm_s'].items():
        col = brick if d_ == 'fw' else teal
        a.axvspan(lo_, hi_, color=col, alpha=ALPHA, lw=0, zorder=0)
        a.text(hi_ + 0.06 if d_ == 'fw' else lo_ - 0.06, 0.97, d_, color=tbrick if d_ == 'fw' else tteal, ha='left' if d_ == 'fw' else 'right',
               va='top', transform=a.get_xaxis_transform(), fontsize=FS_SMALL)
    a.errorbar(D['v_mm_s'], D['rate'], D['err'], fmt='o', ms=1.0, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, zorder=2)
    a.plot(D['v_mm_s'], D['model'], color=C['fit'], lw=0.7, zorder=3)
    a.set_xlim(-1.4, 1.4); a.set_ylabel('counts (norm.)')
    a.set_xlabel('velocity seen by the pixel (mm/s)' if i == len(PAIRS) - 1 else '')
    if i < len(PAIRS) - 1:
        a.set_xticklabels([])
    s = fig.add_axes([3 / W, y0 + 0.30 * ROW / H, SW / W, 0.60 * ROW / H]); s.axis('off')
    s.set_xlim(0, 1); s.set_ylim(0, 1)
    for k, col in enumerate((brick, teal)):
        s.add_patch(Rectangle((0.5 * k, 0.55), 0.5, 0.45, fc=col, ec='none'))
        s.add_patch(Rectangle((0.5 * k, 0.08), 0.5, 0.45, fc=col, alpha=ALPHA, ec='none'))
        s.add_patch(Rectangle((0.5 * k, 0.08), 0.5, 0.45, fc='none', ec=C['grey'], lw=0.3))
    L1, C1 = lab(brick); L2, C2 = lab(teal)
    s.text(0, 1.08, f'{tag}: {fb:.2f} / {ft:.3f}, a {ALPHA:.2f}', fontsize=FS_SMALL, va='bottom', transform=s.transAxes)
    s.text(0, -0.20, f'{hexs(brick)}  L*{L1:.0f} C*{C1:.0f}\n{hexs(teal)}  L*{L2:.0f} C*{C2:.0f}',
           fontsize=4.5, va='top', color='#5f6368', transform=s.transAxes, linespacing=1.3)
    print(f'{tag} (alpha {ALPHA}): brick {fb:.2f} {hexs(brick)} L*{L1:.1f} C*{C1:.1f} | teal {ft:.3f} {hexs(teal)} L*{L2:.1f} C*{C2:.1f}')
for ext in ('pdf', 'png'):
    fig.savefig(f'../prl/fig2a_band_options.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved ../prl/fig2a_band_options')
