"""Drawn sketch (vector) of PRD Fig. 17a: the effective drive axis tilted against the beam axis, top / bottom pixels see different
fractions g of the drive velocity. Data-unit drawing, 6 pt text, 5 pt notes. Parameters come from figure_data/prd_17_drive_tilt/a_sketch.pkl."""
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch, Arc, Polygon
from figkit import C
from style import piezo

DRIVE_TILT_MM = (60.0, 56.3)     # printed size (w, h), data aspect 44 x 41.3


def draw_drive_tilt(ax, tilt_y_deg, D_mm, g_top, g_bottom, **_):
    a = ax; a.set_aspect('equal'); a.axis('off'); a.set_xlim(-10, 34); a.set_ylim(-20.6, 20.7)
    T, D = tilt_y_deg, D_mm; ct, st = np.cos(np.radians(T)), np.sin(np.radians(T))
    piezo(a, -0.6 * ct, -0.6 * st, 6.0, 2.4, angle_deg=T, n=6)
    a.add_patch(Polygon([[3 * s_ * st - d_ * ct, -3 * s_ * ct - d_ * st] for s_, d_ in ((1, 0), (1, 0.6), (-1, 0.6), (-1, 0))], fc=C['source'], ec='none', zorder=4))
    a.text(-0.6, -5.0, r'$^{57}$Co', color=C['source'], fontsize=6, ha='center', va='top')
    L = 9.0
    a.add_patch(FancyArrowPatch((0.8 * ct, 0.8 * st), (L * ct, L * st), arrowstyle='<|-|>', mutation_scale=6, lw=1.0, color=C['ink'], zorder=5))
    a.text(L * ct - 1.0, L * st + 1.2, 'effective drive axis\n(axial + in-phase lateral)', fontsize=5, ha='center', va='bottom')
    a.add_patch(Arc((0, 0), 12, 12, theta1=0, theta2=T, lw=0.5, color=C['ink'])); a.text(6.6, 0.9, f'{T:.0f}°', fontsize=5)
    a.add_patch(Rectangle((D, -17.5), 0.8, 35, fc=C['det'], ec='none')); a.text(D + 0.4, 18.4, 'camera', color=C['det'], fontsize=6, ha='center')
    a.plot([-9, D], [0, 0], ls=(0, (4, 3)), lw=0.4, color=C['grey']); a.text(12.5, -0.6, 'beam axis', va='top', fontsize=5, color=C['grey'])
    for ytop, col, name, g in ((14.0, C['fw'], 'top', g_top), (-14.0, C['bw'], 'bottom', g_bottom)):
        a.add_patch(FancyArrowPatch((0.3, 0), (D - 0.2, ytop), arrowstyle='-|>', mutation_scale=4, lw=0.6, color=col, alpha=0.85))
        a.text(D - 1.0, ytop + (1.2 if ytop > 0 else -1.2), f'{name}: $g$ = {g:.2f}', color=col, fontsize=5, ha='right', va='bottom' if ytop > 0 else 'top')
    a.text(-9.5, 20.2, r'$g=\dfrac{D+f_x x+f_y y}{r}$', fontsize=6, ha='left', va='top')
