"""PRL Figs. 1(c) and 2(a) with the fw / bw velocity bands on the brick / teal pair of cmap_brickteal.py, so they
match Fig. 3's colour map. Everything else is nb_cells/prl.py's code and the real figure_data, unchanged.

What changes: Fig. 1(c) drew the bands with figkit C['fw'] #d1495b (crimson) and C['bw'] #3d7bbf (blue);
Fig. 2(a) with cmocean balance at 0.75 / 0.25, #bf573a (brick) and #3888ba (blue). Both become BRICK #b1583c and
TEAL #3b7b89, which are of equal lightness (L* 47.8 and 48.1).

Writes illustrator/prl_fig1_brickteal.{ai,pdf,png} and illustrator/prl_fig2_brickteal.{ai,pdf,png}; the live
prl_fig1 and prl_fig2 are left alone. Panels 2(b) and 2(c) are copied from panels/prl_fig2/ unchanged."""
import shutil
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from cmap_brickteal import BRICK, TEAL
from figkit import load, save_panel, assemble, style, C, FS_SMALL, COL1_MM, MM, PANELS, panel_size_mm
import sketches

BANDS = dict(fw=BRICK, bw=TEAL)

# ---------------- Fig. 1(c): the drive timing inset ----------------
F1 = 'prl_fig1_brickteal'
D = load('prl_fig1', 'd_timing'); T, TAU, V0 = D['period_ms'], D['exposure_ms'], D['v0_mm_s']
style(); fig, c = plt.subplots(figsize=(34 * MM, 11.5 * MM))
fig.patch.set_facecolor('#fbf4ef'); c.set_facecolor('#fbf4ef')
t = np.linspace(-1.3, 8.8, 1500); v = V0 * np.cos(2 * np.pi * t / T)
c.plot(t, v, color=C['grey'], lw=0.5)
for k in range(2):
    for t0, col in ((k * T, BANDS['fw']), (k * T + T / 2, BANDS['bw'])):
        c.axvspan(t0 - TAU / 2, t0 + TAU / 2, color=col, alpha=0.15, lw=0)
        m = np.abs(t - t0) <= TAU / 2; c.plot(t[m], v[m], color=col, lw=1.2, solid_capstyle='round')
c.text(0, V0 * 1.15, 'fw', color=BANDS['fw'], ha='center', va='bottom', fontsize=FS_SMALL)
c.text(T / 2, -V0 * 1.15, 'bw', color=BANDS['bw'], ha='center', va='top', fontsize=FS_SMALL)
c.annotate('', (T - TAU / 2, V0 * 1.3), (T + TAU / 2, V0 * 1.3), arrowprops=dict(arrowstyle='<|-|>', lw=0.4, color=C['ink'], mutation_scale=3))
c.text(T, V0 * 1.45, f'{TAU} ms', va='bottom', ha='center', fontsize=FS_SMALL)
c.set_xlim(-1.3, 8.8); c.set_ylim(-0.33, 0.36); c.set_yticks([-0.2, 0, 0.2]); c.set_xticks([0, 2.5, 5, 7.5])
c.set_xlabel('time (ms)'); c.set_ylabel('mm/s')
c.spines[['top', 'right']].set_visible(False); c.tick_params(top=False, right=False)
save_panel(fig, F1, 'd_timing', facecolor='#fbf4ef')

DS = load('prl_fig1', 'c_sem')
AW, AH, AX, AY = 83.0, 56.0, 2.0, 3.0
to_mm = lambda x, y: (AX + (x + 13) / 50.5 * AW, AY + (24 - y) / 54 * AH)
ix, iy = to_mm(-9.8, -11.3)
assemble(F1, [('a_setup', AX, AY, 'a'), ('d_timing', ix, iy, ''), ('b_stack_sem', 3, AY + AH + 4, 'b')], COL1_MM, png_dpi=300,
         vector={'a_setup': (sketches.draw_setup, AW, AH), 'b_stack_sem': (lambda ax: sketches.draw_stack_sem(ax, DS), *sketches.STACK_SEM_MM)})

# ---------------- Fig. 2(a): the single-pixel fine scan ----------------
F2 = 'prl_fig2_brickteal'
D = load('prl_fig2', 'a_pixel_spectrum')
style(); fig = plt.figure(figsize=(84 * MM, 42 * MM)); gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06, left=0.1, right=0.98)
a = fig.add_subplot(gs[0]); ar = fig.add_subplot(gs[1], sharex=a)
for d_, (lo_, hi_) in D['main_band_mm_s'].items():
    for ax_ in (a, ar): ax_.axvspan(lo_, hi_, color=BANDS[d_], alpha=0.16, lw=0, zorder=0)
    a.text(hi_ + 0.06 if d_ == 'fw' else lo_ - 0.06, 0.97, d_, color=BANDS[d_], ha='left' if d_ == 'fw' else 'right', va='top',
           transform=a.get_xaxis_transform(), fontsize=FS_SMALL)
a.errorbar(D['v_mm_s'], D['rate'], D['err'], fmt='o', ms=1.0, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, zorder=2)
a.plot(D['v_mm_s'], D['model'], color=C['fit'], lw=0.7, zorder=3)
a.set_ylabel('counts (norm.)'); a.tick_params(labelbottom=False)
a.text(0.97, 0.05, f"single pixel\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}", transform=a.transAxes, ha='right', va='bottom', fontsize=FS_SMALL)
ar.plot(D['v_mm_s'], D['residual_sigma'], 'o', ms=0.8, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.5)
ar.set_ylim(-4, 4); ar.set_yticks([-3, 0, 3]); ar.set_ylabel(r'res. ($\sigma$)'); ar.set_xlabel('velocity seen by the pixel (mm/s)')
save_panel(fig, F2, 'a_pixel_spectrum')

Path(PANELS / F2).mkdir(parents=True, exist_ok=True)
for k in ('b_au_camera', 'c_fe_camera'):
    shutil.copy(PANELS / 'prl_fig2' / f'{k}.png', PANELS / F2 / f'{k}.png')
(WB, HB), HC, HA = panel_size_mm(F2, 'b_au_camera'), panel_size_mm(F2, 'c_fe_camera')[1], panel_size_mm(F2, 'a_pixel_spectrum')[1]
YB = 3 + HA + 4.0
assemble(F2, [('a_pixel_spectrum', 3, 3, 'a'), ('b_au_camera', 3, YB, 'b'), ('c_fe_camera', 3 + WB + 2.0, YB + HB - HC, 'c')], COL1_MM, png_dpi=300)
