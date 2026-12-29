"""PRL Fig. 2(a) with the fw / bw velocity bands on the brick / teal pair of cmap_brickteal.py, so they match
Fig. 3's colour map. Everything else is nb_cells/prl.py's code and the real figure_data, unchanged.

What changes: 2(a) drew the bands with cmocean balance at 0.75 / 0.25, #bf573a (brick) and #3888ba (blue); they
become BAND_BRICK #f09670 and BAND_TEAL #55bbc1 at alpha 0.38, the brighter pair the Fig. 3 map is made of, with
the fw / bw labels in the darker BRICK #b1583c and TEAL #3b7b89 so 5 pt text still reads on white.

Fig. 1(c) carries the same two bands but is NOT built here: main.tex includes prl_fig1_sem.pdf, which the letter
repo builds itself with figures/src/prl_fig1_sem.py. Its FWD / BWD constants were changed there.

Writes illustrator/prl_fig2_brickteal.{ai,pdf,png} -- the letter's figures/prl_fig2.pdf; the live prl_fig2 is left
alone. Panels 2(b) and 2(c) are copied from panels/prl_fig2/ unchanged, so run the PRL cells of nb_cells/prl.py first.
Letter sizes (user 2026-12-10, figkit.PRL): axes and labels 7 pt, the chi2 note 6 pt, panel letters 8 pt bold."""
import shutil
from pathlib import Path
import numpy as np, matplotlib.pyplot as plt
from cmap_brickteal import BRICK, TEAL, BAND_BRICK, BAND_TEAL, BAND_ALPHA
from figkit import load, save_panel, assemble, style, C, COL1_MM, MM, PANELS, panel_size_mm, PRL, FS_PRL, FS_PRL_NOTE

BANDS = dict(fw=BAND_BRICK, bw=BAND_TEAL)       # the wash
LABELS = dict(fw=BRICK, bw=TEAL)                # the fw / bw text, darker so it reads at 5 pt

# ---------------- Fig. 2(a): the single-pixel fine scan ----------------
F2 = 'prl_fig2_brickteal'
D = load('prl_fig2', 'a_pixel_spectrum')
style(**PRL); fig = plt.figure(figsize=(84 * MM, 42 * MM)); gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06, left=0.1, right=0.98)
a = fig.add_subplot(gs[0]); ar = fig.add_subplot(gs[1], sharex=a)
for d_, (lo_, hi_) in D['main_band_mm_s'].items():
    for ax_ in (a, ar): ax_.axvspan(lo_, hi_, color=BANDS[d_], alpha=BAND_ALPHA, lw=0, zorder=0)
    a.text(hi_ + 0.06 if d_ == 'fw' else lo_ - 0.06, 0.97, d_, color=LABELS[d_], ha='left' if d_ == 'fw' else 'right', va='top',
           transform=a.get_xaxis_transform(), fontsize=FS_PRL)
a.errorbar(D['v_mm_s'], D['rate'], D['err'], fmt='o', ms=1.0, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, zorder=2)
a.plot(D['v_mm_s'], D['model'], color=C['fit'], lw=0.7, zorder=3)
a.set_ylabel('counts (norm.)'); a.tick_params(labelbottom=False)
a.text(0.97, 0.05, f"single pixel\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}", transform=a.transAxes, ha='right', va='bottom', fontsize=FS_PRL_NOTE)
ar.plot(D['v_mm_s'], D['residual_sigma'], 'o', ms=0.8, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.5)
ar.set_ylim(-4, 4); ar.set_yticks([-3, 0, 3]); ar.set_ylabel(r'res. ($\sigma$)'); ar.set_xlabel('velocity seen by the pixel (mm/s)')
save_panel(fig, F2, 'a_pixel_spectrum')

Path(PANELS / F2).mkdir(parents=True, exist_ok=True)
for k in ('b_au_camera', 'c_fe_camera'):
    for ext in ('png', 'pdf'):                  # the pdf is what the assembled pdf / ai carries (vector labels)
        shutil.copy(PANELS / 'prl_fig2' / f'{k}.{ext}', PANELS / F2 / f'{k}.{ext}')
(WB, HB), HC, HA = panel_size_mm(F2, 'b_au_camera'), panel_size_mm(F2, 'c_fe_camera')[1], panel_size_mm(F2, 'a_pixel_spectrum')[1]
YB = 3 + HA + 4.0
assemble(F2, [('a_pixel_spectrum', 3, 3, 'a'), ('b_au_camera', 3, YB, 'b'), ('c_fe_camera', 3 + WB + 2.0, YB + HB - HC, 'c')], COL1_MM, png_dpi=300)
