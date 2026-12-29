# Figure pipeline (2026-11-23) — rules for every figure

Kit: `scripts/figkit.py` (read it). Template: `scripts/export_prl.py` + `scripts/nb_cells/prl.py` (PRL Figs. 1-3, done).

1. **Export** `scripts/export_<group>.py`: reads the chain products (reuse the computation of the existing `prd_NN_*.py`),
   `dump(fig, panel, **arrays)` ONLY what is plotted (arrays, numbers, labels, chi2/nu, notes) to `figure_data/<fig>/<panel>.pkl`.
   `fig` = the figure name without extension, e.g. `prd_05_geometry_14keV`; `panel` = `<letter>_<short name>`, e.g. `c_residual_map`.
   Heavy work belongs here; the notebook must not read anything but `figure_data/`.
2. **Notebook cells** `scripts/nb_cells/<group>.py` (cells separated by `# %%`, text by `# %% [markdown]`), names available:
   `np, plt, load, panel, save_panel, assemble, cbar, style, C, FS, FS_SMALL, MM, COL1_MM, COL2_MM, sketches`.
   One cell = one panel: `D = load(fig, panel)`; `fig_, ax = panel(w_mm, h_mm)` (or `style(); plt.figure(figsize=(w*MM, h*MM))` with
   a gridspec when a plot has an attached residual / marginal sub-axis — still ONE plot); draw; `save_panel(fig_, fig, panel)`
   -> `panels/<fig>/<panel>.png`, 300 dpi, and `<panel>.pdf` (vectors; images such as imshow maps resampled at 300 dpi). Fonts: 6 pt labels/text (`FS`), 5 pt ticks and legend (`FS_SMALL`) — the style sets
   this; do not override with larger sizes; no titles beyond a short panel title if needed; no panel letters in the png.
   Size each panel at its PRINTED size (double column 178 mm, single column 86 mm).
   **PRL letter figures (user 2026-12-10): 8.6 cm wide, every font 6-8 pt** -- panel letters 8 pt bold, axes (labels and
   ticks) and text labels 7 pt (`FS_PRL`), legends and in-plot notes 6 pt (`FS_PRL_NOTE`). Draw them with
   `panel(w, h, sizes=PRL)` / `style(**PRL)` and `cbar(..., **PRL_CBAR)`; nothing below 6 pt. The PRD keeps 6 / 5 pt.
   The letter's Fig. 2 is `prl_fig2a_brickteal.py` (after the PRL cells, whose 2(b, c) it copies), its Fig. 3
   `prl_fig3_binned_paper.py` -> `prl_fig3_binned8`; its Fig. 1 is built in the letter repo (`figures/src/prl_fig1_sem.py`).
   **Conventions in every paper figure (user 2026-12-12):** velocities in the usual convention, v > 0 = source moving
   toward the absorber, i.e. plot MINUS the chain's velocity (its +V is the receding exposure); fw / bw by that convention
   (fw = toward = the chain's `bw`), so absolute fw - bw quantities flip sign; the result is Au − bare = +D_g (flip the sign of
   any bare − Au value). δ, δ̄, D and maps of δ are unchanged. The sign is fixed by the slow piezo (numbers.md §2).
   **No W (user 2026-12-12):** shifts are plotted as ΔE/E (the main unit) with eV on twin axes, never in units of the
   line width: the chain's `delta` is the shift / 0.2944 mm/s, so ΔE/E = delta × ev_per_delta / 14400 eV (prd_c.py: FRAC).
3. **Assembly** cell per figure: `assemble(fig, [(panel, x_mm, y_mm, 'a'), ...], COL2_MM or COL1_MM)` — top-left corners, y downward;
   pngs are placed at native size, letters 8 pt bold. Output `illustrator/<fig>.ai` (+ .pdf, _preview.png).
   **Labels are vectors in the .pdf / .ai (user 2026-12-29: raster labels looked pixelated):** the .pdf carries each panel's
   pdf at the png's place (needs pypdf: `pip install --user pypdf`; without it the 300 dpi pngs go in, as before); previews
   and `png_dpi` pngs stay raster. The pdfs carry no date, so an unchanged figure rewrites byte-identical files.
   **The letter includes the 300 dpi pngs (user 2026-12-29), not the pdfs:** `png_dpi=300` writes `illustrator/<fig>.png`
   pixel-exact (panel pngs copied in unresampled at whole-pixel offsets, everything rendered once at 300 dpi); copy that
   to the letter's `figures/prl_figN.png`.
   **Drawn sketches are not pngs**: write `draw_<name>(ax)` into `scripts/sketches_<group>.py` (data-unit drawing, 6/5 pt text) and pass
   `vector={panel: (draw_fn, w_mm, h_mm)}`; in the cell, import it (`import sketches_<group> as SK`).
4. Check: run `python scripts/build_notebook.py --execute` (builds `make_figures.ipynb` from ALL cell files and runs it) or, faster
   while working, run your cells alone; Read every `illustrator/<fig>_preview.png` and fix overlaps / clipping (letters need x >= 2 mm).
5. Keep the existing `prd_NN_*.py` and their outputs untouched (they remain the reference); write only your export script,
   your cell file, your sketches file, and `figure_data/`, `panels/`, `illustrator/` entries of your figures.
   Python: `/home/analysis/anaconda3/bin/python`. Maps: right half = gold, y downward. chi2/nu on every fit.

## Replot on another machine (2026-12-04)

Drawing needs only this folder: `figure_data/` holds every plotted number, and `figkit.ROOT` is the folder the
scripts sit in, so a clone works anywhere. `cd paper_figures/v3 && python scripts/build_notebook.py --execute`
rebuilds `make_figures.ipynb` from `scripts/nb_cells/*.py` and redraws every panel and assembled figure into
`panels/` and `illustrator/` (numpy, pandas, matplotlib, pillow, nbformat, nbclient; ~15 s). Checked on a copy:
all 141 panels and previews pixel-identical to the originals. The `export_*.py` and `prd_*.py` scripts read
the analysis products and run only on the analysis host.
