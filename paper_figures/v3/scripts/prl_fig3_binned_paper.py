"""PRL Fig. 3 in the brick / teal colour map (cmap_brickteal.py), three versions, in the paper's own pipeline:

  prl_fig3_brickteal   the live figure recoloured, panel (a) still the PSF tiles;
  prl_fig3_binned4/8   panel (a) on a regular pixel grid, 4x4 or 8x8 pixel bins, with one PSF-sized square filled
                       with the mean of the bins inside it and the value over its error printed in it.

Panel (b), the marginal across the gold edge with the signal fit, is nb_cells/prl.py's panel unchanged in all three,
from the real v3 figure_data/prl_fig3/b_marginal.pkl, with the fit curve on the new map's brick.

The binned panel (a) is a MOCK-UP: the pixel products are not in this repo, so it is built from
figure_data/prd_20_maps_averaging/, the full-detector map in source-centred coordinates (the live fig3 uses
final_delta_square_v1 in detector coordinates: a sub-mm frame offset and a slightly different mean). Rerun the
export from the chain products before this goes in the letter.

Writes illustrator/prl_fig3_{brickteal,binned4,binned8}.{ai,pdf,png}; prl_fig3_binned8 is the letter's figures/prl_fig3.pdf.
Letter sizes (user 2026-12-10, figkit.PRL): axes and labels 7 pt, the value in the PSF square 6 pt, panel letters 8 pt bold."""
import numpy as np, pickle
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from cmap_brickteal import BRICKTEAL, BRICK
from figkit import load, panel, save_panel, frame_mm, panel_size_mm, assemble, cbar, style, C, COL1_MM, MM, PRL, PRL_CBAR, FS_PRL, FS_PRL_NOTE

MAP3_MM = 71.5                                     # map panel size, as the live fig3 (78 before the 7 pt letter sizes)
PSF = 5.546097601316735                            # mm, the point-spread disc
SQ = (-5.2, 0.0)                                   # centre of the highlighted square: bare side, clear of the edge
MEAN_FRAC = 4.558134548052348e-15                  # fig3_tiles.attrs['mean_frac']
PCT_TO_F17 = MEAN_FRAC / 100 / 1e-17
LIM17 = {4: 40, 8: 20}                             # colour limits in 1e-17, set by the per-bin noise (14 and 7)
STEP17 = {4: 20, 8: 10}


def binned_map(n):
    with open(f'../figure_data/prd_20_maps_averaging/{"b_map_4x4" if n == 4 else "c_map_8x8"}.pkl', 'rb') as f:
        o = pickle.load(f)
    return o['image_pct'] * PCT_TO_F17, list(o['extent_mm']), o['noise_pct'] * PCT_TO_F17


def square_mean(img, n):
    g = 0.1 * n; c = -19.2 + g * (np.arange(img.shape[0]) + 0.5)
    v = img[np.ix_(np.abs(c - SQ[1]) < PSF / 2, np.abs(c - SQ[0]) < PSF / 2)]; v = v[np.isfinite(v)]
    return v.mean(), v.std() / np.sqrt(v.size), v.size


def map_frame(ax, B):
    """the shared furniture of panel (a): the gold edge, the 30 mm square, the side labels."""
    (x0, y0), (x1, y1) = B['edge_line']
    u_ = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0); E_ = 1.5           # the edge runs 1.5 mm past the square at both ends
    ax.plot([x0 - E_ * u_[0], x1 + E_ * u_[0]], [y0 - E_ * u_[1], y1 + E_ * u_[1]], color=C['ink'], lw=1.0, ls=(0, (4, 2)), zorder=3, clip_on=False)
    ax.set_xlim(-15, 15); ax.set_ylim(15, -15); ax.set_aspect('equal')
    ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])   # +/-15 collide in the corner at 7 pt
    ax.set_xlabel('x (mm)', labelpad=plt.rcParams['axes.labelpad'] + 1); ax.set_ylabel('y (mm)')
    xlabel_on_its_space(ax)
    ax.text(0.02, 1.015, 'bare', transform=ax.transAxes, fontsize=FS_PRL, va='bottom')
    ax.text(0.98, 1.015, 'Au side', transform=ax.transAxes, fontsize=FS_PRL, va='bottom', ha='right', color=C['au_text'])


def xlabel_on_its_space(ax):
    """the x label with the space between 'x' and '(' on the axis centre, 1 pt lower than default: centred on its box it
    starts where the gold-edge dashes meet the bottom spine and reads as their label (letter 2026-12-15, was a raster patch)."""
    fig = ax.figure; dpi0 = fig.dpi; fig.set_dpi(300); r = fig.canvas.get_renderer(); lab = ax.xaxis.label; ax.apply_aspect()
    probes = [fig.text(0, 0, s, fontproperties=lab.get_fontproperties()) for s in ('x', 'x (', '(')]
    w_x, w_xp, w_p = (t.get_window_extent(r).width for t in probes)
    for t in probes:
        t.remove()
    lab.set_ha('left'); lab.set_x(0.5 - (w_x + (w_xp - w_x - w_p) / 2) / ax.get_window_extent(r).width)
    fig.set_dpi(dpi0)


def marginal_panel(name, B, FRA):
    """(b) exactly as nb_cells/prl.py draws it, its frame as wide as (a)'s; only the fit colour is the new brick."""
    FW = FRA[1] - FRA[0]; WB = FW + 16.0
    style(**PRL); fig = plt.figure(figsize=(WB * MM, 30 * MM)); b = fig.add_axes([14.0 / WB, 0.24, FW / WB, 0.62])
    for lo_, hi_, m_, e_ in zip(B['p_lo'], B['p_hi'], B['p_frac17'], B['p_err17']):
        b.fill_between([lo_, hi_], m_ - e_, m_ + e_, color=C['grey'], alpha=0.35, lw=0, zorder=2)
        b.plot([lo_, hi_], [m_, m_], color=C['data'], lw=0.9, solid_capstyle='butt', zorder=3)
    b.fill_between(B['fit_p'], B['fit_lo17'], B['fit_hi17'], color=BRICK, alpha=0.22, lw=0, zorder=1)
    b.plot(B['fit_p'], B['fit_frac17'], color=BRICK, lw=0.8, zorder=4)
    r_ = [min(np.min(B['p_frac17'] - B['p_err17']), B['fit_lo17'].min()), max(np.max(B['p_frac17'] + B['p_err17']), B['fit_hi17'].max())]
    pad = 0.06 * (r_[1] - r_[0]); b.set_ylim(r_[0] - pad, r_[1] + pad); b.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    b.axhline(0, color=C['ink'], lw=0.4, zorder=0); b.set_xlim(-15, 15); b.set_xticks(np.arange(-15, 16, 5))
    b.axvline(B['p_edge0'], color=C['ink'], lw=1.0, ls=(0, (4, 2)), zorder=0)
    b.text(0, 1.03, 'bare', transform=b.transAxes, fontsize=FS_PRL, va='bottom')
    b.text(1, 1.03, 'Au side', transform=b.transAxes, fontsize=FS_PRL, va='bottom', ha='right', color=C['au_text'])
    b.set_xlabel('x (mm), across the gold edge'); b.set_ylabel(r'$(\delta-\bar\delta)/E$' + '\n' + r'($10^{-17}$)')
    FRB = frame_mm(fig, b); save_panel(fig, name, 'b_marginal')
    return FRB


def stack(name, FRA, FRB):
    """(b)'s frame directly under (a)'s, the wider label side at x = 3, one column."""
    XA = 3 + max(0.0, FRB[0] - FRA[0]); XB = XA + FRA[0] - FRB[0]; HA = panel_size_mm(name, 'a_delta_map')[1]
    assert XA + panel_size_mm(name, 'a_delta_map')[0] <= COL1_MM - 0.3 and XB + panel_size_mm(name, 'b_marginal')[0] <= COL1_MM - 0.3, 'wider than the column'
    assemble(name, [('a_delta_map', XA, 3, 'a'), ('b_marginal', XB, 3 + HA + 4.0, 'b')], COL1_MM, png_dpi=300)


def fig3_tiles():
    """the live figure, recoloured: (a) the PSF tiles."""
    name = 'prl_fig3_brickteal'
    A, B = load('prl_fig3', 'a_delta_map'), load('prl_fig3', 'b_marginal')
    fig, ax = panel(MAP3_MM, MAP3_MM, sizes=PRL)
    f17 = 1e17 * A['frac']; lim = np.ceil(np.abs(f17).max())
    pc = PolyCollection(A['polygons'], array=f17, cmap=BRICKTEAL, edgecolors='white', linewidths=0.35)
    pc.set_clim(-lim, lim); ax.add_collection(pc); map_frame(ax, B)
    cbar(fig, ax, pc, r'$(\delta-\bar\delta)/E$' + '\n' + r'($10^{-17}$)',
         ticks=np.arange(-lim, lim + 1, 2 if lim > 5 else 1).astype(int).tolist(), **PRL_CBAR)
    FRA = frame_mm(fig, ax); save_panel(fig, name, 'a_delta_map')
    print(f'{name}: PSF tiles, scale +/-{lim:.0f}e-17')
    stack(name, FRA, marginal_panel(name, B, FRA))


def fig3_binned(n):
    """(a) on a regular grid, one PSF square filled with its mean."""
    name = f'prl_fig3_binned{n}'
    B = load('prl_fig3', 'b_marginal')
    img, ext, noise = binned_map(n); mu, sd, nb = square_mean(img, n); lim = LIM17[n]
    fig, ax = panel(MAP3_MM, MAP3_MM, sizes=PRL)
    im = ax.imshow(img, extent=ext, cmap=BRICKTEAL, vmin=-lim, vmax=lim, interpolation='nearest')
    map_frame(ax, B)
    sq = dict(xy=(SQ[0] - PSF / 2, SQ[1] - PSF / 2), width=PSF, height=PSF)
    ax.add_patch(Rectangle(**sq, fc=BRICKTEAL((mu + lim) / (2 * lim)), ec='none', zorder=4))
    ax.add_patch(Rectangle(**sq, fill=False, ec='white', lw=1.4, zorder=5))
    ax.add_patch(Rectangle(**sq, fill=False, ec=C['ink'], lw=0.6, zorder=6))
    ink = C['ink'] if abs(mu) < 0.6 * lim else 'white'
    for k, t in enumerate((f'${mu:+.1f}$', f'$\\pm{sd:.1f}$')):
        ax.text(SQ[0], SQ[1] + (k - 0.5) * 1.6, t, ha='center', va='center', fontsize=FS_PRL_NOTE, color=ink, zorder=7)
    cbar(fig, ax, im, r'$(\delta-\bar\delta)/E$' + '\n' + r'($10^{-17}$)',
         ticks=np.arange(-lim, lim + 1, STEP17[n]).astype(int).tolist(), **PRL_CBAR)
    FRA = frame_mm(fig, ax); save_panel(fig, name, 'a_delta_map')
    print(f'{name}: {n}x{n} bins ({0.1 * n:.1f} mm), noise {noise:.1f}e-17/bin, scale +/-{lim}e-17, '
          f'PSF square {mu:+.2f} +/- {sd:.2f}e-17 from {nb} bins')
    stack(name, FRA, marginal_panel(name, B, FRA))


fig3_tiles()
for n in (4, 8):
    fig3_binned(n)
