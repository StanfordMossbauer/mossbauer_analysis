"""PRL Fig. 3(b): the marginal across the gold edge in 0.8 mm columns (8x8 pixels) instead of the 5.55 mm tile
columns, three ways, at the printed panel width. Answers whether (b) should follow the binning of (a).

Tile columns: the real v3 panel, figure_data/prl_fig3/b_marginal.pkl.
0.8 mm columns: figure_data/prd_21_map_marginals/a_map_marginals.pkl, the 8-line column profile with its counting
errors. MOCK-UP: that is the full-detector profile in source-centred coordinates, not the 30 mm square in detector
coordinates, so the two sets are not quite the same data. Rerun from the pixel products before deciding for good.

Writes prl/fig3_marginal_options.{pdf,png}."""
import numpy as np, pickle
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from cmap_brickteal import BRICKTEAL, BRICK
from figkit import load, save_panel, style, C, FS_SMALL, COL1_MM, MM

F17 = 4.558134548052348e-15 / 100 / 1e-17        # % from the mean -> 1e-17
B = load('prl_fig3', 'b_marginal')
with open('../figure_data/prd_21_map_marginals/a_map_marginals.pkl', 'rb') as f:
    M = pickle.load(f)
xc, pc, ec = M['x_mm'], M['col_pct'] * F17, M['col_err'] * F17
k = np.isfinite(pc) & (np.abs(xc) < 15); xc, pc, ec = xc[k], pc[k], ec[k]
W8 = 0.8


def furniture(b, ylim):
    b.axhline(0, color=C['ink'], lw=0.4, zorder=0)
    b.axvline(B['p_edge0'], color=C['ink'], lw=0.5, ls=(0, (4, 2)), zorder=0)
    b.set_xlim(-15, 15); b.set_xticks(np.arange(-15, 16, 5)); b.set_ylim(*ylim)
    b.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    b.text(0, 1.04, 'bare', transform=b.transAxes, fontsize=FS_SMALL, va='bottom')
    b.text(1, 1.04, 'Au side', transform=b.transAxes, fontsize=FS_SMALL, va='bottom', ha='right', color=C['au_text'])
    b.set_ylabel(r'$(\Delta E-\overline{\Delta E})/E$' + '\n' + r'($10^{-17}$)')


def fit(b):
    b.fill_between(B['fit_p'], B['fit_lo17'], B['fit_hi17'], color=BRICK, alpha=0.22, lw=0, zorder=1)
    b.plot(B['fit_p'], B['fit_frac17'], color=BRICK, lw=0.8, zorder=4)


def tiles(b, lw=0.9, col=None, alpha=1.0, shade=True):
    for lo_, hi_, m_, e_ in zip(B['p_lo'], B['p_hi'], B['p_frac17'], B['p_err17']):
        if shade:
            b.fill_between([lo_, hi_], m_ - e_, m_ + e_, color=C['grey'], alpha=0.35, lw=0, zorder=2)
        b.plot([lo_, hi_], [m_, m_], color=col or C['data'], lw=lw, alpha=alpha, solid_capstyle='butt', zorder=5)


# ---- the three panels ----
def p_tiles(b):
    tiles(b); fit(b); furniture(b, (-2.3, 2.6))


def p_cols(b):
    b.errorbar(xc, pc, ec, fmt='o', ms=1.3, lw=0, elinewidth=0.45, color=C['data'], zorder=3)
    fit(b); furniture(b, (-5.0, 4.0))


def rebin(m):
    """m adjacent 0.8 mm columns, inverse-variance weighted."""
    n = (xc.size // m) * m; w = 1 / ec[:n] ** 2
    sw = w.reshape(-1, m).sum(1); v = (w * pc[:n]).reshape(-1, m).sum(1) / sw
    return xc[:n].reshape(-1, m).mean(1), v, 1 / np.sqrt(sw), m * W8


def p_mid(b):
    x3, v3, e3, w3 = rebin(3)
    for x_, v_, e_ in zip(x3, v3, e3):
        b.fill_between([x_ - w3 / 2, x_ + w3 / 2], v_ - e_, v_ + e_, color=C['grey'], alpha=0.35, lw=0, zorder=2)
        b.plot([x_ - w3 / 2, x_ + w3 / 2], [v_, v_], color=C['data'], lw=0.9, solid_capstyle='butt', zorder=5)
    fit(b); furniture(b, (-3.4, 3.0))


def p_both(b):
    b.fill_between(xc, pc - ec, pc + ec, color=BRICKTEAL(0.33), alpha=0.5, lw=0, step='mid', zorder=2)
    b.step(xc, pc, where='mid', color=BRICKTEAL(0.18), lw=0.5, zorder=3)
    tiles(b, lw=1.1, shade=False); fit(b); furniture(b, (-5.0, 4.0))


PANELS = [('(b) now: 5.55 mm tile columns, counting errors', p_tiles),
          ('0.8 mm columns (8$\\times$8 pixels), counting errors', p_cols),
          ('2.4 mm columns (three 0.8 mm bins, PSF/2.3)', p_mid),
          ('0.8 mm columns as a band, tile columns on top', p_both)]

style()
WB, HB = COL1_MM, 30.0
fig = plt.figure(figsize=(WB * MM, (len(PANELS) * HB + 6) * MM))
H = len(PANELS) * HB + 6
for i, (name, fn) in enumerate(PANELS):
    b = fig.add_axes([15.0 / WB, 1 - ((i + 1) * HB - 6.0) / H, (WB - 19.0) / WB, 0.62 * HB / H])
    fn(b)
    b.set_title(name, fontsize=FS_SMALL, pad=9, loc='left')
    if i == len(PANELS) - 1:
        b.set_xlabel('x (mm), across the gold edge')
    else:
        b.set_xticklabels([])
x3, v3, e3, _ = rebin(3)
print(f'2.4 mm columns: {x3.size}, rms {v3.std():.2f}e-17, median error {np.median(e3):.2f}e-17')
print(f'{xc.size} columns of {W8} mm in |x| < 15: rms {pc.std():.2f}e-17, median error {np.median(ec):.2f}e-17; '
      f"tile columns: rms {B['p_frac17'].std():.2f}, median error {np.median(B['p_err17']):.2f}; "
      f"fit step {B['dg_frac17']:+.2f} +/- {B['dg_err_frac17']:.2f}")
for ext in ('pdf', 'png'):
    fig.savefig(f'../prl/fig3_marginal_options.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.02)
print('saved ../prl/fig3_marginal_options')
