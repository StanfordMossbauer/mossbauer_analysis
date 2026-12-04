"""PRL Fig. 3(a) redone on a regular pixel grid instead of PSF tiles: 4x4 and 8x8 pixel bins, with one PSF-sized
square highlighted seven ways. A mock-up for choosing the style.

Data: paper_figures/v3/figure_data/prd_20_maps_averaging/{b_map_4x4,c_map_8x8}.pkl, the stored binned maps of
final_delta_v1 in % from the detector mean (0.1 mm pixels, 384x384, extent +/-19.2 mm). Converted to
(Delta E - mean)/E with mean_frac = 4.558e-15 from fig3_tiles.attrs, so the colour bar matches fig3.
CAVEAT: those maps are the full-detector product in source-centred coordinates; fig3 uses final_delta_square_v1
in detector coordinates. Same quantity, ~0.1 mm frame offset, slightly different mean. Rerun from the pixel
products for the paper figure.

Writes prl/fig3_binned_options.{pdf,png}."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from style import setup, C, COL2, save

FDIR = '../figure_data/prd_20_maps_averaging/'; PRL = '../prl/'
MEAN_FRAC = 4.558134548052348e-15          # fig3_tiles.attrs['mean_frac']
PCT_TO_F17 = MEAN_FRAC / 100 / 1e-17       # % from the mean -> 1e-17 of (Delta E - mean)/E
PSF = 5.546097601316735                    # mm
SQ = (-5.2, 0.0)                           # centre of the highlighted square (bare side, clear of the gold edge)
HALF = 15.0                                # the 30 mm square of the headline
CLIM = {4: 10.0 * PCT_TO_F17, 8: 5.0 * PCT_TO_F17}      # wide scale, set by the per-bin noise (as prd_20)
NARROW = 6.0                                            # 1e-17: the scale of the PSF tiles in fig3
EDGE = dict(x0=-1.1105718453989515, y0=-0.8383557969985407, tilt=-3.1774379590603052)
CMAP = plt.get_cmap('RdBu_r')


def load(n):
    o = pd.read_pickle(FDIR + ('b_map_4x4.pkl' if n == 4 else 'c_map_8x8.pkl'))
    return o['image_pct'] * PCT_TO_F17, list(o['extent_mm']), o['noise_pct'] * PCT_TO_F17


def cell_mean(img, n, cx, cy, size=PSF):
    """mean of the finite bins whose centres fall in a square of side `size` at (cx, cy)."""
    g = 0.1 * n; c = -19.2 + g * (np.arange(img.shape[0]) + 0.5)
    v = img[np.ix_(np.abs(c - cy) < size / 2, np.abs(c - cx) < size / 2)]; v = v[np.isfinite(v)]
    return (np.nan, np.nan, 0) if v.size == 0 else (v.mean(), v.std() / np.sqrt(v.size), v.size)


def rect(c=SQ, size=PSF, **kw):
    return Rectangle((c[0] - size / 2, c[1] - size / 2), size, size, **kw)


def frame(ax, n, img, ext):
    im = ax.imshow(img, extent=ext, cmap=CMAP, vmin=-CLIM[n], vmax=CLIM[n], interpolation='nearest')
    s = np.array([-25, 25]); t = np.deg2rad(EDGE['tilt'])
    ax.plot(EDGE['x0'] + s * np.sin(t), EDGE['y0'] + s * np.cos(t), color=C['ink'], lw=0.7, ls=(0, (4, 2)), zorder=3)
    ax.set_xlim(-HALF, HALF); ax.set_ylim(HALF, -HALF); ax.set_aspect('equal')
    ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10]); ax.tick_params(labelsize=6, pad=1.5)
    return im


def outline(ax, c=SQ, lw=0.9):
    ax.add_patch(rect(c, fill=False, ec='white', lw=lw + 1.0, zorder=4))
    ax.add_patch(rect(c, fill=False, ec=C['ink'], lw=lw, zorder=5))


# ---- the seven styles ----
def s_contour(ax, im, n, img, mu, sd):
    outline(ax)


def s_value(ax, im, n, img, mu, sd):
    outline(ax)
    ax.annotate(f'${mu:+.1f}\\pm{sd:.1f}$', xy=(SQ[0], SQ[1] + PSF / 2), xytext=(SQ[0], 11.5), ha='center', va='center',
                fontsize=6, zorder=6, color=C['ink'], bbox=dict(fc='white', ec='none', alpha=0.9, pad=1.2),
                arrowprops=dict(arrowstyle='-', lw=0.5, color=C['ink'], shrinkA=2, shrinkB=1))


def s_fill(ax, im, n, img, mu, sd):
    ax.add_patch(rect(fc=CMAP(im.norm(mu)), ec='none', zorder=4))
    outline(ax)


def s_alpha(ax, im, n, img, mu, sd):
    ax.add_patch(rect(fc=CMAP(im.norm(mu)), alpha=0.7, ec='none', zorder=4))
    outline(ax)


def s_hatch(ax, im, n, img, mu, sd):
    """shaded: diagonal hatch over the bins, colour untouched."""
    ax.add_patch(rect(fc='none', ec=C['ink'], lw=0.0, hatch='////', zorder=4, alpha=0.55))
    outline(ax)


def s_dim(ax, im, n, img, mu, sd, keep=0.22):
    """everything outside the square blended towards white; the square keeps its colour."""
    g = 0.1 * n; c = -19.2 + g * (np.arange(img.shape[0]) + 0.5)
    inside = np.outer(np.abs(c - SQ[1]) < PSF / 2, np.abs(c - SQ[0]) < PSF / 2)
    rgba = CMAP(im.norm(np.ma.masked_invalid(img)))
    rgba[~inside, :3] = 1 - keep * (1 - rgba[~inside, :3])
    im.remove(); ax.imshow(rgba, extent=list(im.get_extent()), interpolation='nearest', zorder=2)
    outline(ax)


def s_chip(ax, im, n, img, mu, sd):
    """outline on the map, the mean as a chip on the narrow (fig3 tile) scale."""
    outline(ax)
    s = 3.2; x0, y0 = 7.5, -13.6
    ax.add_patch(Rectangle((x0, y0), s, s, fc=CMAP(0.5 + 0.5 * np.clip(mu / NARROW, -1, 1)), ec=C['ink'], lw=0.6, zorder=5))
    ax.annotate('', xy=(x0, y0 + s / 2), xytext=(SQ[0] + PSF / 2, SQ[1]), zorder=5,
                arrowprops=dict(arrowstyle='->', lw=0.5, color=C['ink'], shrinkA=2, shrinkB=2,
                                connectionstyle='arc3,rad=-0.25'))
    ax.text(x0 + s / 2, y0 + s + 0.6, f'${mu:+.1f}\\pm{sd:.1f}$', ha='center', va='bottom', fontsize=6, zorder=6,
            bbox=dict(fc='white', ec='none', alpha=0.9, pad=0.8))


def s_grid(ax, im, n, img, mu, sd):
    """the PSF lattice of fig3 drawn faintly over the bins, one cell filled with its mean."""
    e = np.clip(PSF * (np.arange(-3, 4)), -HALF, HALF)
    for v in np.unique(e):
        ax.plot([v, v], [-HALF, HALF], color='white', lw=0.9, alpha=0.85, zorder=3.4)
        ax.plot([-HALF, HALF], [v, v], color='white', lw=0.9, alpha=0.85, zorder=3.4)
        ax.plot([v, v], [-HALF, HALF], color=C['ink'], lw=0.4, alpha=0.6, zorder=3.5)
        ax.plot([-HALF, HALF], [v, v], color=C['ink'], lw=0.4, alpha=0.6, zorder=3.5)
    cx, cy = -PSF, 0.0; m2, _, _ = cell_mean(img, n, cx, cy)
    ax.add_patch(rect((cx, cy), fc=CMAP(im.norm(m2)), ec='none', zorder=4))
    outline(ax, (cx, cy))


STYLES = [('contour only', s_contour), ('contour + value', s_value), ('filled with mean', s_fill),
          ('mean, 70% alpha', s_alpha), ('hatched', s_hatch), ('surround dimmed', s_dim),
          ('PSF lattice, one cell', s_grid)]

if __name__ == '__main__':
    setup()
    NC = len(STYLES)
    fig = plt.figure(figsize=(COL2 * 1.55, 4.7))
    W, H, DX, X0, Y0, DY = 0.118, 0.385, 0.129, 0.055, 0.495, 0.435
    for r, n in enumerate((4, 8)):
        img, ext, noise = load(n)
        mu, sd, nb = cell_mean(img, n, *SQ)
        for c, (name, fn) in enumerate(STYLES):
            ax = fig.add_axes([X0 + c * DX, Y0 - r * DY, W, H])
            im = frame(ax, n, img, ext); fn(ax, im, n, img, mu, sd)
            if r == 0: ax.set_title(name, fontsize=7.5, pad=4)
            if c == 0:
                ax.set_ylabel('y (mm)', fontsize=7, labelpad=1)
                ax.text(-0.52, 0.5, f'{n}$\\times${n} px ({0.1 * n:.1f} mm)\nnoise {noise:.0f}' + r'$\times10^{-17}$/bin',
                        transform=ax.transAxes, fontsize=7.5, color=C['ink'], rotation=90, va='center', ha='center')
            else: ax.set_yticklabels([])
            if r == 1: ax.set_xlabel('x (mm)', fontsize=7, labelpad=1)
            else: ax.set_xticklabels([])
        cax = fig.add_axes([X0 + NC * DX + 0.012, Y0 - r * DY + 0.06, 0.009, H - 0.12])
        cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=6); cb.outline.set_linewidth(0.4)
        cb.set_label(r'$(\Delta E-\overline{\Delta E})/E$  ($10^{-17}$)', fontsize=6.5)
        print(f'{n}x{n}: scale +/-{CLIM[n]:.0f}e-17, per-bin noise {noise:.1f}e-17, '
              f'PSF square {mu:+.2f} +/- {sd:.2f}e-17 from {nb} bins')
    fig.text(0.02, 0.985, r'PRL Fig. 3(a) on a regular grid: 4$\times$4 / 8$\times$8 pixel bins, one PSF-sized square '
             f'({PSF:.2f} mm) highlighted seven ways', fontsize=9.5, va='top')
    fig.text(0.02, 0.955, 'mock-up from the stored prd_20 binned maps (full detector, source-centred); dashed line = gold edge. '
             'Colour scale is set by the per-bin noise, so the PSF average sits near white.', fontsize=7, va='top', color='#5f6368')
    save(fig, PRL + 'fig3_binned_options')
