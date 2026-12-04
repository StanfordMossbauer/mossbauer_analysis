"""Shared helpers of the PRD figures (prd_01 ... prd_06): paths, detector-map drawing in the physical layout (0.1 mm grid,
y drawn downward, right half = Au side), inset colour bar with a title, chi2/nu helper."""
import sys, numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
REPO = '/home/analysis/mossbauer_analysis'
sys.path[:0] = [REPO, REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools', REPO + '/paper_figures/v3/scripts']
from style import setup, C, COL1, COL2, label, save
OD = REPO + '/processed_data/complete_analysis_v3/'
OUTD = REPO + '/paper_figures/v3/prd/'
EXT = (-19.2, 19.2, 17.6, -17.6)            # physical layout (352 x 384 at 0.1 mm), y downward
AU_TXT = '#b07d0a'


def phys(raw):
    """raw (176, 768) -> physical (352, 384) layout."""
    from utility.spatial_utils import convert_image
    return convert_image(np.asarray(raw, float))


def dmap(fig, ax, img, vmin, vmax, cmap='viridis', cbl='', ticks=None, cb=True, xl=True, yl=True):
    im = ax.imshow(img, extent=EXT, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest', aspect='equal')
    ax.set_xlim(-19.2, 19.2); ax.set_ylim(17.6, -17.6); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15])
    if xl: ax.set_xlabel('x (mm)', labelpad=1)
    else: ax.tick_params(labelbottom=False)
    if yl: ax.set_ylabel('y (mm)', labelpad=0)
    else: ax.tick_params(labelleft=False)
    if cb:
        cax = inset_axes(ax, width='4%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
        c = ax.figure.colorbar(im, cax=cax, ticks=ticks); cax.set_title(cbl, fontsize=6.5, pad=3, loc='left'); c.outline.set_linewidth(0.4); cax.tick_params(length=2, labelsize=6)
    return im


def sides(ax, y=1.015):
    ax.text(0.02, y, 'bare', transform=ax.transAxes, fontsize=6.5, va='bottom')
    ax.text(0.98, y, 'Au side', transform=ax.transAxes, fontsize=6.5, va='bottom', ha='right', color=AU_TXT)


def chi2nu(y, m, e, npar):
    ok = np.isfinite(y) & np.isfinite(m) & np.isfinite(e) & (e > 0)
    return float(np.sum(((y[ok] - m[ok]) / e[ok]) ** 2) / (ok.sum() - npar)), int(ok.sum() - npar)
