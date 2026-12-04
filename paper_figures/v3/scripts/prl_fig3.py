"""PRL Fig. 3 data (2026-11-30): (a) delta in point-spread-function tiles, (b) the half - half difference against the angle
of a dividing line pivoting on the gold edge. Both use the pixels, blocks, bare / Au assignment and bootstrap of the
headline (complete_analysis_v2/tools/psf_block_map.py run on the v3 products):

  * pixels: final_delta_square_v1.pkl, the 30 mm square |x|, |y| <= 15 mm in DETECTOR coordinates
    (03c x_mm, y_mm are relative to the source centre; the source centre of step 04 is added);
  * blocks: PSF = 2 R_src (d_sd - d_sa) / d_sa = 5.55 mm, edges at 0, +/-PSF, ...: 36 blocks, the outer ones partial;
  * sides: a pixel is bare when less than half of its source disc sees gold (the stored 'bare' mask). That boundary is
    the straight line x = a + b y fitted here (asserted: no pixel disagrees); the angle scan rotates it about (a, 0);
  * a block the line crosses enters each side with its own pixels there (sums of w delta and of w per side), i.e. it
    counts on both sides in proportion to its weight on each. In (a) such a block is drawn as two pieces, each coloured
    with the weighted mean of its own pixels;
  * error: standard deviation of 4000 block-bootstrap contrasts (seed 5), the headline's only uncertainty. theta = 0
    reproduces bare - Au of psf_block_map_v1.pkl exactly (asserted).

Writes prl/fig3_angle_scan.pkl, prl/fig3_tiles.pkl and a single-file preview prl/fig3_delta_map_angle.{pdf,png}.
export_prl.py dumps the panel data; nb_cells/prl.py draws the paper figure. Previous version: ../before_psf_tiles_20261130/."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'; PRL = REPO + '/paper_figures/v3/prl/'
FD = pd.read_pickle(OD + 'final_delta_square_v1.pkl'); G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']; PB = pd.read_pickle(OD + 'psf_block_map_v1.pkl')
EV_PER_DELTA = float(PB['ev_per_delta'])                                       # W E_gamma / c: eV per unit of delta
FRAC_PER_DELTA = float(FD['linewidth_mm_s']) * 1e-3 / 299792458.0              # W / c: Delta E / E per unit of delta
N_BOOT, SEED = 4000, 5                                                         # as the headline

# ---- pixels of the headline, in detector coordinates ----
iy, ix = P.pixel_x.values.astype(int), P.pixel_y.values.astype(int)            # (row, column) of every 03c pixel
d, e, ok, bare = (FD[k][iy, ix] for k in ('delta', 'err', 'ok', 'bare'))
m = ok & np.isfinite(d) & np.isfinite(e) & (e > 0)
XS, YS = float(G4['geometry']['x_s']), float(G4['geometry']['y_s'])            # source centre on the camera (mm)
x, y = P.x_mm.values[m] + XS, P.y_mm.values[m] + YS
d, w, bare = d[m].astype(float), 1 / e[m].astype(float) ** 2, bare[m].astype(bool)
MEAN, PSF = float(FD['mean']), float(FD['psf_mm']); K = int(np.ceil(15 / PSF))
assert np.isclose(np.sum(w * d) / np.sum(w), MEAN, rtol=1e-9), 'pixel set differs from the headline'
print(f'{m.sum()} pixels, mean delta {MEAN:.4e}, PSF {PSF:.3f} mm, {EV_PER_DELTA * 1e-5:.4e} eV per 1e-5 of delta')

# ---- blocks: edges at 0, +/-PSF, ... (the headline's labels) ----
bx, by = np.floor(x / PSF).astype(int) + K, np.floor(y / PSF).astype(int) + K
u, inv = np.unique(by * 100 + bx, return_inverse=True); NB = u.size
CNT = np.stack([np.bincount(r, minlength=NB) for r in np.random.default_rng(SEED).integers(0, NB, (N_BOOT, NB))]).astype(float)

# ---- the bare / Au boundary as a straight line x = a + b y ----
rows_ = []
for yy in np.unique(y):
    r = y == yy
    if bare[r].any() and (~bare[r]).any():
        rows_.append((yy, 0.5 * (x[r & bare].max() + x[r & ~bare].min())))
yb, xb = np.array(rows_).T; b, a = np.polyfit(yb, xb, 1)
A0 = x < a + b * y
assert (A0 == bare).all(), f'{(A0 != bare).sum()} pixels disagree with the stored bare mask'
PSI0 = np.arctan(b)
print(f'gold edge on the camera: x = {a:+.4f} {b:+.5f} y mm (tilt {np.degrees(PSI0):+.3f} deg), matches the bare mask')


def contrast(A):
    """mean of side A - mean of side B, counting error, bootstrap error; blocks split by side (headline's boot())."""
    s = np.stack([np.bincount(inv, q * sd, NB) for q in (w * d, w) for sd in (A, ~A)])
    v = s[0].sum() / s[2].sum() - s[1].sum() / s[3].sum()
    t = CNT @ s.T
    return v, float(np.hypot(1 / np.sqrt(s[2].sum()), 1 / np.sqrt(s[3].sum()))), float(np.std(t[:, 0] / t[:, 2] - t[:, 1] / t[:, 3]))


# ---- (b) angle scan ----
TH = np.arange(0, 182, 2.0)
R = pd.DataFrame([(t, *contrast((x - a) * np.cos(PSI0 + np.radians(t)) - y * np.sin(PSI0 + np.radians(t)) < 0)) for t in TH],
                 columns=['theta', 'diff', 'stat', 'err'])
h = PB['table'].iloc[0]
assert np.isclose(1e5 * R['diff'][0], h['value_1e5'], atol=1e-9) and np.isclose(1e5 * R['err'][0], h['err_1e5'], atol=1e-9), (R.iloc[0], h)
r0 = R.iloc[0]
print(f"theta 0 = bare - Au: {1e5 * r0['diff']:+.3f} +/- {1e5 * r0['err']:.3f} e-5 (counting {1e5 * r0['stat']:.3f}) = "
      f"({EV_PER_DELTA * r0['diff'] * 1e13:+.2f} +/- {EV_PER_DELTA * r0['err'] * 1e13:.2f}) e-13 eV, as the headline")
nul = R[(R.theta > 0) & (R.theta < 180)]; j = nul['diff'].abs().idxmax()
print(f"largest null channel: {1e5 * R['diff'][j]:+.2f} +/- {1e5 * R['err'][j]:.2f} e-5 at {R.theta[j]:.0f} deg")
R.attrs = dict(edge_a_mm=a, edge_b=b, pivot_mm=(a, 0.0), psf_mm=PSF, n_boot=N_BOOT, seed=SEED, ev_per_delta=EV_PER_DELTA, frac_per_delta=FRAC_PER_DELTA)
R.to_pickle(PRL + 'fig3_angle_scan.pkl')


# ---- (a) tiles of PSF size, split along the gold edge ----
def clip(poly, sgn):
    """part of a convex polygon with sgn (x - a - b y) <= 0 (Sutherland-Hodgman, one edge)."""
    f = lambda p: sgn * (p[0] - a - b * p[1]); out = []
    for i in range(len(poly)):
        p1, p2 = poly[i], poly[(i + 1) % len(poly)]; f1, f2 = f(p1), f(p2)
        if f1 <= 0:
            out.append(p1)
        if (f1 < 0 < f2) or (f2 < 0 < f1):
            t = f1 / (f1 - f2); out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    return out


edges = np.clip(PSF * (np.arange(2 * K + 1) - K), -15, 15); tiles = []
for j_ in range(2 * K):
    for i_ in range(2 * K):
        rect = [(edges[i_], edges[j_]), (edges[i_ + 1], edges[j_]), (edges[i_ + 1], edges[j_ + 1]), (edges[i_], edges[j_ + 1])]
        inb = (bx == i_) & (by == j_)
        for side, sel, sgn in (('bare', inb & A0, 1), ('Au', inb & ~A0, -1)):
            if sel.any():
                sw, swd = w[sel].sum(), (w * d)[sel].sum()
                tiles.append(dict(bx=i_, by=j_, side=side, n_pixels=int(sel.sum()), pct=100 * (swd / sw / MEAN - 1),
                                  err_pct=100 / np.sqrt(sw) / MEAN, frac=FRAC_PER_DELTA * (swd / sw - MEAN),
                                  err_frac=FRAC_PER_DELTA / np.sqrt(sw), polygon=clip(rect, sgn)))
T = pd.DataFrame(tiles)
T.attrs = dict(edge_a_mm=a, edge_b=b, psf_mm=PSF, mean_delta=MEAN, mean_frac=FRAC_PER_DELTA * MEAN, frac_per_delta=FRAC_PER_DELTA, block_edges_mm=edges)
T.to_pickle(PRL + 'fig3_tiles.pkl')
print(f"{len(T)} tile pieces ({(T.groupby(['bx', 'by']).size() == 2).sum()} blocks split by the edge); "
      f"rms of the full-size blocks {T[T.n_pixels > 2500].pct.std():.2f} %, range {T.pct.min():+.2f} to {T.pct.max():+.2f} %")

# ---- single-file preview (the paper figure is nb_cells/prl.py) ----
setup()
fig = plt.figure(figsize=(COL2, 2.75))
ax = fig.add_axes([0.05, 0.14, 0.30, 0.80]); f17 = 1e17 * T.frac.values; lim = np.ceil(np.abs(f17).max())
pc = PolyCollection(T.polygon.tolist(), array=f17, cmap='RdBu_r', edgecolors='white', linewidths=0.4); pc.set_clim(-lim, lim)
ax.add_collection(pc); yy = np.array([-15, 15]); ax.plot(a + b * yy, yy, color=C['ink'], lw=0.7, ls=(0, (4, 2)))
ax.set_xlim(-15, 15); ax.set_ylim(15, -15); ax.set_aspect('equal'); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15])
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)'); fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.03, label=r'$(\Delta E-\overline{\Delta E})/E$ ($10^{-17}$)')
label(ax, '(a)', x=-0.13, y=1.07)
bx_ = fig.add_axes([0.50, 0.14, 0.42, 0.80]); v, s = 1e17 * FRAC_PER_DELTA * R['diff'], 1e17 * FRAC_PER_DELTA * R['err']
bx_.fill_between(R.theta, v - 1.96 * s, v + 1.96 * s, color=C['band2'], alpha=0.45, lw=0, label='95%')
bx_.fill_between(R.theta, v - s, v + s, color=C['band2'], alpha=0.95, lw=0, label='68%  (PSF-block bootstrap)')
bx_.plot(R.theta, v, color=C['ink'], lw=1.0); bx_.axhline(0, color=C['ink'], lw=0.5)
bx_.set_xlim(0, 180); bx_.set_xticks(np.arange(0, 181, 45)); bx_.legend(loc='lower left', fontsize=6)
bx_.set_xlabel(r'angle $\theta$ of the dividing line from the gold edge (deg)'); bx_.set_ylabel(r'$(\Delta E_A-\Delta E_B)/E$  ($10^{-17}$)')
lo, hi = bx_.get_ylim(); b2 = bx_.twinx(); b2.set_ylim(lo * 1e-17 * 14.4e3 * 1e13, hi * 1e-17 * 14.4e3 * 1e13)
b2.set_ylabel(r'$\Delta E$ ($10^{-13}$ eV)'); bx_.tick_params(right=False); label(bx_, '(b)', x=-0.1, y=1.07)
save(fig, PRL + 'fig3_delta_map_angle')
