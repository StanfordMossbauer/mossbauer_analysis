"""PRL Fig. 3 data (2026-12-03; replaces the angle scan of prl_fig3.py, kept as it was): delta in PSF tiles and its marginal
across the gold edge with the signal fit, in one of two frames (argument, default 'rotated'):

  rotated   case B of processed_data/square_rotation_test/psf_superblocks_rotated.py (user choice 2026-12-02, 'rotate only'):
            u = x cos(phi_e) - y sin(phi_e) across the gold edge, v = x sin(phi_e) + y cos(phi_e) along it; the edge is u = U_EDGE
  detector  case A = the headline: x, y on the camera, the edge tilted by phi_e        (the letter's Fig. 3, user 2026-12-03)

Common to both:
  * pixels: final_delta_v1.pkl, positions from headline.geometry (03 measurement model + source centre); square |p|, |q| <= 15 mm
    in the drawing frame (p across, q along, q downward, top = q < 0);
  * blocks: PSF = 5.55 mm, edges at 0, +/-PSF, ... in p and q (36 blocks, the outer ones partial);
  * bare / Au: the stored bare mask (F < 0.5), a clean half-plane u < U_EDGE in the rotated coordinate u (asserted);
  * error: standard deviation of 4000 block-bootstrap draws (seed 5), as the headline; bare - Au asserted to reproduce the
    case of psf_superblocks_rotated_v1.pkl (A = psf_block_map_full_v1.pkl = the headline, B = rotated);
  (a) tiles: every block, a block the edge crosses clipped into its bare and its Au part, each coloured with its own mean;
  (b) marginal across the edge: weighted mean per block column in p, the column the edge crosses split into its bare and Au
      parts, counting errors; the signal fit delta_i = c + Dg F_i, F_i = covered gold fraction of the pixel's source disc
      (geometry.gold_fraction, the function behind the bare mask), i.e. the gold step blurred by the source; Dg = Au - bare,
      its error and the 1-sigma band of the curve from the same block bootstrap.
Writes prl/fig3{r,d}_tiles.pkl and prl/fig3{r,d}_marginals.pkl (r = rotated, d = detector)."""
import sys, numpy as np, pandas as pd
REPO = '/home/analysis/mossbauer_analysis'
sys.path[:0] = [REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
import chain as CH, headline as H
from geometry import gold_fraction
FRAME = sys.argv[1] if len(sys.argv) > 1 else 'rotated'; assert FRAME in ('rotated', 'detector'), FRAME
TAG = {'rotated': 'r', 'detector': 'd'}[FRAME]
OD, PRL = CH.OUT_DIR, REPO + '/paper_figures/v3/prl/'
HALF, N_BOOT, SEED = 15.0, 4000, 5

# ---- pixels, geometry, signal template ----
FULL = pd.read_pickle(OD / 'final_delta_v1.pkl')
X, Y, BARE, PSF = H.geometry(OD)
MM = pd.read_pickle(OD / '03_measurement_model.pkl')['meta']
XS, YS = 1000 * np.array(MM['source_centre_m']); DSD, RAD = 1000 * MM['distance_sd'], 1000 * MM['source_radius']
P4 = pd.read_pickle(OD / '04_geometry_14keV.pkl')['fit_14keV']['p']; PHI = float(P4['phi_e'])
F = gold_fraction(X, Y, P4['x_e'], P4['phi_e'], P4['d_sa'], XS, YS, DSD, RAD)
assert ((F < 0.5) == BARE).all(), 'template and bare mask disagree'
W_MMS = float(pd.read_pickle(OD / '05_line_position.pkl')['meta']['line_width_mms'])
FRAC = W_MMS * 1e-3 / 299792458.0                                              # Delta E / E per unit of delta
d, e = FULL['delta'].astype(float), FULL['err'].astype(float)
FIN = FULL['ok'] & np.isfinite(d) & np.isfinite(e) & (e > 0)
t = np.deg2rad(PHI); UR = X * np.cos(t) - Y * np.sin(t)                         # rotated coordinate across the edge: defines the edge
NRM = np.array([np.cos(t), -np.sin(t)]) if FRAME == 'detector' else np.array([1.0, 0.0])   # edge normal in the drawing frame
Pc, Qc = (X, Y) if FRAME == 'detector' else (UR, X * np.sin(t) + Y * np.cos(t))
OK = FIN & (np.abs(Pc) <= HALF) & (np.abs(Qc) <= HALF)
p, q, ur, dd, w, bare, f = Pc[OK], Qc[OK], UR[OK], d[OK], 1 / e[OK] ** 2, BARE[OK], F[OK]
assert ur[bare].max() < ur[~bare].min(), 'bare mask is not a half-plane in the rotated u'
U_EDGE = 0.5 * (ur[bare].max() + ur[~bare].min())                               # the edge: NRM . (p, q) = U_EDGE in the drawing frame
MEAN = np.sum(w * dd) / np.sum(w)
EDGE_LINE = [((U_EDGE - NRM[1] * qq) / NRM[0], qq) for qq in (-HALF, HALF)]      # two points of the edge in the drawing frame
P_EDGE0 = U_EDGE / NRM[0]                                                        # where the edge crosses q = 0
print(f'{FRAME}: {OK.sum()} px, phi_e {PHI:+.3f} deg, edge {EDGE_LINE[0][0]:+.3f} .. {EDGE_LINE[1][0]:+.3f} mm across the square, '
      f'PSF {PSF:.3f} mm, mean delta {MEAN:.4e}')

# ---- blocks and bootstrap multiplicities (as psf_superblocks_rotated.boot) ----
K = int(np.ceil(HALF / PSF)); bp = np.floor(p / PSF).astype(int) + K; bq = np.floor(q / PSF).astype(int) + K
uq, inv = np.unique(bq * 100 + bp, return_inverse=True); NB = uq.size
CNT = np.stack([np.bincount(r, minlength=NB) for r in np.random.default_rng(SEED).integers(0, NB, (N_BOOT, NB))]).astype(float)
bsum = lambda a: np.bincount(inv, a, NB)

# bare - Au, checked against the matching case
S = np.stack([bsum(a * s) for a in (w * dd, w) for s in (bare, ~bare)]); T = CNT @ S.T
LR, LR_ERR = S[0].sum() / S[2].sum() - S[1].sum() / S[3].sum(), float(np.std(T[:, 0] / T[:, 2] - T[:, 1] / T[:, 3]))
REF = pd.read_pickle(REPO + '/processed_data/square_rotation_test/psf_superblocks_rotated_v1.pkl')[
    {'rotated': 'rotated', 'detector': 'axis_aligned'}[FRAME]]['table'].loc['left - right']
assert abs(1e5 * LR - REF.value_1e5) < 1e-6 and abs(1e5 * LR_ERR - REF.err_1e5) < 1e-6, (1e5 * LR, 1e5 * LR_ERR, REF)
if FRAME == 'detector':
    HL = pd.read_pickle(OD / 'psf_block_map_full_v1.pkl')['table'].iloc[0]
    assert abs(1e5 * LR - HL.value_1e5) < 2e-3 and abs(1e5 * LR_ERR - HL.err_1e5) < 2e-3, 'not the headline'
print(f'bare - Au = ({1e5 * LR:+.3f} +/- {1e5 * LR_ERR:.3f}) e-5 = ({1e17 * FRAC * LR:+.2f} +/- {1e17 * FRAC * LR_ERR:.2f}) e-17, as case {"B" if FRAME == "rotated" else "A (headline)"}')

# ---- signal fit delta = c + Dg F, weighted LS, per bootstrap draw from block sums ----
Qs = np.stack([bsum(a) for a in (w, w * f, w * f * f, w * dd, w * dd * f)])    # per block: Sw, SwF, SwFF, Swd, SwdF
def solve(s):
    det = s[0] * s[2] - s[1] ** 2
    return (s[2] * s[3] - s[1] * s[4]) / det, (s[0] * s[4] - s[1] * s[3]) / det   # c, Dg
C0, DG = solve(Qs.sum(1)); CB, DGB = solve((CNT @ Qs.T).T)                    # all blocks; each draw (rows = the five sums)
DG_ERR = float(np.std(DGB)); CHI2 = float(np.sum(w * (dd - C0 - DG * f) ** 2)) / (dd.size - 2)
print(f'signal fit: Dg = Au - bare = ({1e5 * DG:+.3f} +/- {1e5 * DG_ERR:.3f}) e-5 = ({1e17 * FRAC * DG:+.2f} +/- {1e17 * FRAC * DG_ERR:.2f}) e-17 '
      f'(pixel chi2/dof {CHI2:.2f}; the error is the block bootstrap)')

# ---- (b) marginal across the edge: per block column, the column the edge crosses split by side ----
EB = np.clip(PSF * (np.arange(2 * K + 1) - K), -HALF, HALF)
rows = []
for i in range(2 * K):
    for side, sel in (('bare', bare), ('Au', ~bare)):
        m = (bp == i) & sel
        if m.any():
            lo, hi = EB[i], EB[i + 1]
            if ((bp == i) & ~sel).any():                                         # the crossed column: each part up to the edge at q = 0
                lo, hi = (lo, P_EDGE0) if side == 'bare' else (P_EDGE0, hi)
            sw = w[m].sum(); rows.append((lo, hi, np.sum(w[m] * dd[m]) / sw, 1 / np.sqrt(sw)))
lo_, hi_, mb, eb = map(np.array, zip(*rows)); assert np.all(np.diff(lo_) > 0)
fe = np.arange(-HALF, HALF + 0.1, 0.2); k = np.clip(np.digitize(p, fe) - 1, 0, fe.size - 2)
gF = np.bincount(k, w * f, fe.size - 1) / np.bincount(k, w, fe.size - 1); gc = 0.5 * (fe[1:] + fe[:-1])   # F along p, for the curve
# the weighted LS fixes c = MEAN - Dg Fbar, so the curve is MEAN + Dg (F - Fbar); the band is Dg +/- 1 sigma (bootstrap) about that pivot
FBAR = np.sum(w * f) / np.sum(w); assert np.isclose(C0, MEAN - DG * FBAR, rtol=0, atol=1e-12)
curve, c_lo, c_hi = (MEAN + g * (gF - FBAR) for g in (DG, DG - DG_ERR, DG + DG_ERR))
F17 = lambda a: 1e17 * FRAC * (a - MEAN)
pd.to_pickle(dict(frame=FRAME, p_lo=lo_, p_hi=hi_, p_frac17=F17(mb), p_err17=1e17 * FRAC * eb,
                  fit_p=gc, fit_frac17=F17(curve), fit_lo17=F17(np.minimum(c_lo, c_hi)), fit_hi17=F17(np.maximum(c_lo, c_hi)), fit_F=gF, fit_Fbar=FBAR,
                  dg=DG, dg_err=DG_ERR, dg_frac17=1e17 * FRAC * DG, dg_err_frac17=1e17 * FRAC * DG_ERR, fit_chi2_dof=CHI2,
                  bare_minus_au=LR, bare_minus_au_err=LR_ERR, edge_line=EDGE_LINE, p_edge0=P_EDGE0, phi_e=PHI, psf_mm=PSF, mean_delta=MEAN,
                  frac_per_delta=FRAC, n_pixels=int(OK.sum()), n_blocks=NB),
             PRL + f'fig3{TAG}_marginals.pkl')

# ---- (a) tiles, clipped along the edge ----
def clip(poly, sgn):
    """part of a convex polygon with sgn (NRM . pt - U_EDGE) <= 0 (Sutherland-Hodgman, one edge); sgn +1 = bare side."""
    g = lambda pt: sgn * (NRM[0] * pt[0] + NRM[1] * pt[1] - U_EDGE); out = []
    for i in range(len(poly)):
        p1, p2 = poly[i], poly[(i + 1) % len(poly)]; g1, g2 = g(p1), g(p2)
        if g1 <= 0:
            out.append(p1)
        if (g1 < 0 < g2) or (g2 < 0 < g1):
            s_ = g1 / (g1 - g2); out.append((p1[0] + s_ * (p2[0] - p1[0]), p1[1] + s_ * (p2[1] - p1[1])))
    return out
tiles = []
for j in range(2 * K):
    for i in range(2 * K):
        inb = (bp == i) & (bq == j); rect = [(EB[i], EB[j]), (EB[i + 1], EB[j]), (EB[i + 1], EB[j + 1]), (EB[i], EB[j + 1])]
        for side, sel, sgn in (('bare', inb & bare, 1), ('Au', inb & ~bare, -1)):
            if sel.any():
                sw, swd = w[sel].sum(), (w * dd)[sel].sum()
                tiles.append(dict(bp=i, bq=j, side=side, n_pixels=int(sel.sum()), frac=FRAC * (swd / sw - MEAN), err_frac=FRAC / np.sqrt(sw),
                                  polygon=clip(rect, sgn)))
TL = pd.DataFrame(tiles)
TL.attrs = dict(frame=FRAME, edge_line=EDGE_LINE, u_edge=U_EDGE, phi_e=PHI, psf_mm=PSF, mean_delta=MEAN, mean_frac=FRAC * MEAN, frac_per_delta=FRAC, block_edges_mm=EB)
TL.to_pickle(PRL + f'fig3{TAG}_tiles.pkl')
print(f"{len(TL)} tile pieces ({(TL.groupby(['bp', 'bq']).size() == 2).sum()} blocks split by the edge), "
      f"range {1e17 * TL.frac.min():+.2f} to {1e17 * TL.frac.max():+.2f} e-17; marginal {len(rows)} points")
