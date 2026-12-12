"""Export the plotted data of PRD Figs. 20-29 (group c; prd_24 retired) to figure_data/ (only what the panels draw).
Computation as in the reference scripts prd_20 ... prd_29 (kept unchanged). Reads the v2 chain products."""
import re, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/analysis/mossbauer_analysis/paper_figures/v3/scripts')
from figkit import dump
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
import pandas as _pd; W_LINE = float(_pd.read_pickle('/home/analysis/mossbauer_analysis/processed_data/complete_analysis_v3/final_delta_square_v1.pkl')['linewidth_mm_s'])   # v3 line width (mm/s)
EV_PER_DELTA = W_LINE / 299792458000.0 * 14400.0                       # eV per unit of delta, from the v3 line width
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']; G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
EDGE = dict(edge_x0_mm=X0, edge_y0_mm=Y0, edge_tilt_deg=PHI)
EXT = (-19.2, 19.2, 19.2, -19.2); N, G = 384, 0.1
iy, ix = P.pixel_x.values.astype(int), P.pixel_y.values.astype(int)
MEAN = float(FD['mean'])

def grid(dmap, emap, okmap=None):
    d, e = dmap[iy, ix].astype(float), emap[iy, ix].astype(float)
    m = np.isfinite(d) & np.isfinite(e) & (e > 0)
    if okmap is not None: m &= okmap[iy, ix]
    gx = np.floor((P.x_mm.values[m] + 19.2) / G).astype(int); gy = np.floor((P.y_mm.values[m] + 19.2) / G).astype(int)
    W = np.zeros((N, N)); V = np.zeros((N, N)); W[gy, gx] = 1 / e[m] ** 2; V[gy, gx] = d[m]
    return W, V
def block(W, V, n):
    w = W.reshape(N // n, n, N // n, n); v = V.reshape(N // n, n, N // n, n); sw = w.sum((1, 3)); full = (w > 0).sum((1, 3)) >= max(1, n * n // 2)
    return np.where(full, (w * v).sum((1, 3)) / np.where(sw > 0, sw, 1), np.nan), np.where(full, 1 / np.sqrt(np.where(sw > 0, sw, 1)), np.nan)
def profile(W, V, axis, n, min_frac=0.0):
    s1 = W.sum(axis).reshape(-1, n).sum(1); s2 = (W * V).sum(axis).reshape(-1, n).sum(1); k = s1 > max(min_frac * np.median(s1[s1 > 0]), 0)
    return np.where(k, s2 / np.where(k, s1, 1), np.nan), np.where(k, 1 / np.sqrt(np.where(k, s1, 1)), np.nan)
centres = lambda n: -19.2 + G * n * (np.arange(N // n) + 0.5)

# ================= prd_20: maps at 1, 4, 8, 16 pixels + marginals =================
W, V = grid(FD['delta'], FD['err'], FD['ok'])
F20 = 'prd_20_maps_averaging'
for key, n, rng in (('a_map_1x1', 1, 30), ('b_map_4x4', 4, 10), ('c_map_8x8', 8, 5), ('d_map_16x16', 16, 4)):
    mb, _ = block(W, V, n); rv, ns = FD['variation_by_bin'][n]
    dump(F20, key, image_pct=(100 * (mb / MEAN - 1)).astype(np.float32), extent_mm=EXT, block_px=n, scale_pct=rng, noise_pct=float(ns), real_pct=float(rv), **EDGE)
for key, axis in (('e_column_profile', 0), ('f_row_profile', 1)):
    out = {}
    for n in (1, 4, 8, 16):
        pm, pe = profile(W, V, axis, n); out[f'x_{n}'] = centres(n); out[f'pct_{n}'] = 100 * (pm / MEAN - 1); out[f'err_{n}'] = 100 * pe / MEAN
    dump(F20, key, **out, mean_delta=MEAN, edge_x0_mm=X0 if axis == 0 else None, note='weighted mean over all rows (columns) in bins of n lines')

# ================= prd_21: 8x8 map with marginals =================
mb, _ = block(W, V, 8); pc, ec = profile(W, V, 0, 8, 1e-9); pr, er = profile(W, V, 1, 8, 1e-9)
k0 = W.sum(0).reshape(-1, 8).sum(1) > 100; k1 = W.sum(1).reshape(-1, 8).sum(1) > 100
pc, ec = np.where(k0, pc, np.nan), np.where(k0, ec, np.nan); pr, er = np.where(k1, pr, np.nan), np.where(k1, er, np.nan)
chi = {}
for nm, p_, e_ in (('column', pc, ec), ('row', pr, er)):
    k = np.isfinite(p_); w_ = 1 / e_[k] ** 2; mu = np.sum(w_ * p_[k]) / w_.sum(); chi[nm] = float(np.sum(w_ * (p_[k] - mu) ** 2) / (k.sum() - 1))
dump('prd_21_map_marginals', 'a_map_marginals', image_pct=(100 * (mb / MEAN - 1)).astype(np.float32), extent_mm=EXT, x_mm=centres(8),
     col_pct=100 * (pc / MEAN - 1), col_err=100 * ec / MEAN, row_pct=100 * (pr / MEAN - 1), row_err=100 * er / MEAN,
     chi2_col=chi['column'], chi2_row=chi['row'], mean_delta=MEAN, **EDGE, note='8x8 blocks, profiles in bins of 8 lines; chi2/dof against a constant')

# ================= prd_22: correction sequence =================
B = pd.read_pickle(OD + 'daily_chord_v1.pkl')['days']; k = 'night factor, depth ratio'
A = B.activity_mci.to_numpy(); g = B.g_night.to_numpy(); d2, e2 = B[f'delta | {k}'].to_numpy(), B[f'err | {k}'].to_numpy()
ST = [('1 depth ratio', d2 * g), ('2 / night factor', d2), ('3 x drive velocity', B[f'delta | {k}, velocity'].to_numpy()),
      ('4 x pile-up (a)', B[f'delta | {k}, velocity, pile-up a'].to_numpy()), ('5 x pile-up (b)', B[f'delta | {k}, velocity, pile-up a+b'].to_numpy())]
def line(y, e, A=A):
    w = 1 / e ** 2; X = np.stack([np.ones_like(A), A - A.mean()], 1); cv = np.linalg.inv(X.T @ (w[:, None] * X)); c = cv @ X.T @ (w * y)
    chi = float(np.sum(w * (y - X @ c) ** 2) / (len(y) - 2)); mu = np.sum(w * y) / w.sum(); chim = float(np.sum(w * (y - mu) ** 2) / (len(y) - 1))
    return c, 100 * c[1] / c[0], 100 * np.sqrt(cv[1, 1] * max(chi, 1)) / c[0], chi, mu, 1 / np.sqrt(w.sum()), chim
R = [(nm, d, e2 * d / d2, *line(d, e2 * d / d2)) for nm, d in ST]
F22 = 'prd_22_correction_sequence'
dump(F22, 'a_delta_vs_activity', activity=A, stages=[r[0] for r in R], delta=[r[1] for r in R], err=[r[2] for r in R],
     intercept=[r[3][0] for r in R], slope_abs=[r[3][1] for r in R], a_mean=A.mean(), show=[0, 1, 4], note='weighted line about the mean activity')
dump(F22, 'b_slope', stages=[r[0] for r in R], slope_pct=[r[4] for r in R], slope_err=[r[5] for r in R], chi2_line=[r[6] for r in R])
dump(F22, 'c_mean', stages=[r[0] for r in R], mean=[r[7] for r in R], mean_err=[r[8] for r in R], chi2_mean=[r[9] for r in R], ev_per_delta=EV_PER_DELTA)

# ================= prd_23: daily delta and Allan =================
KEY = FD['map_key'][6:]; T = FD['time']['days']; AL = FD['time']['allan']
y, e = T[f'delta | {KEY}'].to_numpy(), T[f'err | {KEY}'].to_numpy(); w = 1 / e ** 2; mu = np.sum(w * y) / w.sum(); emu = 1 / np.sqrt(w.sum()); chi = np.sum(w * (y - mu) ** 2) / (len(y) - 1)
dump('prd_23_daily_allan', 'a_daily_delta', date=pd.to_datetime(T.index).values, delta=y, err=e, mean=mu, mean_err=emu, chi2_dof=float(chi), nu=len(y) - 1, ev_per_delta=EV_PER_DELTA,
     note='band = mean +/- stat error x sqrt(chi2/dof)')
i0 = int(np.nanargmin(AL.allan))
dump('prd_23_daily_allan', 'b_allan', tau_days=AL.tau_days.values, allan=AL.allan.values, pairs=AL.pairs.values, counting_noise=AL.counting_noise.values,
     tau_min=int(AL.tau_days[i0]), allan_min=float(AL.allan[i0]), noise_at_min=float(AL.counting_noise[i0]), ev_per_delta=EV_PER_DELTA,
     note='error bars = allan / sqrt(pairs) (rough); counting noise simulated')

# ================= prd_25: outlier days =================
O = pd.read_pickle(REPO + '/processed_data/complete_analysis_v1_R4_fwbw_kfit/daily_outliers_v1.pkl'); S, X, LIM = O['score'], O['days'], O['limit']
EXCL = pd.to_datetime(['20260419', '20260403', '20260415', '20260418', '20260510', '20260512', '20260517', '20260523', '20260528', '20260530',
                       '20260519', '20260521', '20260522', '20260527', '20260611', '20260622', '20260708'])
assert set(S.index[(np.abs(S) > LIM).any(axis=1)]) == set(EXCL)
NAMES = {'fwbw': 'fw − bw (raw)', 'delta': r'$\delta$ (full)', 'delta_fixed': r'$\delta$ (fixed chord)', 'g_night': 'night factor', 'ratio': 'night input',
         'spread': 'night spread', 'flagged': 'night flagged px', 'frames_main': 'main frames', 'frames_night': 'night frames',
         'lr': 'left − right', 'tb': 'top − bottom', 'D': 'slow piezo D'}
Z = np.abs(S.to_numpy().T); Z = np.digitize(np.where(np.isfinite(Z), Z, 0), [2, LIM, 20])
dump('prd_25_outlier_days', 'a_score_matrix', date=S.index.values, category=Z.astype(np.int8), metrics=[NAMES[c] for c in S.columns], limit=LIM,
     category_labels=['<2', '2–4', '4–20', '>20'], excluded=EXCL.values, note='selection made on the 153-day v1 products (complete_analysis_v1_R4_fwbw_kfit), same 17 days left out of v2')
keep = ~S.index.isin(EXCL)
dump('prd_25_outlier_days', 'b_frames_flagged', date=S.index.values, frames_main=X.frames_main.to_numpy(), flagged=X.flagged.to_numpy(), keep=keep)

# ================= prd_26: slow piezo =================
SP = pd.read_pickle(OD + 'slow_piezo_delta_v1.pkl'); SU = SP['summary']
Wd, Vd = grid(SP['D_map'], SP['D_err']); mbD, ebD = block(Wd, Vd, 16); kk = np.isfinite(mbD)
pcD, ecD = profile(Wd, Vd, 0, 32, 0.2); prD, erD = profile(Wd, Vd, 1, 32, 0.2)
chi_c = float(np.nanmean((pcD / ecD) ** 2)); chi_r = float(np.nanmean((prD / erD) ** 2))
dump('prd_26_slow_piezo', 'a_D_map', image_e5=(1e5 * mbD).astype(np.float32), extent_mm=EXT, x_mm=centres(32), col_e5=1e5 * pcD, col_err=1e5 * ecD, row_e5=1e5 * prD, row_err=1e5 * erD,
     chi2_blocks=float(np.mean((mbD[kk] / ebD[kk]) ** 2)), chi2_col=chi_c, chi2_row=chi_r, **EDGE, note='16x16 blocks; profiles in bins of 32 lines; chi2/dof against zero')
TD = SP['days']
dump('prd_26_slow_piezo', 'b_daily_D', date=pd.to_datetime(TD.index).values, D=TD.D.to_numpy(), D_err=TD.D_err.to_numpy(), D_mean=float(SU['D']), D_mean_err=float(SU['D_err']),
     D_eV=float(SU['D_eV']), D_err_eV=float(SU['D_err_eV']), chi2_dof=float(SU['chi2_dof_days']))
AT = SP['allan_time']; j0 = int(np.nanargmin(AT.allan))
dump('prd_26_slow_piezo', 'c_allan', tau_days=AT.tau_days.values, allan=AT.allan.values, pairs=AT.pairs.values, counting_noise=AT.counting_noise.values,
     tau_min=int(AT.tau_days[j0]), allan_min=float(AT.allan[j0]))
# W_LINE: the v3 line width, read at the top
dv = abs(float(SU['D'])) * W_LINE * 1e6; dve = float(SU['D_err']) * W_LINE * 1e6
dump('prd_26_slow_piezo', 'd_strain_gauge', labels=['Mössbauer |D|', 'strain gauge', r'strain gauge $\times\langle g\rangle$'], dv_nm_s=[dv, 2.35, 2.09], dv_err=[dve, 0.0, 0.0],
     ratio_moessbauer_over_sg=dv / 2.35, note='strain-gauge numbers from INDEX.md prd_26 (dV/dt = 0.4705 uV/s x 2.5 nm/uV, x 2 for the polarity difference; <g> = 0.89); '
     'no product file; sign relation not documented, so magnitudes')
print(f'prd_26: |Delta v| Moessbauer {dv:.2f} +/- {dve:.2f} nm/s vs strain gauge 2.35 nm/s')

# ================= prd_27: radial profiles =================
MM_ = pd.read_pickle(OD + '03_measurement_model.pkl'); MP = MM_['pixels']; NY, NX = FD['delta'].shape
K = float(G4['fit_14keV']['p']['d_sa']) / (1e3 * MM_['meta']['distance_sd']); PSF = float(FD['sample_plane']['psf_radius_detector_mm'])
sh = lambda c: MP[c].to_numpy(float).reshape(NY, NX)
xr, yr, xd, yd = sh('x_rel_source_mm'), sh('y_rel_source_mm'), sh('x_mm'), sh('y_mm')
Rr = np.hypot(xr, yr); a_ = np.deg2rad(PHI); DIST = (xd - X0) * np.cos(a_) - (yd - Y0) * np.sin(a_)
dl, er_, ok = FD['delta'].astype(float), FD['err'].astype(float), FD['ok']; ok = ok & np.isfinite(dl) & np.isfinite(er_) & (er_ > 0)
v, wv = 100 * (dl / MEAN - 1), 1 / (100 * er_ / MEAN) ** 2
EDG = np.arange(0, 25.01, 1.0); RC = 0.5 * (EDG[1:] + EDG[:-1]); usable = MP['usable'].to_numpy(bool).reshape(NY, NX)
COVER = np.array([((Rr[usable] >= lo) & (Rr[usable] < hi)).sum() * 0.01 / (np.pi * (hi * hi - lo * lo)) for lo, hi in zip(EDG[:-1], EDG[1:])])
COVER = COVER / np.median(COVER[RC < 10]); PARTIAL = RC[(RC > 5) & (COVER < 0.9)].min() - 0.5
def rings(sel):
    out = []
    for lo, hi in zip(EDG[:-1], EDG[1:]):
        m = sel & (Rr >= lo) & (Rr < hi)
        if m.sum() < 50: out.append((np.nan, np.nan)); continue
        sw = wv[m].sum(); out.append(((wv[m] * v[m]).sum() / sw, 1 / np.sqrt(sw)))
    return np.array(out)
BARE = rings(ok & (DIST < -PSF)); AU = rings(ok & (DIST > PSF))
Dd = AU[:, 0] - BARE[:, 0]; DE = np.hypot(AU[:, 1], BARE[:, 1]); kd = np.isfinite(Dd); ww = 1 / DE[kd] ** 2; c0 = np.sum(ww * Dd[kd]) / ww.sum()
dump('prd_27_radial_profiles', 'a_bare_au', r_mm=RC, bare=BARE[:, 0], bare_err=BARE[:, 1], au=AU[:, 0], au_err=AU[:, 1], partial_from_mm=float(PARTIAL), k_sample=K,
     mean_delta=MEAN, ev_per_delta=EV_PER_DELTA, psf_mm=PSF)
dump('prd_27_radial_profiles', 'b_au_minus_bare', r_mm=RC, diff=Dd, err=DE, mean=float(c0), mean_err=float(1 / np.sqrt(ww.sum())),
     chi2_const=float(np.sum(ww * (Dd[kd] - c0) ** 2) / (kd.sum() - 1)), chi2_zero=float(np.mean((Dd[kd] / DE[kd]) ** 2)), partial_from_mm=float(PARTIAL), k_sample=K)

# ================= prd_28: sample plane =================
S2 = FD['sample_plane']; P4 = G4['fit_14keV']['p']; XS, YS = (1e3 * v_ for v_ in MM_['meta']['source_centre_m'])
SX, SY, SEEN = S2['x_mm'], S2['y_mm'], S2['seen']; REC = np.where(SEEN, 100 * S2['delta_rel'], np.nan); NOI = np.where(SEEN, 100 * S2['noise_rel'], np.nan)
GX, GY = np.meshgrid(SX, SY); PE = np.deg2rad(float(P4['phi_e'])); GOLD = (GX + XS) * np.cos(PE) - (GY + YS) * np.sin(PE) > float(P4['x_e']) * np.cos(PE)
def sprof(axis):
    n = np.isfinite(REC).sum(axis)
    m = np.where(n > 0, np.nansum(REC, axis=axis) / np.maximum(n, 1), np.nan)
    e = np.sqrt(np.nansum(NOI ** 2, axis=axis)) / np.maximum(n, 1); kk = n >= 10; return np.where(kk, m, np.nan), np.where(kk, e, np.nan)
spc, sec = sprof(0); spr, ser = sprof(1)
dump('prd_28_sample_plane', 'a_sample_map', image_pct=REC.astype(np.float32), gold=GOLD, x_mm=SX, y_mm=SY, col_pct=spc, col_err=sec, row_pct=spr, row_err=ser,
     lam=float(S2['lam']), chi2_n=float(S2['chi2_n']), fwhm_mm=float(S2['point_response'].fwhm_diameter_mm.median()), cell_noise_pct=float(np.nanmedian(NOI)),
     note='marginal bands: cell noise added as if independent (approximation)')

# ================= prd_29: uncertainty of Au − bare (the headline signal fit) and of top − bottom (30 mm square, block bootstrap) =================
# Au − bare is the headline (user 2026-12-08 / 2026-12-12): the fit delta_i = c + Dg F_i, F_i = covered gold fraction of the pixel's
# source disc, Au − bare = +Dg, as prl_fig3_rotated.py detector (user 2026-12-12: Fig. 29 shows the fit, not the split). Its error
# against the block size is the same bootstrap as the split's scan of psf_block_map_full.py (blocks with edges at x, y = 0, 2000
# draws, seed 5); asserted below: the split's saved scan is reproduced exactly with these blocks and draws, and the fit at the PSF
# with 4000 draws is the headline (prl/fig3d_marginals.pkl). top − bottom stays the split estimator (it has no signal shape).
sys.path[:0] = [REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
import chain as _CH, headline as _H
from geometry import gold_fraction as _gold_fraction
_OD = _CH.OUT_DIR; _X, _Y, _BARE, _PSF = _H.geometry(_OD)
_MM = pd.read_pickle(_OD / '03_measurement_model.pkl')['meta']; _P4 = pd.read_pickle(_OD / '04_geometry_14keV.pkl')['fit_14keV']['p']
_XS, _YS = 1000 * np.array(_MM['source_centre_m'])
_FG = _gold_fraction(_X, _Y, _P4['x_e'], _P4['phi_e'], _P4['d_sa'], _XS, _YS, 1000 * _MM['distance_sd'], 1000 * _MM['source_radius'])
assert ((_FG < 0.5) == _BARE).all(), 'template and bare mask disagree'
_d, _e = FD['delta'].astype(float), FD['err'].astype(float)
_OK = FD['ok'] & np.isfinite(_d) & np.isfinite(_e) & (_e > 0) & (np.abs(_X) <= 15) & (np.abs(_Y) <= 15)
_x, _y, _dd, _w, _bare, _f = _X[_OK], _Y[_OK], _d[_OK], 1 / _e[_OK] ** 2, _BARE[_OK], _FG[_OK]
def _solve(s):                                                     # weighted LS of delta = c + Dg F from the five sums
    det = s[0] * s[2] - s[1] ** 2
    return (s[2] * s[3] - s[1] * s[4]) / det, (s[0] * s[4] - s[1] * s[3]) / det
def _boot(b, n, seed=5):                                           # std of Dg and of the split over block-bootstrap draws
    lab = (np.floor(_y / b).astype(int) + 500) * 1000 + np.floor(_x / b).astype(int) + 500
    u, inv = np.unique(lab, return_inverse=True); nb = u.size; bs = lambda a: np.bincount(inv, a, nb)
    cnt = np.stack([np.bincount(r, minlength=nb) for r in np.random.default_rng(seed).integers(0, nb, (n, nb))]).astype(float)
    S = np.stack([bs(a * s) for a in (_w * _dd, _w) for s in (_bare, ~_bare)]); T = cnt @ S.T
    Qs = np.stack([bs(a) for a in (_w, _w * _f, _w * _f * _f, _w * _dd, _w * _dd * _f)])
    return float(np.std(_solve((cnt @ Qs.T).T)[1])), float(np.std(T[:, 0] / T[:, 2] - T[:, 1] / T[:, 3])), nb
_s = np.array([np.sum(a) for a in (_w, _w * _f, _w * _f * _f, _w * _dd, _w * _dd * _f)]); _, DG = _solve(_s)
DG_STAT = float(np.sqrt(_s[0] / (_s[0] * _s[2] - _s[1] ** 2)))     # counting only (formal LS error)
DG_ERR, _, _NB = _boot(_PSF, 4000)
_M3 = pd.read_pickle(REPO + '/paper_figures/v3/prl/fig3d_marginals.pkl')
assert abs(DG - _M3['dg']) < 1e-12 and abs(DG_ERR - _M3['dg_err']) < 1e-12 and _NB == 36, 'not the headline fit'
PB = pd.read_pickle(OD + 'psf_block_map_full_v1.pkl'); TB = PB['table']; SC = PB['block_scan']
assert abs(float(PB['psf_mm']) - _PSF) < 1e-9
BMM = np.sort(SC.block_mm.unique()); SLR = SC[SC.quantity == 'left - right'].sort_values('block_mm'); STB = SC[SC.quantity == 'top - bottom'].sort_values('block_mm')
_scan = [_boot(b, 2000) for b in BMM]
assert np.allclose([1e5 * s for _, s, _ in _scan], SLR.err_1e5, rtol=0, atol=1e-9) and [n for _, _, n in _scan] == list(SLR.n_blocks), 'blocks / draws differ from the saved split scan'
QL = ['Au − bare', 'top − bottom']
dump('prd_29_uncertainty_budget', 'a_block_scan', quantities=QL, block_mm=BMM,
     err={'Au − bare': np.array([1e5 * f_ for f_, _, _ in _scan]), 'top − bottom': STB.err_1e5.to_numpy()},
     n_blocks={'Au − bare': np.array([n for _, _, n in _scan]), 'top − bottom': STB.n_blocks.to_numpy()},
     stat={'Au − bare': 1e5 * DG_STAT, 'top − bottom': float(TB.loc['top - bottom', 'stat_1e5'])}, psf_mm=float(PB['psf_mm']), ev_per_delta=float(PB['ev_per_delta']),
     note='1e-5 of delta; block bootstrap (2000 draws, seed 5) against the block size, blocks with edges at x, y = 0; 30 mm square; '
          'Au − bare = the signal fit (headline), top − bottom = the split; stat = counting only')
dump('prd_29_uncertainty_budget', 'b_values', quantities=QL,
     value=np.array([1e5 * DG, float(TB.loc['top - bottom', 'value_1e5'])]), stat=np.array([1e5 * DG_STAT, float(TB.loc['top - bottom', 'stat_1e5'])]),
     total=np.array([1e5 * DG_ERR, float(TB.loc['top - bottom', 'err_1e5'])]),
     structure=np.array([1e5 * np.sqrt(DG_ERR ** 2 - DG_STAT ** 2), float(TB.loc['top - bottom', 'structure_1e5'])]), n_blocks=np.array([_NB, int(TB.loc['top - bottom', 'n_blocks'])]),
     psf_mm=float(PB['psf_mm']), ev_per_delta=float(PB['ev_per_delta']),
     note='1e-5 of delta; total = block bootstrap in PSF blocks (4000 draws, seed 5), includes counting; Au − bare = the headline signal fit (sign Au − bare)')
