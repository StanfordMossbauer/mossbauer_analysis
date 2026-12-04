"""Export the plotted data of PRD Figs. 1-6 (chain steps 01, 01a, 01b, 02, 04) to figure_data/ (only what the panels draw).
Computation as in prd_01 ... prd_06 (the reference scripts); reads the v2 chain products, the whole-period main histogram and the nightly scan h5."""
import sys, json, pickle, numpy as np, pandas as pd, h5py
from scipy.special import erfc
REPO = '/home/analysis/mossbauer_analysis'; sys.path[:0] = [REPO, REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
from figkit import dump
import chain as CH
from utility.spatial_utils import convert_image as phys
OD = REPO + '/processed_data/complete_analysis_v3/'
EXT = (-19.2, 19.2, 17.6, -17.6)                    # physical layout, 0.1 mm, y downward
f32 = lambda a: np.asarray(a, np.float32)
SQ = 15.0

def chi2nu(y, m, e, npar):
    ok = np.isfinite(y) & np.isfinite(m) & np.isfinite(e) & (e > 0)
    return float(np.sum(((y[ok] - m[ok]) / e[ok]) ** 2) / (ok.sum() - npar)), int(ok.sum() - npar)

# ================= prd_01: energy windows =================
F1 = 'prd_01_energy_windows'
W = pd.read_pickle(OD + '01_energy_windows.pkl')['pixels']; g = lambda c: W[c].to_numpy(float).reshape(176, 768)
U = W.usable.to_numpy(bool).reshape(176, 768); MU, SG, LO, HI = g('mu'), g('sigma'), g('window_lo_adu'), g('window_hi_adu')
T = pd.read_pickle(CH.ON_OFF_FIT)['pixels']; t = lambda c: T[c].to_numpy(float).reshape(176, 768)
d2 = np.where(U, (g('x_mm') + 6) ** 2 + (g('y_mm') + 4) ** 2, np.inf); iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
mu, sg, lo, hi = MU[iy, ix], SG[iy, ix], LO[iy, ix], HI[iy, ix]
mh = pickle.load(open(CH.MAIN_V3, 'rb')); E = np.asarray(mh['bin_centers'], float)[:250]
PU = pd.read_pickle(OD + '01b_pileup.pkl'); A_MAIN = PU['activity_main_mci']
main = sum(mh['counts'][k][iy, ix, :250].astype(float) / float(mh['nframes'][k]) for k in ('fw', 'bw')) / 2 / (CH.EXPOSURE_MS * A_MAIN); del mh
b = pd.read_pickle(str(CH.NIGHTLY_SCAN).replace('.h5', '_blocks.pkl')); b['frames'] = b.nframes_fw + b.nframes_bw; b['act'] = CH.activity_at(0.5 * (b.keep_start + b.keep_end))
ACT = b.groupby('velocity_index').apply(lambda d: np.average(d['act'], weights=d['frames']), include_groups=False).reindex(range(12)).to_numpy()
with h5py.File(CH.NIGHTLY_SCAN, 'r') as f:
    nf = f['nframes'][:].astype(float); sp = f['spectra'][iy, ix, :, :, :250].astype(float).sum(0)
expo = lambda k: (nf[0, k] + nf[1, k]) * CH.EXPOSURE_MS * ACT[k]
on = sp[0] / expo(0); off = sum(sp[k] for k in (5, 6, 7, 8)) / sum(expo(k) for k in (5, 6, 7, 8))
dd = np.hypot(np.sqrt(sp[0]) / expo(0), np.sqrt(sum(sp[k] for k in (5, 6, 7, 8))) / sum(expo(k) for k in (5, 6, 7, 8)))
model = t('diff_fit_amplitude')[iy, ix] * np.exp(-(E - mu) ** 2 / (2 * sg ** 2)) + t('diff_fit_shelf')[iy, ix] * 0.5 * erfc((E - mu) / (np.sqrt(2) * sg))
m = (E > 120) & (E < 360) & (dd > 0); c2, nu = chi2nu((off - on)[m], model[m], dd[m], 4)
px = dict(pixel=(int(iy), int(ix)), pixel_mm=(float(g('x_mm')[iy, ix]), float(g('y_mm')[iy, ix])))
dump(F1, 'a_main_spectrum', E_adu=E, rate=main, lo=lo, hi=hi, height_lo=float(np.interp(lo, E, main)), k_hi=(hi - mu) / sg, **px,
     note='whole-period main data (fw+bw)/2 per frame, counts/(pixel mCi ms) per 2 ADU; window mu - 3 sigma ... balanced upper edge')
dump(F1, 'b_on_off', E_adu=E, diff=off - on, err=dd, model=model, mu=mu, sigma=sg, lo=lo, hi=hi, chi2_dof=c2, nu=nu, **px,
     note='nightly OFF (6.1-9.8 V) - ON (0.001 V), Gaussian + step fit of step 01 (chi2 over 120-360 ADU, 4 parameters)')
for key, img, lim, lab in (('c_mu_map', MU, (200, 270), r'$\mu$ (ADU)'), ('d_sigma_map', SG, (12, 22), r'$\sigma$ (ADU)'), ('e_width_map', HI - LO, (45, 90), 'window width (ADU)')):
    dump(F1, key, image=f32(phys(np.where(U, img, np.nan))), extent_mm=EXT, lim=lim, label=lab, median=float(np.nanmedian(img[U])))

# ================= prd_02: fw/bw offset and width =================
F2 = 'prd_02_fwbw_shape'
S = pd.read_pickle(OD + '01a_fw_bw_shape.pkl'); M2 = S['products']['main']; ok = S['tile_ok']
big = lambda tt: f32(phys(np.kron(np.where(ok, tt, np.nan), np.ones((8, 8)))))
QA = S['quadrants'][S['quadrants'].quadrant == 'all'].set_index('product'); chi = M2['chi2_tile'][ok]
note2 = dict(chi2_tile_median=float(np.median(chi)), chi2_without_shape=float(QA.loc['main', 'chi2_dof_without_shape']))
dump(F2, 'a_eps_map', image=1e3 * big(M2['eps_tile']), extent_mm=EXT, lim=(-40, 40), label=r'$\epsilon$ (mADU)', **note2,
     note='fw - bw = k T + q rho + eps (-rho\') + (w/2) rho\'\' per 8x8 tile, main data, 100-400 ADU')
dump(F2, 'b_w_map', image=big(M2['w_tile']), extent_mm=EXT, lim=(-0.12, 0.12), label=r'$w$ (ADU$^2$)', **note2)
names = ['month:2026%02d' % mm for mm in range(4, 10)] + ['nightly', 'big_scan']
for key, col, err, lab in (('c_eps_by_product', 'eps_mADU', 'eps_err_mADU', r'$\epsilon$ (mADU)'), ('d_w_by_product', 'w', 'w_err', r'$w$ (ADU$^2$)')):
    dump(F2, key, labels=['Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'night', 'fine'], value=QA.loc[names, col].values, err=QA.loc[names, err].values,
         whole=float(QA.loc['main', col]), ylabel=lab, note='detector means by month (main data) and for the nightly / fine scans')

# ================= prd_03: pile-up =================
F3 = 'prd_03_pileup'
N3 = PU['pixels'].n3_per_mci.to_numpy(float).reshape(176, 768)
Q = np.clip(np.digitize(N3, np.quantile(N3[U], np.linspace(0, 1, 6))) - 1, 0, 4)
XB = np.arange(0, 3.0001, 0.01); NBX = XB.size - 1; XC = 0.5 * (XB[1:] + XB[:-1]); EA = np.arange(1500) * 2.0 + 1.0
STACK = np.zeros((5, NBX))
with h5py.File(CH.NIGHTLY_SCAN, 'r') as f:
    spd = f['spectra']
    for x0 in range(0, 768, 64):
        xs = slice(x0, x0 + 64)
        rate = lambda k: (lambda s: (s[:, :, 0] / nf[0, k] + s[:, :, 1] / nf[1, k]) / 2 / (CH.EXPOSURE_MS * ACT[k]))(spd[:, xs, :, k, :].astype(float))
        D = sum(rate(k) for k in (5, 6, 7, 8)) / 4 - rate(0)
        u = U[:, xs]; xb = np.digitize(EA[None, None] / MU[:, xs, None], XB) - 1; okb = u[..., None] & (xb >= 0) & (xb < NBX)
        STACK += np.bincount((Q[:, xs, None] * NBX + xb)[okb], D[okb], 5 * NBX).reshape(5, NBX)
line = lambda s: s[(XC > 0.8) & (XC < 1.2)].sum()
dump(F3, 'a_off_on_stack', x=XC, stack=STACK.sum(0) / U.sum(), note='nightly OFF - ON summed over usable pixels on E/mu, per pixel, counts/(pixel mCi ms) per 0.01 in E/mu')
dump(F3, 'b_sum_peak_quintiles', x=XC, stacks_over_line=np.array([STACK[q] / line(STACK[q]) for q in range(5)]), note='per n3 quintile, normalised to the line (0.8-1.2 mu)')
SP = PU['sum_peak'].drop(index='all'); pq = PU['sum_peak_line']; c2, nu = chi2nu(SP.sum_peak_pct.values, np.polyval(pq, SP.activity_mCi.values), SP.sum_peak_err.values, 2)
dump(F3, 'c_sum_peak_activity', activity=SP.activity_mCi.values, pct=SP.sum_peak_pct.values, err=SP.sum_peak_err.values, line=pq, chi2_dof=c2, nu=nu)
DA, DB = PU['deciles_a'], PU['deciles_b']; CA, CB = PU['coefficients']['loss_a'], PU['coefficients']['slope_b']
ca, nua = chi2nu(DA.loss_a.values, CA[0] + CA[1] * DA.n3.values, DA.loss_a_err.values, 2)
cb, nub = chi2nu(DB.slope_b.values, CB[0] + CB[1] * DB.n3.values, DB.slope_b_err.values, 0)
dump(F3, 'd_loss_vs_n3', n3_a=DA.n3.values, loss_a=DA.loss_a.values, loss_a_err=DA.loss_a_err.values, n3_b=DB.n3.values, slope_b=DB.slope_b.values,
     slope_b_err=DB.slope_b_err.values, coef_a=CA, coef_b=CB, chi2_a=ca, nu_a=nua, chi2_b=cb, nu_b=nub,
     note='(a) 14 keV loss per mCi (nightly scans), (b) fall of fw - bw per mCi (monthly main data); lines = step 01b coefficients ((b) fitted on 16x16 tiles)')

# ================= prd_04 / prd_05: geometry fits =================
def geometry_panels(F, X, Y, V, dat, mod, res, src, lim, annot, edge=None, edge_x0=None):
    for key, img, vv, cm, lab in (('a_data_map', dat, lim, 'viridis', 'data / median'), ('b_model_map', mod, lim, 'viridis', 'model / median'),
                                  ('c_residual_map', 100 * (res - 1), (-3, 3), 'RdBu_r', 'data/model $-$ 1 (%)')):
        dump(F, key, image=f32(img), extent_mm=EXT, lim=vv, cmap=cm, label=lab, src=src, square_mm=SQ,
             edge=None if edge is None else (f32(edge[0]), f32(edge[1])))
    for key, axis, coord, xl in (('d_column_marginal', 0, X[0], 'x (mm)'), ('e_row_marginal', 1, Y[:, 0], 'y (mm)')):
        Mk = V & np.isfinite(mod) & (np.abs(Y if axis == 0 else X) < SQ)
        dd_, mm_, rr_ = (np.where(Mk, a, np.nan) for a in (dat, mod, res))
        with np.errstate(all='ignore'):
            qd = np.nanpercentile(dd_, (10, 50, 90), axis=axis); qm = np.nanmedian(mm_, axis=axis); qr = np.nanmedian(rr_, axis=axis)
        dump(F, key, coord=coord, data_p10=qd[0], data_med=qd[1], data_p90=qd[2], model_med=qm, res_pct=100 * (qr - 1), xlabel=xl, square_mm=SQ,
             edge_x0=edge_x0 if axis == 0 else None, note='median over |%s| < 15 mm' % ('y' if axis == 0 else 'x'))
    r0 = np.hypot(X - src[0], Y - src[1]); curves = {}
    for side, lb in ((X < -1, 'bare (x < -1 mm)'), (X > 1, 'Au side (x > 1 mm)')):
        mm_ = V & side & np.isfinite(res); rb = np.round(r0[mm_] / 0.5) * 0.5; ur = np.unique(rb)
        curves[lb] = (ur, np.array([100 * (np.nanmedian(res[mm_][rb == u]) - 1) for u in ur]))
    dump(F, 'f_residual_radius', curves=curves, annot=annot, square_mm=SQ, note='median of data/model - 1 in 0.5 mm rings around the source foot')

G2 = pd.read_pickle(OD + '02_geometry_122keV.pkl'); X, Y, V2 = G2['x_physical_mm'], G2['y_physical_mm'], G2['valid_physical']
D122, EFF = G2['counts_122_physical'], G2['efficiency_122_physical']; MOD = D122 / EFF
med = np.nanmedian(D122[V2 & (np.abs(X) < SQ) & (np.abs(Y) < SQ)]); dat = np.where(V2, D122, np.nan) / med; mod = np.where(V2, MOD, np.nan) / med
p, e, fit = G2['fit']['p'], G2['fit']['err'], G2['fit']
geometry_panels('prd_04_geometry_122keV', X, Y, V2, dat, mod, dat / mod, (float(p['x_s']), float(p['y_s'])), (0.65, 1.2),
                dict(d_sd=float(p['d_sd']), d_sd_err=float(e['d_sd']), x_s=float(p['x_s']), y_s=float(p['y_s']), chi2_dof=float(fit['chi2_dof']), rms_pct=float(fit['rms_pct']),
                     median_counts=float(med)))

cells = [''.join(c['source']) for c in json.load(open(REPO + '/complete_analysis_v3/04_geometry_14keV.ipynb'))['cells'] if c['cell_type'] == 'code']
ns = {}
exec(cells[0], ns); exec('\n'.join(l for l in cells[1].splitlines() if 'figure_saver' not in l), ns); exec(cells[2], ns); exec(cells[3].split('t0 = time.time()')[0], ns)
G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl'); F4 = G4['fit_14keV']; q, e4 = F4['p'], F4['err']
pv = [float(q[n]) for n in ['A', 'x_e', 'phi_e', 'd_sa', 'gold_abs', 'g1', 'g2', 'n']]
V4, D14, GEO = ns['VALID'], ns['D14'], ns['GEO']; assert np.allclose(ns['X'], X)
MOD14 = np.full(V4.shape, np.nan); MOD14[V4] = ns['model14'](pv, V4)
med = np.nanmedian(D14[V4 & (np.abs(X) < SQ) & (np.abs(Y) < SQ)]); dat = np.where(V4, D14, np.nan) / med; mod = MOD14 / med
src = (float(GEO['x_s']), float(GEO['y_s'])); kk = GEO['d_sd'] / q['d_sa']
cy = np.linspace(-30, 30, 50); cx = q['x_e'] + cy * np.tan(np.deg2rad(q['phi_e'])); edge = (src[0] + (cx - src[0]) * kk, src[1] + (cy - src[1]) * kk)
geometry_panels('prd_05_geometry_14keV', X, Y, V4, dat, mod, dat / mod, src, (0.4, 1.3),
                dict(x_e=float(q['x_e']), x_e_err=float(e4['x_e']), phi_e=float(q['phi_e']), d_sa=float(q['d_sa']), d_sa_err=float(e4['d_sa']),
                     gold_abs=float(q['gold_abs']), chi2_dof=float(F4['chi2_dof']), rms_pct=float(F4['rms_pct']), median_s=float(med),
                     edge_on_detector_mm=float(G4['gold_edge_on_detector_mm'])),
                edge=edge, edge_x0=float(np.interp(0, edge[1], edge[0])))

# ================= prd_06: Au step (whole detector, as the current prd_06_gold_ratio.py) =================
F6 = 'prd_06_gold_ratio'
Z = np.load(OD + '04_gold_ratio_per_pixel.npz'); X, Y, V, RN, RF = Z['X'], Z['Y'], Z['valid'], Z['ratio_nogold'], Z['ratio_full']; GM = RN / RF
k = float(Z['d_sd'] / Z['d_sa']); xs, ys, phi, xe = float(Z['x_s']), float(Z['y_s']), float(Z['phi_e']), float(Z['x_e'])
cyg = np.linspace(-40, 40, 400); ex, ey = xs + (xe + cyg * np.tan(np.deg2rad(phi)) - xs) * k, ys + (cyg - ys) * k
xline = lambda yy: np.interp(yy, ey, ex); Ud = (X - xline(Y)) * np.cos(np.deg2rad(phi))
R = RN / np.nanmedian(RN[V & (Ud < -3) & (np.abs(Ud) < 6) & (np.abs(Y) < 15)])
dump(F6, 'a_ratio_map', image=f32(np.where(V, R, np.nan)), extent_mm=EXT, lim=(0.88, 1.04), edge=(f32(ex), f32(ey)), src=(xs, ys),
     note='14 keV data / step-04 model without Au, normalised to the bare side next to the edge')
edges = np.arange(-6, 6.0001, 0.1); uc = 0.5 * (edges[1:] + edges[:-1])
m = V & (np.abs(Y) > 0.5) & (np.abs(Y) < 15) & np.isfinite(R) & (np.abs(Ud) < 6); bi = np.digitize(Ud[m], edges) - 1
n = np.bincount(bi, minlength=uc.size)[:uc.size].astype(float)
s1 = np.bincount(bi, R[m], uc.size)[:uc.size]; s2 = np.bincount(bi, R[m] ** 2, uc.size)[:uc.size]; gg = np.bincount(bi, GM[m], uc.size)[:uc.size]
mu6 = s1 / np.maximum(n, 1); er6 = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mu6 ** 2, 0) / np.maximum(n - 1, 1)); gm6 = gg / np.maximum(n, 1)
ok6 = n > 20; nb = np.nanmean(mu6[ok6 & (uc < -3)]); mu6, er6 = mu6 / nb, er6 / nb
c2, nu = chi2nu(mu6[ok6], gm6[ok6], er6[ok6], 0)
dump(F6, 'b_edge_profile', u_mm=uc[ok6], ratio=mu6[ok6], err=er6[ok6], model=gm6[ok6], chi2_dof=c2, nu=nu, gold_abs=float(Z['gold_abs']),
     seam_u_mm=sorted([(0 - xline(yy)) * np.cos(np.deg2rad(phi)) for yy in (-15, 15)]),
     note='|y| < 15 mm, 0.1 mm bins (mean +/- error of the mean), normalised to -6 < u < -3 mm; line = model Au factor')
