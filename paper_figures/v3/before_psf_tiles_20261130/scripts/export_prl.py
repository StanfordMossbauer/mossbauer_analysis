"""Export the plotted data of PRL Figs. 1-3 to figure_data/ (only what the panels draw). Reads the v2 chain products."""
import sys, numpy as np, pandas as pd
REPO = '/home/analysis/mossbauer_analysis'; sys.path[:0] = [REPO, REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
from figkit import dump
OD = REPO + '/processed_data/complete_analysis_v3/'
import pandas as _pd; W_LINE = float(_pd.read_pickle('/home/analysis/mossbauer_analysis/processed_data/complete_analysis_v3/final_delta_square_v1.pkl')['linewidth_mm_s'])   # v3 line width (mm/s)
EV_PER_DELTA = W_LINE / 299792458000.0 * 14400.0                       # eV per unit of delta, from the v3 line width

# ---------------- Fig. 1c: drive velocity and exposures (analytic) ----------------
dump('prl_fig1', 'd_timing', period_ms=5.0, exposure_ms=1.6, v0_mm_s=0.158, note='v(t) = v0 cos(2 pi t / T); fw at t = kT, bw at t = kT + T/2')

# ---------------- Fig. 2a: one pixel of the fine scan with the 03c model ----------------
import chain as CH
from joint_pixel_fit import load_inputs, Model, predict
R = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl'); PX, p = R['pixels'], dict(R['shared']['value'])
left = CH.LEFT[PX.pixel_x, PX.pixel_y]; ok = ~PX.at_limit.to_numpy() & (PX.s > 0) & (np.hypot(PX.x_mm, PX.y_mm) < 8) & (np.abs(PX.chi2_dof - 1) < 0.05)
i = PX[left & ok].s.idxmax()
fy, fx = int(PX.pixel_x[i]), int(PX.pixel_y[i])
I = load_inputs(slice(fy, fy + 1), slice(fx, fx + 1)); M = Model(I)
s, tau, k = PX.s.to_numpy()[[i]], PX.tau.to_numpy()[[i]], PX.k.to_numpy()[[i]]
mod = predict(M, p, s, s * p['dilution'], tau, k, slice(0, 1))[0]
vt = np.concatenate([M.true_velocity(I['v_drive'], p), M.true_velocity(-I['v_drive'], p)]) * PX.g[i] * k[0]
keep = I['keep']; o = np.argsort(vt); o = o[keep[o]]; norm = np.max(mod[keep])
dump('prl_fig2', 'a_pixel_spectrum', v_mm_s=vt[o], rate=I['rate'][0][o] / norm, err=np.sqrt(I['var'][0][o]) / norm, model=mod[o] / norm,
     residual_sigma=((I['rate'][0] - mod) / np.sqrt(I['var'][0]))[o], chi2_dof=float(PX.chi2_dof[i]), nu=int(keep.sum() - 3),
     pixel_mm=(float(PX.x_mm[i]), float(PX.y_mm[i])), g=float(PX.g[i]), note='fine scan 2026-09-09/11, fw at +V and bw at -V; counts normalised to the model maximum')

# ---------------- Fig. 2b, c: Au and Fe thickness on the camera ----------------
GR = np.load(OD + '04_gold_ratio_per_pixel.npz'); X, Y = GR['X'], GR['Y']
SEC = np.sqrt((X - float(GR['x_s'])) ** 2 + (Y - float(GR['y_s'])) ** 2 + float(GR['d_sd']) ** 2) / float(GR['d_sd'])
AU = np.where(GR['valid'] & (np.abs(X) < 16.5) & (np.abs(Y) < 16.5),
              -np.log(GR['ratio_nogold']) / SEC * float(GR['t_gold_nominal_nm']) / float(GR['mu_gold_nominal']), np.nan).astype(np.float32)
dump('prl_fig2', 'b_au_camera', image_nm=AU, extent_mm=(X[0, 0] - 0.05, X[0, -1] + 0.05, Y[-1, 0] + 0.05, Y[0, 0] - 0.05),
     note='apparent Au thickness = -ln(data / model without Au) / (mu_200 sec theta) x 200 nm; outer 1 mm masked; y downward')
ok3 = ~PX.at_limit.to_numpy() & (PX.s > 0) & np.isfinite(PX.thickness_nm)
g4 = 0.4; n4 = int(round(38.4 / g4)); gx = np.floor((PX.x_mm[ok3] + 19.2) / g4).astype(int); gy = np.floor((PX.y_mm[ok3] + 19.2) / g4).astype(int)
SUM = np.zeros((n4, n4)); CNT = np.zeros((n4, n4)); np.add.at(SUM, (gy, gx), PX.thickness_nm[ok3]); np.add.at(CNT, (gy, gx), 1)
dump('prl_fig2', 'c_fe_camera', image_nm=np.where(CNT >= 8, SUM / np.where(CNT > 0, CNT, 1), np.nan).astype(np.float32), extent_mm=(-19.2, 19.2, 19.2, -19.2),
     note='Fe thickness 605 nm x tau of step 03c, 4 x 4 pixel means')

# ---------------- Fig. 3: delta per pixel and the gold-edge angle scan ----------------
FD = pd.read_pickle(OD + 'final_delta_square_v1.pkl'); G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
iy, ix = PX.pixel_x.values.astype(int), PX.pixel_y.values.astype(int)
d, e, okd = FD['delta'][iy, ix].astype(float), FD['err'][iy, ix].astype(float), FD['ok'][iy, ix]
m = okd & np.isfinite(d) & np.isfinite(e) & (e > 0); x, y, d, w = PX.x_mm.values[m], PX.y_mm.values[m], d[m], 1 / e[m] ** 2
MEAN = np.sum(w * d) / np.sum(w)
IMG = np.full((384, 384), np.nan, np.float32); IMG[np.floor((y + 19.2) / 0.1).astype(int), np.floor((x + 19.2) / 0.1).astype(int)] = 100 * (d / MEAN - 1)
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
dump('prl_fig3', 'a_delta_map', image_pct=IMG, extent_mm=(-19.2, 19.2, 19.2, -19.2), mean_delta=float(MEAN), edge_x0_mm=X0, edge_y0_mm=Y0, edge_tilt_deg=PHI, note='30 mm square only (final_delta_square_v1.pkl); % from the square mean')
RS = pd.read_pickle(REPO + '/paper_figures/v3/prl/fig3_angle_scan.pkl')           # written by prl_fig3.py (2000-draw block bootstrap)
dump('prl_fig3', 'b_angle_scan', theta_deg=RS.theta.values, diff=RS['diff'].values, stat=RS.stat.values, p025=RS.p025.values, p16=RS.p16.values,
     p84=RS.p84.values, p975=RS.p975.values, ev_per_delta=EV_PER_DELTA, note='D(theta) = mean delta half A - half B, line through the gold edge; bands: counting, 68/95 % block bootstrap (3.2 mm)')
