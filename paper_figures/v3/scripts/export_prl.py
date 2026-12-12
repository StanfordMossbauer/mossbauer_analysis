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
# the brightest bare-side pixel within 8 mm of the centre whose chi2/nu is the detector's median to +/- 0.005, a typical
# fit (user 2026-12-10: not one that prints 1.00; |chi2/nu - 1| < 0.05 picked 1.0027, pixel 24/544 at (-3.4, -1.6) mm)
good = ~PX.at_limit.to_numpy() & (PX.s > 0); CHI2_MED = float(PX.chi2_dof[good].median())
left = CH.LEFT[PX.pixel_x, PX.pixel_y]; ok = good & (np.hypot(PX.x_mm, PX.y_mm) < 8) & (np.abs(PX.chi2_dof - CHI2_MED) < 0.005)
i = PX[left & ok].s.idxmax()
print(f'Fig. 2a pixel {PX.pixel_x[i]}/{PX.pixel_y[i]} at ({PX.x_mm[i]:.2f}, {PX.y_mm[i]:.2f}) mm: chi2/nu {PX.chi2_dof[i]:.4f} (median {CHI2_MED:.4f})')
fy, fx = int(PX.pixel_x[i]), int(PX.pixel_y[i])
I = load_inputs(slice(fy, fy + 1), slice(fx, fx + 1)); M = Model(I)
s, tau, k = PX.s.to_numpy()[[i]], PX.tau.to_numpy()[[i]], PX.k.to_numpy()[[i]]
mod = predict(M, p, s, s * p['dilution'], tau, k, slice(0, 1))[0]
vt = np.concatenate([M.true_velocity(I['v_drive'], p), M.true_velocity(-I['v_drive'], p)]) * PX.g[i] * k[0]
# PAPER CONVENTION (user 2026-12-12): positive velocity = source moving TOWARD the absorber, the usual one. The analysis axis
# is the opposite: its +V (the exposure the chain calls fw) moves the source away (sign fixed by the slow piezo: positive
# current moves the source toward the absorber and D/W = -0.77e-5). So the paper axis is -vt, and the paper's fw (toward)
# is the analysis's bw; in the analysis fw is only a name.
vp = -vt
keep = I['keep']; o = np.argsort(vp); o = o[keep[o]]; norm = np.max(mod[keep])
# main data (2026-12-03): velocities this pixel sees during the fw / bw exposures, on the same axis as the scan points:
# g k true_velocity(+-V1) cos(w + phi), w over the 1.6 ms exposure (step 05: V1 and phi of the operating point, 1.8 V)
M05 = pd.read_pickle(OD + '05_line_position.pkl')['meta']; V1, PHI1 = float(M05['v1_lockin_mms']), float(M05['phase_rad'])
v1t = M.true_velocity(np.array([V1, -V1]), p) * PX.g[i] * k[0]; cw = np.cos(I['w_phase'] + PHI1)
band_an = {'fw': v1t[0] * cw, 'bw': v1t[1] * cw}                                       # analysis axis and names
band = {'fw': tuple(sorted(float(x) for x in (-band_an['bw'].min(), -band_an['bw'].max()))),  # paper fw = analysis bw, on -v
        'bw': tuple(sorted(float(x) for x in (-band_an['fw'].min(), -band_an['fw'].max())))}
dump('prl_fig2', 'a_pixel_spectrum', v_mm_s=vp[o], rate=I['rate'][0][o] / norm, err=np.sqrt(I['var'][0][o]) / norm, model=mod[o] / norm,
     residual_sigma=((I['rate'][0] - mod) / np.sqrt(I['var'][0]))[o], chi2_dof=float(PX.chi2_dof[i]), nu=int(keep.sum() - 3),
     pixel_mm=(float(PX.x_mm[i]), float(PX.y_mm[i])), g=float(PX.g[i]), main_band_mm_s=band, main_v1_lockin_mm_s=V1, main_phase_rad=PHI1,
     note='fine scan 2026-09-09/11; PAPER convention: v > 0 = source toward the absorber (= -analysis axis), fw = the exposure toward the absorber (the analysis bw); counts normalised to the model maximum; main_band_mm_s = velocity seen by this pixel during the main-data fw / bw exposures, paper names')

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

# ---------------- Fig. 3 (2026-12-03): PSF tiles and the marginal across the gold edge with the signal fit (prl_fig3_rotated.py) ----------------
# prl_fig3 = detector frame, the headline's tiles (the letter's figure); prl_fig3_rotated = the same in the gold-edge frame (case B, kept)
for fig_, tag_ in (('prl_fig3', 'd'), ('prl_fig3_rotated', 'r')):
    T = pd.read_pickle(REPO + f'/paper_figures/v3/prl/fig3{tag_}_tiles.pkl')
    dump(fig_, 'a_delta_map', polygons=T.polygon.tolist(), frac=T.frac.values, err_frac=T.err_frac.values, side=T.side.values, n_pixels=T.n_pixels.values,
         **{k: T.attrs[k] for k in ('frame', 'edge_line', 'u_edge', 'phi_e', 'psf_mm', 'mean_delta', 'mean_frac')},
         note='30 mm square, PSF blocks with edges at 0, a block crossed by the gold edge drawn as its two parts; frac = (Delta E - mean)/E; frame detector (x, y) or rotated (u, v)')
    dump(fig_, 'b_marginal', **pd.read_pickle(REPO + f'/paper_figures/v3/prl/fig3{tag_}_marginals.pkl'),
         note='weighted mean of delta per block column across the edge (the crossed column split by side), (Delta E - mean)/E in 1e-17, counting errors; '
              'signal fit c + Dg F (F = covered gold fraction), Dg and band from the PSF-block bootstrap')

# ---------------- Fig. 3 before 2026-12-03: axis-aligned tiles and the angle scan (prl_fig3.py, headline blocks); dumped under other names ----------------
T = pd.read_pickle(REPO + '/paper_figures/v3/prl/fig3_tiles.pkl')               # PSF tiles, split along the gold edge
dump('prl_fig3', 'a_delta_map_axis_aligned', polygons=T.polygon.tolist(), pct=T.pct.values, err_pct=T.err_pct.values, frac=T.frac.values, err_frac=T.err_frac.values,
     mean_frac=T.attrs['mean_frac'], side=T.side.values,
     n_pixels=T.n_pixels.values, edge_a_mm=T.attrs['edge_a_mm'], edge_b=T.attrs['edge_b'], psf_mm=T.attrs['psf_mm'],
     mean_delta=T.attrs['mean_delta'], note='30 mm square, blocks of the PSF (edges at 0), a block crossed by the gold edge drawn as its two parts; frac = (Delta E - mean)/E, pct = % of the square mean')
RS = pd.read_pickle(REPO + '/paper_figures/v3/prl/fig3_angle_scan.pkl')           # 4000-draw PSF-block bootstrap, as the headline
dump('prl_fig3', 'b_angle_scan', theta_deg=RS.theta.values, diff=RS['diff'].values, err=RS['err'].values, stat=RS.stat.values,
     ev_per_delta=EV_PER_DELTA, frac_per_delta=RS.attrs['frac_per_delta'], note='D(theta) = mean delta half A - half B, line through the gold edge rotated by theta; err = std of the PSF-block bootstrap (the headline error at theta = 0)')
