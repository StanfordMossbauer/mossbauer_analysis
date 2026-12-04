"""Export the plotted data of PRD Figs. 10-17 (group b: fine-scan model fits, 03c maps, nightly depth, velocity axis, model
ingredients, drive tilt) to figure_data/ (only what the panels draw). Same computation as prd_10 ... prd_17_*.py. ~4 min
(step 05 is run in-process for Fig. 14). Run: python export_prd_b.py [10 11 12 13 14 15 16 17]."""
import sys, numpy as np, pandas as pd
REPO = '/home/analysis/mossbauer_analysis'; sys.path[:0] = [REPO + '/paper_figures/v3/scripts', REPO, REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
from figkit import dump
from prd_10_common import load_group, nearest_units, pick, fit_units, R03C, P03C, CH, load_inputs, Model
from joint_pixel_fit import predict
OD = REPO + '/processed_data/complete_analysis_v3/'
WANT = set(sys.argv[1:]) or {'10', '11', '12', '13', '14', '15', '16', '17'}
f32 = lambda a: np.asarray(a, np.float32)


def phys(a):
    from utility.spatial_utils import convert_image
    return f32(convert_image(np.asarray(a, float)))


def unit_dump(fig, key, J, F, n, axis='drive', **extra):
    """One fit unit: points sorted on the velocity axis, normalised to the model maximum; residual in % and in sigma."""
    keep = F['keep']; v = F['vt'] * (F['g'][n] if axis == 'seen' else 1.0); o = np.argsort(v); o = o[keep[o]]
    flat = F['model'][n][keep].max(); y, e, m = J['rate'][n] / flat, np.sqrt(J['var'][n]) / flat, F['model'][n] / flat
    dump(fig, key, v_mm_s=f32(v[o]), rate=f32(y[o]), err=f32(e[o]), model=f32(m[o]), residual_pct=f32(100 * (y - m)[o]), residual_sigma=f32(((y - m) / e)[o]),
         chi2_dof=float(F['chi2_dof'][n]), nu=int(F['nu']), g=float(F['g'][n]), fe_nm=float(F['tau'][n] * 605), x_mm=float(J['xc'][n] * 1e3), y_mm=float(J['yc'][n] * 1e3),
         npix=int(J['npix'][n]), err_per_point_pct=float(100 * np.median(e[keep])), velocity_axis=axis,
         note='fine scan 2026-09-09/11 (fw at +V, bw at -V); 03c shared parameters held, s and Fe thickness fitted per unit (k = 1); normalised to the model maximum', **extra)


# ---------------- Fig. 10: nine 8x8 tiles ----------------
if '10' in WANT:
    I = load_group(8); XS = (-12, 0, 12); sel = nearest_units(I, [(x, y) for y in XS for x in XS]); J = pick(I, sel); F = fit_units(J)
    for n in range(9):
        unit_dump('prd_10_tile_fits_grid', f'{"abcdefghi"[n]}_tile_r{n // 3}c{n % 3}', J, F, n, row=n // 3, col=n % 3)

# ---------------- Fig. 11: one place at 1, 4x4, 8x8, 16x16 ----------------
if '11' in WANT:
    I16 = load_group(16); ok = I16['npix'] == 256
    i16 = np.where(ok, np.hypot(I16['xc'] * 1e3 + 6, I16['yc'] * 1e3 + 6), np.inf).argmin(); a_, b_ = int(I16['iy'][i16]), int(I16['ix'][i16])
    want = {1: (16 * a_ + 8, 16 * b_ + 8), 4: (4 * a_ + 2, 4 * b_ + 2), 8: (2 * a_ + 1, 2 * b_ + 1), 16: (a_, b_)}
    for n, g in enumerate((1, 4, 8, 16)):
        I = I16 if g == 16 else load_group(g)
        j = np.nonzero((I['iy'] == want[g][0]) & (I['ix'] == want[g][1]))[0]; J = pick(I, j); F = fit_units(J)
        unit_dump('prd_11_grouping', f'{"abcd"[n]}_group{g}', J, F, 0, axis='seen', group=g)
        del I

# ---------------- Fig. 12: six 03c pixels + model axes ----------------
if '12' in WANT:
    PX, p = R03C['pixels'], P03C
    left = CH.LEFT[PX.pixel_x, PX.pixel_y]; ok = ~PX.at_limit.to_numpy() & (PX.s > 0); picks = []
    for side, m in (('bare', left & ok), ('Au', ~left & ok)):
        g = PX.g[m]
        for lab, q in (('low', 0.02), ('median', 0.5), ('high', 0.98)):
            picks.append(((g - g.quantile(q)).abs().idxmin(), side, lab))
    idx = np.array([i for i, _, _ in picks])
    I = load_inputs(slice(None), slice(None)); pos = {(a, b): n for n, (a, b) in enumerate(zip(I['iy'], I['ix']))}
    sel = np.array([pos[(PX.pixel_x[i], PX.pixel_y[i])] for i in idx])
    for key in ('iy', 'ix', 'x', 'y', 'xc', 'yc', 'pw', 'bg', 'rate', 'var', 'tau0', 'k0'):
        I[key] = I[key][sel]
    M = Model(I); n = idx.size
    s, tau, k = PX.s.to_numpy()[idx], PX.tau.to_numpy()[idx], PX.k.to_numpy()[idx]; mod = predict(M, p, s, s * p['dilution'], tau, k, slice(0, n))
    vt = np.concatenate([M.true_velocity(I['v_drive'], p), M.true_velocity(-I['v_drive'], p)]); keep = I['keep']; gp = PX.g.to_numpy()[idx]
    curves = []
    for j, (i, side, lab) in enumerate(picks):
        v = vt * gp[j] * k[j]; o = np.argsort(v); o = o[keep[o]]; flat = mod[j][keep].max()
        y, e, m = I['rate'][j] / flat, np.sqrt(I['var'][j]) / flat, mod[j] / flat
        dump('prd_12_pixel_examples', f'a{j + 1}_pixel_{side}_{lab}', v_mm_s=f32(v[o]), rate=f32(y[o]), err=f32(e[o]), model=f32(m[o]), residual_sigma=f32(((y - m) / e)[o]),
             chi2_dof=float(PX.chi2_dof[i]), nu=int(keep.sum() - 3), g=float(gp[j]), fe_nm=float(PX.thickness_nm[i]), x_mm=float(PX.x_mm[i]), y_mm=float(PX.y_mm[i]),
             side=side, which=lab, row=j // 3, col=j % 3, note='step 03c per-pixel fit (saved parameters: s, tau; k = 1), velocity seen = true drive velocity x g')
        T = (mod[j] - I['bg'][j]) / s[j] - p['dilution']; T = T / T[keep].max()
        od = np.argsort(vt); od = od[keep[od]]
        curves.append(dict(side=side, which=lab, g=float(gp[j]), v_drive=f32(vt[od]), v_seen=f32((vt * gp[j] * k[j])[od]), model_drive=f32(T[od]), model_seen=f32(T[od])))
    dump('prd_12_pixel_examples', 'b_models_drive_axis', curves=curves, note='transmission part of the six pixel models (background and dilution removed), normalised to its maximum; on the true drive velocity')
    dump('prd_12_pixel_examples', 'c_models_seen_axis', curves=curves, note='same models on the velocity each pixel sees (g x drive)')
    del I, M

# ---------------- Fig. 13: 03c maps ----------------
if '13' in WANT:
    P = R03C['pixels']
    def img(col):
        a = np.full((CH.NY, CH.NX), np.nan); a[P.pixel_x, P.pixel_y] = P[col]; return phys(a)
    ext = (-19.2, 19.2, 17.6, -17.6)
    dump('prd_13_pixel_maps', 'a_amplitude', image=img('s') * 1e4, extent_mm=ext, median=float(np.median(P.s) * 1e4), rel_err_pct=float(np.median(P.s_err) / np.median(P.s) * 100),
         unit='1e-4 counts/(pixel mCi ms)', lim=(1.5, 5.5))
    dump('prd_13_pixel_maps', 'b_fe_thickness', image=img('thickness_nm'), extent_mm=ext, median=float(np.median(P.thickness_nm)), err_nm=float(np.median(P.tau_err) * 605), lim=(440, 680))
    dump('prd_13_pixel_maps', 'c_chi2', image=img('chi2_dof'), extent_mm=ext, median=float(np.median(P.chi2_dof)), p5_p95=tuple(np.percentile(P.chi2_dof, [5, 95])),
         nu=250, whole_chi2_dof=float(R03C['chi2'] / R03C['ndof']), lim=(0.7, 1.3))
    dump('prd_13_pixel_maps', 'd_velocity_fraction', image=img('g'), extent_mm=ext, gmin=float(P.g.min()), gmax=float(P.g.max()), lim=(0.5, 1.12))

# ---------------- Fig. 14: nightly scan + depth ratio ----------------
if '14' in WANT:
    from v2_common import load05
    from utility.spatial_utils import convert_image
    G = load05(); NY, NX = G['NY'], G['NX']
    Jn = G['delta_for']('joint', pileup=False); S, ok = Jn['S'], Jn['ok']
    cal = dict(G['CALS']['joint']); okp = G['ok_pix']; k_ = G['K_JOINT'].reshape(-1)[okp]
    R = G['rays'](G['PX'][0][okp], G['PX'][1][okp], cal, G['TAU_PIX'].reshape(-1)[okp]); g_ = R['g'] * k_[:, None]
    U = np.arange(-1.5, 1.5 + 0.00025, 0.0005); m = ok.reshape(-1)[okp]; s_ = S.reshape(-1)[okp][m]
    zn = np.load(CH.OUT['model_cache'] / 'nightly_window_counts_v1.npz'); cnt = zn['counts'].reshape(NY * NX, 2, 12)[okp][m]; nf = zn['nframes'].astype(float)
    W = nf * CH.EXPOSURE_MS * G['ACT_N'][None, :]
    v, y, e, mod = [], [], [], []
    for kk in range(12):
        vp = float(G['true_velocity'](np.array([G['V_N'][kk]]), cal)[0]); tab = G['make_table'](U, G['PHI_N'][kk], vp, cal['smear'], CH.nightly_line_shift(cal), G['T0_BASE'])
        for j, sg in ((0, 1), (1, -1)):
            vt = float(G['true_velocity'](np.array([sg * G['V_N'][kk]]), cal)[0])
            c = cnt[:, j, kk].sum(); v.append(sg * G['V_N'][kk]); y.append(c / W[j, kk]); e.append(np.sqrt(c) / W[j, kk]); mod.append((s_ * G['read'](R, U, tab, vt * g_)[m]).sum())
    v, y, e, mod = map(np.array, (v, y, e, mod))
    infit = np.abs(v) < 0.5 * (G['V_N'][8] + G['V_N'][9]); X = np.c_[mod, np.ones_like(mod)]; w = 1 / e ** 2
    coef = np.linalg.solve(X[infit].T @ (X[infit] * w[infit, None]), X[infit].T @ (w * y)[infit]); fit = X @ coef
    NU = int(infit.sum()) - 2; chi = float(np.sum((((y - fit) / e) ** 2)[infit]) / NU); flat = fit.max()
    used = np.isin(np.round(np.abs(v), 4), np.round(G['V_N'][[0, 5, 6, 7, 8]], 4))
    vf = np.linspace(0, G['V_N'][-1], 60); mf = {1: [], -1: []}
    for vv in vf:
        vp = float(G['true_velocity'](np.array([vv]), cal)[0]); tab = G['make_table'](U, float(np.interp(vv, G['V_N'], G['PHI_N'])), vp, cal['smear'], CH.nightly_line_shift(cal), G['T0_BASE'])
        for sg in (1, -1):
            vt = float(G['true_velocity'](np.array([sg * vv]), cal)[0]); mf[sg].append(coef[0] * (s_ * G['read'](R, U, tab, vt * g_)[m]).sum() + coef[1])
    o = np.argsort(v)
    dump('prd_14_nightly_depth', 'a_nightly_scan', v_mm_s=v[o], rate=(y / flat)[o], err=(e / flat)[o], residual_pct=(100 * (y - fit) / flat)[o], in_fit=infit[o], depth_step=used[o],
         model_v=np.r_[-vf[::-1], vf], model=np.r_[np.array(mf[-1])[::-1], mf[1]] / flat, chi2_dof=chi, nu=NU,
         note='whole detector, nightly scan Apr-Aug, fw +v / bw -v; model of step 05 (joint, line centre Delta fitted on the nightly scan) with per-pixel 03c amplitudes, overall scale + background fitted on steps 0-8; steps 9-11 not fitted (known frame-count deficit)')
    Z = np.load(OD + 'v2_normalisation_inputs.npz'); rt, rte = Z['depth_ratio_tile'], Z['depth_ratio_tile_err']; gd = np.isfinite(rt)
    big = np.repeat(np.repeat(rt, 8, 0), 8, 1)
    dump('prd_14_nightly_depth', 'b_depth_ratio_map', image_pct=f32(100 * (convert_image(big) - 1)), extent_mm=(-19.2, 19.2, 17.6, -17.6), lim=(-3, 3),
         note='nightly depth (6.1-9.8 V minus parked) measured / model per 8x8 tile, normalised to the median')
    dump('prd_14_nightly_depth', 'c_depth_ratio_pulls', pull=f32(((rt - 1) / rte)[gd]), tile_err_pct=float(100 * np.median(rte[gd])),
         structure_pct=float(100 * np.sqrt(max(np.var(rt[gd]) - np.mean(rte[gd] ** 2), 0))), n_tiles=int(gd.sum()))

# ---------------- Fig. 15: velocity axis ----------------
if '15' in WANT:
    lv = pd.read_pickle(REPO + '/processed_data/whole_period_lockin_A_velocity.pkl'); A0, A18 = float(lv.A.iloc[0]), float(np.interp(1.8, lv.vpp, lv.A)); V1 = 0.15843479946727984
    vt = ((lv.A - A0) / (A18 - A0) * V1).to_numpy(); ST = pd.read_pickle(OD + '03_measurement_model.pkl')['settings_table']
    dump('prd_15_velocity_axis', 'a_velocity_vs_vpp', vpp_main=lv.vpp.to_numpy(), v_main=vt, vpp_fine=ST.vpp.to_numpy(), v_fine_reading=ST.v_reading_mms.to_numpy(),
         v_fine_smooth=ST.v_mms.to_numpy(), v1=V1, note='lock-in amplitude A converted to velocity, parked reading subtracted; main-data table (Apr-Sep) and fine scan (Sep 9-11)')
    Z = np.load(OD + 'v2_normalisation_inputs.npz'); Dd = pd.read_pickle(OD + 'daily_chord_v1.pkl')['days']
    dall = pd.to_datetime(Z['vday_dates']); vall = Z['vday'] * V1; kp = dall <= pd.Timestamp('2026-09-08')
    used = pd.to_datetime(Dd.index.astype(str)); vu = Dd['v_day'].to_numpy() * V1
    mon = pd.Series(vu, index=used).groupby(used.month).mean()
    dump('prd_15_velocity_axis', 'b_daily_velocity', dates_all=dall[kp].to_numpy(), v_all=vall[kp], dates_used=used.to_numpy(), v_used=vu, v1=V1,
         apr_to_aug=float(mon.loc[8] / mon.loc[4] - 1), note='lock-in velocity at 1.8 V per day (steady minutes, main-data hours); Sep 9-11 big-scan days left out')

# ---------------- Fig. 16: model ingredients ----------------
if '16' in WANT:
    from scipy.ndimage import gaussian_filter1d
    from scipy.special import ndtri
    from utility.measurement_model import load_T0_grid
    v, TG, T0 = load_T0_grid(CH.T0_WIDE); T0b = gaussian_filter1d(T0, P03C['b'] / (v[1] - v[0]), axis=1, mode='nearest')
    row = lambda t: np.array([np.interp(t, TG, T0b[:, i]) for i in range(v.size)]); keepv = np.abs(v) <= 7.2
    dump('prd_16_model_ingredients', 'a_T0', v_mm_s=f32(v[keepv]), T={t: f32(row(t)[keepv]) for t in (400, 605, 800)}, base_width_mm_s=float(P03C['b']),
         note='intrinsic transmission of the Fe-57 absorber for the Co-57:alpha-Fe source (sextet autocorrelation), Gaussian base width of the 03c fit')
    meta = pd.read_pickle(CH.OUT['model'])['meta']; F, TAU = meta['drive_hz'], meta['exposure_s']
    dump('prd_16_model_ingredients', 'b_drive_exposure', period_ms=1e3 / F, exposure_ms=TAU * 1e3, note='velocity / amplitude = cos(2 pi f t); fw exposure centred on +peak, bw on -peak (2.5 ms later)')
    T605 = row(605.0); half = np.pi * F * TAU; w = np.linspace(-half, half, 101); Zs = ndtri((np.arange(41) + 0.5) / 41); Ug = np.linspace(0, 6, 1201)
    Ta = np.array([np.interp(u * np.cos(w), v, T605).mean() for u in Ug])
    Ts = np.array([np.interp(u * (1 + P03C['smear'] * u ** 2 * Zs), Ug, Ta).mean() if u else Ta[i] for i, u in enumerate(Ug)])
    dump('prd_16_model_ingredients', 'c_averaging', amplitude_mm_s=f32(Ug), constant=f32(np.interp(Ug, v, T605)), exposure=f32(Ta), smear=f32(Ts), min_velocity_fraction=float(np.cos(half)),
         note='605 nm; exposure average over +/- pi f tau of the drive phase; smear = velocity-dependent smear c_s v^2 of the 03c fit')

# ---------------- Fig. 17: drive tilt ----------------
if '17' in WANT:
    MMd = pd.read_pickle(OD + '03_measurement_model.pkl'); gf = MMd['global_fits']; r_ = gf.index[gf.index.str.startswith('satellite')][0]
    FX, FY = float(gf.loc[r_, 'f_x']), float(gf.loc[r_, 'f_y']); D = 1e3 * float(MMd['meta']['distance_sd']); P = R03C['pixels']
    gfun = lambda x, y: (D + FX * x + FY * y) / np.sqrt(x ** 2 + y ** 2 + D ** 2)
    dump('prd_17_drive_tilt', 'a_sketch', f_x=FX, f_y=FY, D_mm=D, tilt_y_deg=float(np.degrees(np.arctan(-FY))), g_top=float(gfun(0, -14)), g_bottom=float(gfun(0, 14)))
    ix = np.floor((P.x_mm + 19.2) / 0.1).astype(int); iy = np.floor((P.y_mm + 19.2) / 0.1).astype(int); IMG = np.full((384, 384), np.nan, np.float32); IMG[iy, ix] = P.g
    xx = np.linspace(-19, 19, 200); XX, YY = np.meshgrid(xx, xx)
    dump('prd_17_drive_tilt', 'b_g_map', image=IMG, extent_mm=(-19.2, 19.2, 19.2, -19.2), contour_x=f32(xx), contour_g=f32(gfun(XX, YY)), levels=[0.6, 0.7, 0.8, 0.9, 1.0],
         note='g of step 03c per pixel; white contours: the formula (D + f_x x + f_y y) / r')
    dump('prd_17_drive_tilt', 'c_schematic_dips', g_top=float(gfun(0, -14)), g_bottom=float(gfun(0, 14)), gamma=0.17, depth=0.18, v_op=0.158,
         note='schematic Lorentzian dip 1 - depth / (1 + (g v / gamma)^2) for a top and a bottom pixel')
