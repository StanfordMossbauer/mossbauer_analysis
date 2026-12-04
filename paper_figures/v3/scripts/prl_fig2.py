"""PRL Fig. 2: (a) fine velocity scan of ONE pixel with the per-pixel measurement-model fit (step 03c, v2),
(b) Au thickness on the wafer (reconstruction inside the measured patch, step-4 constant layer outside),
(c) Fe thickness on the wafer (reconstruction inside, smooth extrapolation outside)."""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; sys.path[:0] = [REPO, REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
import chain as CH
from joint_pixel_fit import load_inputs, Model, predict
setup()
OD = REPO + '/processed_data/complete_analysis_v3/'
NOWAFER = '--no-wafer' in sys.argv                                            # measured patch only: no wafer, no extrapolation
CAMERA = '--camera' in sys.argv                                              # as measured on the camera: Au transmission ratio and 03c Fe thickness per pixel
OUT = REPO + '/paper_figures/v3/prl/fig2_spectrum_thickness' + ('_nowafer' if NOWAFER else '') + ('_camera' if CAMERA else '')

# ---------------- pixel fit ----------------
R = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl'); PX, p = R['pixels'], dict(R['shared']['value'])
left = CH.LEFT[PX.pixel_x, PX.pixel_y]; ok = ~PX.at_limit.to_numpy() & (PX.s > 0) & (np.hypot(PX.x_mm, PX.y_mm) < 8) & (np.abs(PX.chi2_dof - 1) < 0.05)
cand = PX[left & ok]; i = (cand.s).idxmax()                                   # brightest well-fitted no-gold pixel near the centre
fy, fx = int(PX.pixel_x[i]), int(PX.pixel_y[i])
I = load_inputs(slice(fy, fy + 1), slice(fx, fx + 1)); M = Model(I)
s, tau, k = PX.s.to_numpy()[[i]], PX.tau.to_numpy()[[i]], PX.k.to_numpy()[[i]]
c = s * p['dilution']; mod = predict(M, p, s, c, tau, k, slice(0, 1))[0]
vt = np.concatenate([M.true_velocity(I['v_drive'], p), M.true_velocity(-I['v_drive'], p)]) * PX.g[i] * k[0]
keep = I['keep']; o = np.argsort(vt); o = o[keep[o]]
norm = np.max(mod[keep]); rate, err = I['rate'][0] / norm, np.sqrt(I['var'][0]) / norm
vf = np.linspace(vt[o].min(), vt[o].max(), 4000)                             # smooth model on a fine grid: interpolate the model through the scan points
modn = mod / norm
res = (I['rate'][0] - mod) / np.sqrt(I['var'][0]); chi = float(PX.chi2_dof[i])
print(f"pixel file ({fy}, {fx}) at ({PX.x_mm[i]:+.1f}, {PX.y_mm[i]:+.1f}) mm, g {PX.g[i]:.3f}, Fe {PX.thickness_nm[i]:.0f} nm, chi2/dof {chi:.2f}")

# ---------------- wafer maps ----------------
S = pd.read_pickle(OD + 'sample_plane_thickness_v1.pkl'); W = pd.read_pickle(OD + 'sample_plane_thickness_wafer_extrapolated_v1.pkl')
GX = S['x_mm']; WX = W['x_mm']; ONW = W['on_wafer']; WAFER_R, HOLDER_R = 25.4, 22.5

fig = plt.figure(figsize=(COL2, 2.45))
a = fig.add_axes([0.065, 0.36, 0.33, 0.60]); ar = fig.add_axes([0.065, 0.13, 0.33, 0.20], sharex=a)
a.errorbar(vt[o], rate[o], err[o], fmt='o', ms=1.6, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.4, capsize=0, zorder=2)
a.plot(vt[o], modn[o], color=C['fit'], lw=0.9, zorder=3)
a.set_ylabel('counts (norm.)'); a.tick_params(labelbottom=False)
a.text(0.97, 0.06, f'single pixel\n$\\chi^2/\\nu$ = {chi:.2f}', transform=a.transAxes, ha='right', va='bottom', fontsize=6.5)
ar.plot(vt[o], res[o], 'o', ms=1.2, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.6)
ar.set_ylim(-4, 4); ar.set_yticks([-3, 0, 3]); ar.set_ylabel('res. ($\\sigma$)'); ar.set_xlabel('velocity seen by the pixel (mm/s)', labelpad=1)
label(a, '(a)', x=-0.16, y=1.04)

def wafer(ax, F, meas, seen, lim, cmap, cbl, title):
    if NOWAFER:
        im = ax.imshow(np.where(seen, meas, np.nan), extent=(GX[0], GX[-1], GX[-1], GX[0]), cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation='bilinear')
        ax.set_xlim(-14, 14); ax.set_ylim(14, -14); ax.set_aspect('equal'); ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])
        ax.set_xlabel('x (mm)', labelpad=1); ax.set_title(title, pad=2)
        cax = inset_axes(ax, width='4%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
        fig.colorbar(im, cax=cax); cax.set_title(cbl, fontsize=6.5, pad=3, loc='left'); cax.tick_params(length=2)
        return ax

    im = ax.imshow(np.where(ONW, F, np.nan), extent=(WX[0], WX[-1], WX[-1], WX[0]), cmap=cmap, vmin=lim[0], vmax=lim[1], alpha=0.45)
    ax.imshow(np.where(seen, meas, np.nan), extent=(GX[0], GX[-1], GX[-1], GX[0]), cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation='bilinear')
    ax.contour(GX, GX, seen.astype(float), levels=[0.5], colors='w', linewidths=0.6)
    ax.add_patch(Circle((0, 0), WAFER_R, fill=False, ec=C['ink'], lw=0.7)); ax.add_patch(Circle((0, 0), HOLDER_R, fill=False, ec=C['grey'], lw=0.6, ls=(0, (3, 2))))
    ax.set_xlim(-27, 27); ax.set_ylim(27, -27); ax.set_aspect('equal'); ax.set_xticks([-20, 0, 20]); ax.set_yticks([-20, 0, 20])
    ax.set_xlabel('x (mm)', labelpad=1); ax.set_title(title, pad=2)
    cax = inset_axes(ax, width='4%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(im, cax=cax); cb.solids.set_alpha(1); cax.set_title(cbl, fontsize=6.5, pad=3, loc='left'); cb.outline.set_linewidth(0.4); cax.tick_params(length=2)
    return ax

def camera_panel(ax, img, extent, lim, cmap, cbl, title):
    im = ax.imshow(img, extent=extent, cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation='nearest')
    ax.set_xlim(-18.6, 18.6); ax.set_ylim(18.6, -18.6); ax.set_aspect('equal'); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15])
    ax.set_xlabel('x on camera (mm)', labelpad=1); ax.set_title(title, pad=2)
    cax = inset_axes(ax, width='4%', height='70%', loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    fig.colorbar(im, cax=cax); cax.set_title(cbl, fontsize=6.5, pad=3, loc='left'); cax.tick_params(length=2)
    return ax
if CAMERA:
    GR = np.load(OD + '04_gold_ratio_per_pixel.npz'); X, Y = GR['X'], GR['Y']
    SEC = np.sqrt((X - float(GR['x_s'])) ** 2 + (Y - float(GR['y_s'])) ** 2 + float(GR['d_sd']) ** 2) / float(GR['d_sd'])   # slant of the ray through the sample
    AU_IMG = np.where(GR['valid'] & (np.abs(X) < 16.5) & (np.abs(Y) < 16.5), -np.log(GR['ratio_nogold']) / SEC * float(GR['t_gold_nominal_nm']) / float(GR['mu_gold_nominal']), np.nan)   # apparent Au thickness, step-4 convention (245 nm <-> 8.23 %)
    ext_au = (X[0, 0] - 0.05, X[0, -1] + 0.05, Y[-1, 0] + 0.05, Y[0, 0] - 0.05)
    ok3 = ~PX.at_limit.to_numpy() & (PX.s > 0) & np.isfinite(PX.thickness_nm)
    g4 = 0.4; n4 = int(round(38.4 / g4)); gx = np.floor((PX.x_mm[ok3] + 19.2) / g4).astype(int); gy = np.floor((PX.y_mm[ok3] + 19.2) / g4).astype(int)
    SUM = np.zeros((n4, n4)); CNT = np.zeros((n4, n4)); np.add.at(SUM, (gy, gx), PX.thickness_nm[ok3]); np.add.at(CNT, (gy, gx), 1)
    FE_IMG = np.where(CNT >= 8, SUM / np.where(CNT > 0, CNT, 1), np.nan)
    print(f'apparent Au thickness median on the Au side {np.nanmedian(AU_IMG[X > 2]):.0f} nm, bare side {np.nanmedian(AU_IMG[X < -4]):.0f} nm; Fe 4x4 median {np.nanmedian(FE_IMG):.0f} nm')
    b = camera_panel(fig.add_axes([0.47, 0.14, 0.21, 0.80]), AU_IMG, ext_au, (0, 320), 'YlOrBr', 'Au (nm)', 'Au attractor')
    b.set_ylabel('y on camera (mm)', labelpad=0); label(b, '(b)', x=-0.16, y=1.08)
    cc = camera_panel(fig.add_axes([0.76, 0.14, 0.21, 0.80]), FE_IMG, (-19.2, 19.2, 19.2, -19.2), (480, 660), 'YlGnBu', r'$^{57}$Fe (nm)', r'$^{57}$Fe absorber')
    cc.tick_params(labelleft=False); label(cc, '(c)', x=-0.04, y=1.08)
    save(fig, OUT); sys.exit()
b = wafer(fig.add_axes([0.47, 0.14, 0.21, 0.80]), W['au_nm'], S['au_nm'], S['au_seen'], (0, 320), 'YlOrBr', 'Au (nm)', 'Au attractor')
b.set_ylabel('y (mm)', labelpad=0); label(b, '(b)', x=-0.16, y=1.08)
cc = wafer(fig.add_axes([0.76, 0.14, 0.21, 0.80]), W['fe_model_nm'], S['fe_nm'], S['fe_seen'], ((480, 660) if NOWAFER else (300, 700)), 'YlGnBu', r'$^{57}$Fe (nm)', r'$^{57}$Fe absorber')
cc.tick_params(labelleft=False); label(cc, '(c)', x=-0.04, y=1.08)
save(fig, OUT)
