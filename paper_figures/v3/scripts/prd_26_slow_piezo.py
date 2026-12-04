"""PRD Fig. 26: slow-piezo polarity, D = delta(+) - delta(-) (slow_piezo_delta_v1.pkl, 136 days, v2 normalisation).
(a) D in 16x16-pixel blocks (1.6 mm) with column / row profiles (bins of 32 lines, counting errors, chi2/dof against zero);
(b) daily whole-detector D with its weighted mean; (c) Allan deviation over calendar days with the simulated counting noise."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.ticker import NullFormatter, FixedLocator
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_26_slow_piezo'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
S = pd.read_pickle(OD + 'slow_piezo_delta_v1.pkl'); SU = S['summary']; P = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl')['pixels']; G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
iy, ix = P.pixel_x.values.astype(int), P.pixel_y.values.astype(int)
d, e = S['D_map'][iy, ix].astype(float), S['D_err'][iy, ix].astype(float); m = np.isfinite(d) & np.isfinite(e) & (e > 0)
x, y, d, e = P.x_mm.values[m], P.y_mm.values[m], d[m], e[m]
N, g = 384, 0.1; gx = np.floor((x + 19.2) / g).astype(int); gy = np.floor((y + 19.2) / g).astype(int)
W = np.zeros((N, N)); V = np.zeros((N, N)); W[gy, gx] = 1 / e ** 2; V[gy, gx] = d
n = 16; w4 = W.reshape(N // n, n, N // n, n); v4 = V.reshape(N // n, n, N // n, n); sw = w4.sum((1, 3)); full = (w4 > 0).sum((1, 3)) >= n * n // 2
MB = np.where(full, (w4 * v4).sum((1, 3)) / np.where(sw > 0, sw, 1), np.nan); EB = np.where(full, 1 / np.sqrt(np.where(sw > 0, sw, 1)), np.nan)
k = np.isfinite(MB); print(f'D blocks 16x16: {k.sum()}, chi2/dof against 0 {np.mean((MB[k] / EB[k]) ** 2):.2f}, median block error {1e5 * np.median(EB[k]):.2f}e-5')
nb = 32
def profile(axis):
    s1 = W.sum(axis).reshape(-1, nb).sum(1); s2 = (W * V).sum(axis).reshape(-1, nb).sum(1); kk = s1 > 0.2 * np.median(s1[s1 > 0])   # drop edge bins with few pixels
    return np.where(kk, s2 / np.where(kk, s1, 1), np.nan), np.where(kk, 1 / np.sqrt(np.where(kk, s1, 1)), np.nan)
cc = -19.2 + g * nb * (np.arange(N // nb) + 0.5); pc, ec = profile(0); pr, er = profile(1)
CHI = {}
for nm, p_, e_ in (('column', pc, ec), ('row', pr, er)):
    kk = np.isfinite(p_); CHI[nm] = np.mean((p_[kk] / e_[kk]) ** 2); print(f'{nm} profile (32-line bins): chi2/dof against 0 {CHI[nm]:.2f} ({kk.sum()} bins)')
print(f"D = {1e5 * SU['D']:+.2f} +/- {1e5 * SU['D_err']:.2f} e-5 = {SU['D_eV']:+.2e} +/- {SU['D_err_eV']:.1e} eV, daily chi2/dof {SU['chi2_dof_days']:.2f}, "
      f"Allan min {1e5 * SU['allan_min']:.2f}e-5 at {SU['allan_min_tau_days']} d (counting {1e5 * SU['allan_noise_at_min']:.2f})")
fig = plt.figure(figsize=(COL2, 2.6))
L, B, Sz = 0.065, 0.13, 0.24; H = Sz * COL2 / 2.6
a = fig.add_axes([L, B, Sz, H])
im = a.imshow(1e5 * MB, extent=[-19.2, 19.2, 19.2, -19.2], cmap='RdBu_r', vmin=-15, vmax=15, interpolation='nearest')
s_ = np.array([-25, 25]); a.plot(X0 + s_ * np.sin(np.deg2rad(PHI)), Y0 + s_ * np.cos(np.deg2rad(PHI)), color=C['ink'], lw=0.6, ls=(0, (4, 2)))
a.plot([-15, 15, 15, -15, -15], [-15, -15, 15, 15, -15], color=C['ink'], lw=0.6, ls=(0, (2, 1.5))); a.set_xlim(-18.6, 18.6); a.set_ylim(18.6, -18.6); a.set_xticks([-15, 0, 15]); a.set_yticks([-15, 0, 15]); a.set_xlabel('x (mm)', labelpad=0); a.set_ylabel('y (mm)', labelpad=0)
at = fig.add_axes([L, B + H + 0.02, Sz, 0.12], sharex=a)
at.errorbar(cc, 1e5 * pc, 1e5 * ec, fmt='o', ms=2, elinewidth=0.6, color=C['band1']); at.axhline(0, color=C['ink'], lw=0.4); at.set_ylim(-6, 6); at.set_yticks([-4, 4])
at.tick_params(labelbottom=False); at.set_ylabel(r'$D$ ($10^{-5}$)', fontsize=6.5, labelpad=1)
at.text(0.98, 0.94, rf'$\chi^2/\nu$ {CHI["column"]:.2f}', transform=at.transAxes, fontsize=5.5, ha='right', va='top')
ar = fig.add_axes([L + Sz + 0.012, B, 0.075, H], sharey=a)
ar.errorbar(1e5 * pr, cc, xerr=1e5 * er, fmt='o', ms=2, elinewidth=0.6, color=C['band1']); ar.axvline(0, color=C['ink'], lw=0.4); ar.set_xlim(-6, 6); ar.set_xticks([-4, 0, 4])
ar.tick_params(labelleft=False); ar.set_xlabel(r'$D$ ($10^{-5}$)', fontsize=6.5, labelpad=1)
ar.text(0.97, 0.5, rf'$\chi^2/\nu$' + f'\n{CHI["row"]:.2f}', transform=ar.transAxes, fontsize=5.5, ha='right', va='center')
cax = fig.add_axes([L + Sz + 0.012, B + H + 0.085, 0.075, 0.022]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-15, 0, 15])
cb.outline.set_linewidth(0.4); cax.tick_params(length=1.5, labelsize=5.5); cax.set_title(r'$D$ ($10^{-5}$)', fontsize=6, pad=2)
label(a, '(a)', x=-0.2, y=1.27)
T = S['days']; t = pd.to_datetime(T.index); Dd, De = T.D.to_numpy(), T.D_err.to_numpy()
b = fig.add_axes([0.50, B, 0.27, 0.79])
b.axhspan(1e5 * (SU['D'] - SU['D_err']), 1e5 * (SU['D'] + SU['D_err']), color=C['fit'], alpha=0.3, lw=0); b.axhline(1e5 * SU['D'], color=C['fit'], lw=0.8)
b.errorbar(t, 1e5 * Dd, 1e5 * De, fmt='o', ms=1.5, lw=0, elinewidth=0.4, color=C['data']); b.axhline(0, color=C['ink'], lw=0.4)
b.text(0.03, 0.97, rf'$\bar D$ = {1e5 * SU["D"]:+.2f}$\pm${1e5 * SU["D_err"]:.2f}$\times10^{{-5}}$' + f'\n({SU["D_eV"] * 1e13:+.2f}$\\pm${SU["D_err_eV"] * 1e13:.2f})$\\times10^{{-13}}$ eV, $\\chi^2/\\nu$ {SU["chi2_dof_days"]:.2f}',
       transform=b.transAxes, fontsize=5.8, va='top')
b.xaxis.set_major_locator(mdates.MonthLocator()); b.xaxis.set_major_formatter(mdates.DateFormatter('%b')); b.set_ylim(-15, 17)
b.set_ylabel(r'daily $D$ ($10^{-5}$)', labelpad=1); b.set_xlabel('2026', labelpad=1)
label(b, '(b)', x=-0.16, y=1.0)
AL = S['allan_time']; c = fig.add_axes([0.86, B, 0.13, 0.79])
c.loglog(AL.tau_days, 1e5 * AL.counting_noise, '--', color=C['grey'], lw=0.9, label='counting')
c.errorbar(AL.tau_days, 1e5 * AL.allan, 1e5 * AL.allan / np.sqrt(np.maximum(AL.pairs, 1)), fmt='o-', ms=2.3, lw=0.8, elinewidth=0.6, color=C['fit'], label='$D$')
i0 = int(np.nanargmin(AL.allan)); c.plot(AL.tau_days[i0], 1e5 * AL.allan[i0], 'o', ms=6, mfc='none', mec=C['ink'], mew=0.7)
c.annotate(f'{1e5 * AL.allan[i0]:.2f} at {AL.tau_days[i0]} d', (AL.tau_days[i0], 1e5 * AL.allan[i0]), xytext=(-18, -24), textcoords='offset points', fontsize=5.5, ha='center')
c.set_xlabel(r'$\tau$ (days)', labelpad=1); c.set_ylabel(r'Allan dev. of $D$ ($10^{-5}$)', labelpad=1); c.set_ylim(0.3, 8); c.set_xlim(0.8, 60)
c.set_xticks([1, 10]); c.set_xticklabels(['1', '10']); c.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5])); c.set_yticklabels(['0.5', '1', '2', '5']); c.yaxis.set_minor_formatter(NullFormatter())
c.legend(loc='upper right', fontsize=5.5, handlelength=1.2)
label(c, '(c)', x=-0.42, y=1.0)
save(fig, OUT)
