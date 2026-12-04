"""PRD Fig. 27: radial profile of the v2 headline delta about the source foot on the detector (as tools/fig_detector_radial_profiles.py),
weighted mean per 1 mm ring with its counting error, separately for the bare side and the Au side of the step-4 gold edge; pixels within the
point-spread radius (2.72 mm on the detector) of the edge are left out.  (b) Au - bare per ring, chi2/dof against zero and against a constant.
Top axis: the sample-plane radius a detector ring sees (x d_sa / d_sd)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from style import setup, C, COL2, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_27_radial_profiles'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); MM = pd.read_pickle(OD + '03_measurement_model.pkl'); MP = MM['pixels']; G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl')
NY, NX = FD['delta'].shape
PHI = float(G4['fit_14keV']['p']['phi_e']); X0 = float(G4['gold_edge_on_detector_mm']); Y0 = float(G4['geometry']['y_s'])
K = float(G4['fit_14keV']['p']['d_sa']) / (1e3 * MM['meta']['distance_sd']); PSF = float(FD['sample_plane']['psf_radius_detector_mm'])
sh = lambda c: MP[c].to_numpy(float).reshape(NY, NX)
xr, yr, xd, yd = sh('x_rel_source_mm'), sh('y_rel_source_mm'), sh('x_mm'), sh('y_mm')
R = np.hypot(xr, yr); a_ = np.deg2rad(PHI); DIST = (xd - X0) * np.cos(a_) - (yd - Y0) * np.sin(a_)    # signed distance from the edge line, > 0 = Au
dl, er, ok = FD['delta'].astype(float), FD['err'].astype(float), FD['ok']; MEAN = float(FD['mean'])
ok = ok & np.isfinite(dl) & np.isfinite(er) & (er > 0)
v, w = 100 * (dl / MEAN - 1), 1 / (100 * er / MEAN) ** 2
EDGES = np.arange(0, 25.01, 1.0); RC = 0.5 * (EDGES[1:] + EDGES[:-1])
usable = MP['usable'].to_numpy(bool).reshape(NY, NX)
COVER = np.array([((R[usable] >= lo) & (R[usable] < hi)).sum() * 0.01 / (np.pi * (hi * hi - lo * lo)) for lo, hi in zip(EDGES[:-1], EDGES[1:])])
COVER = COVER / np.median(COVER[RC < 10]); PARTIAL = RC[(RC > 5) & (COVER < 0.9)].min() - 0.5
def rings(sel):
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = sel & (R >= lo) & (R < hi)
        if m.sum() < 50: out.append((np.nan, np.nan)); continue
        sw = w[m].sum(); out.append(((w[m] * v[m]).sum() / sw, 1 / np.sqrt(sw)))
    return np.array(out)
BARE = rings(ok & (DIST < -PSF)); AU = rings(ok & (DIST > PSF)); ALL = rings(ok)
D = AU[:, 0] - BARE[:, 0]; DE = np.hypot(AU[:, 1], BARE[:, 1]); k = np.isfinite(D)
ww = 1 / DE[k] ** 2; c0 = np.sum(ww * D[k]) / ww.sum(); chi0 = np.mean((D[k] / DE[k]) ** 2); chic = np.sum(ww * (D[k] - c0) ** 2) / (k.sum() - 1)
for nm, A in (('bare', BARE), ('Au', AU), ('all', ALL)):
    kk = np.isfinite(A[:, 0]); wa = 1 / A[kk, 1] ** 2; mu = np.sum(wa * A[kk, 0]) / wa.sum()
    print(f'{nm}: chi2/dof against its constant {np.sum(wa * (A[kk, 0] - mu) ** 2) / (kk.sum() - 1):.1f} ({kk.sum()} rings)')
print(f'Au - bare: mean {c0:+.3f} +/- {1 / np.sqrt(ww.sum()):.3f} % = {c0 / 100 * MEAN:+.2e} ({c0 / 100 * MEAN * EV_PER_DELTA:+.2e} eV); chi2/dof vs 0 {chi0:.2f}, vs constant {chic:.2f} ({k.sum()} rings); '
      f'K = {K:.3f}, PSF {PSF:.2f} mm, rings partly off the detector from {PARTIAL:.1f} mm')
fig = plt.figure(figsize=(COL2, 2.3))
a = fig.add_axes([0.07, 0.17, 0.42, 0.66])
for A, col, nm, dx in ((BARE, C['det'], 'bare side', -0.12), (AU, C['au'], 'Au side', 0.12)):
    a.errorbar(RC + dx, A[:, 0], A[:, 1], fmt='o-', ms=2.5, lw=0.8, elinewidth=0.7, color=col, label=nm)
a.axvspan(PARTIAL, 25, color=C['light'], lw=0, zorder=0); a.axhline(0, color=C['ink'], lw=0.4)
a.set_xlim(0, 24); a.set_ylim(-6, 2); a.set_xlabel('distance from the source foot on the detector (mm)', labelpad=1); a.set_ylabel(r'$\delta/\bar\delta-1$ (%)', labelpad=1)
a.legend(loc='lower center', fontsize=6.5)
top = a.secondary_xaxis('top', functions=(lambda r: r * K, lambda s: s / K)); top.set_xlabel('sample-plane radius (mm)', labelpad=2); a.tick_params(top=False)
a2 = a.twinx(); lo, hi = a.get_ylim(); a2.set_ylim(lo / 100 * MEAN * EV_PER_DELTA * 1e13, hi / 100 * MEAN * EV_PER_DELTA * 1e13); a2.set_ylabel(r'$\Delta E$ ($10^{-13}$ eV)', labelpad=2); a.tick_params(right=False)
label(a, '(a)', x=-0.1, y=1.25)
b = fig.add_axes([0.62, 0.17, 0.32, 0.66])
b.errorbar(RC, D, DE, fmt='o', ms=2.5, elinewidth=0.7, color=C['ink']); b.axhline(0, color=C['ink'], lw=0.4)
b.axhspan(c0 - 1 / np.sqrt(ww.sum()), c0 + 1 / np.sqrt(ww.sum()), color=C['fit'], alpha=0.3, lw=0); b.axhline(c0, color=C['fit'], lw=0.8)
b.axvspan(PARTIAL, 25, color=C['light'], lw=0, zorder=0)
b.text(0.03, 0.97, f'mean {c0:+.2f}$\\pm${1 / np.sqrt(ww.sum()):.2f} %\n$\\chi^2/\\nu$ {chic:.2f} (constant), {chi0:.2f} (zero)', transform=b.transAxes, fontsize=6, va='top')
b.set_xlim(0, 24); b.set_ylim(-4, 3); b.set_xlabel('distance from the source foot (mm)', labelpad=1); b.set_ylabel('Au $-$ bare (%)', labelpad=1)
top = b.secondary_xaxis('top', functions=(lambda r: r * K, lambda s: s / K)); top.set_xlabel('sample-plane radius (mm)', labelpad=2); b.tick_params(top=False)
label(b, '(b)', x=-0.16, y=1.25)
save(fig, OUT)
