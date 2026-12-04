"""PRD Fig. 28: delta reconstructed in the sample plane (step 05 sections 5.4a-c run by final_delta.py on the v2 headline map):
ridge inversion of the 4x4-tile detector map through the source-disc blur, lambda set by chi2/N = 1; % from the detector mean, cells
seen by the detector; solid line: the step-4 gold edge (right = Au); marginals = mean over the seen cells of each column / row, band =
the cells' reconstruction noise added as if independent (an approximation: the ridge correlates neighbouring cells)."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import warnings; warnings.filterwarnings("ignore", "Mean of empty slice")
from style import setup, C, COL1, label, save
REPO = '/home/analysis/mossbauer_analysis'; OD = REPO + '/processed_data/complete_analysis_v3/'
OUT = REPO + '/paper_figures/v3/prd/prd_28_sample_plane'
EV_PER_DELTA = 6.59e-11 / 4.7156e-3
setup()
FD = pd.read_pickle(OD + 'final_delta_v1.pkl'); SP = FD['sample_plane']; G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl'); MEAN = float(FD['mean'])
P4 = G4['fit_14keV']['p']; XS, YS = (1e3 * v for v in pd.read_pickle(OD + '03_measurement_model.pkl')['meta']['source_centre_m'])
SX, SY, SEEN = SP['x_mm'], SP['y_mm'], SP['seen']; REC = np.where(SEEN, 100 * SP['delta_rel'], np.nan); NOI = np.where(SEEN, 100 * SP['noise_rel'], np.nan)
GX, GY = np.meshgrid(SX, SY); PE = np.deg2rad(float(P4['phi_e']))
GOLD = (GX + XS) * np.cos(PE) - (GY + YS) * np.sin(PE) > float(P4['x_e']) * np.cos(PE)          # gold_side() of step 05
print(f"sample plane: {SEEN.sum()} cells, lambda {SP['lam']:.2f}, chi2/N {SP['chi2_n']:.3f}, cell noise median {np.nanmedian(NOI):.2f}%, "
      f"resolution (point FWHM) {SP['point_response'].fwhm_diameter_mm.median():.2f} mm, blur radius in the sample plane {SP['blur_radius_sample_mm']:.2f} mm")
print(f"Au - bare in the sample plane (all seen cells, plain mean): {np.nanmean(REC[GOLD]) - np.nanmean(REC[~GOLD]):+.2f} %")
pitch = SX[1] - SX[0]; ext = [SX[0] - pitch / 2, SX[-1] + pitch / 2, SY[-1] + pitch / 2, SY[0] - pitch / 2]
fig = plt.figure(figsize=(COL1, 3.1))
L, B, S = 0.15, 0.11, 0.58; H = S * COL1 / 3.1 * (ext[2] - ext[3]) / (ext[1] - ext[0])
a = fig.add_axes([L, B, S, H])
im = a.imshow(REC, extent=ext, cmap='RdBu_r', vmin=-6, vmax=6, interpolation='nearest')
a.contour(SX, SY, GOLD.astype(float), levels=[0.5], colors=C['ink'], linewidths=0.7)
a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_xticks([-10, 0, 10]); a.set_yticks([-10, 0, 10])
a.set_xlabel('x on the sample (mm)', labelpad=0); a.set_ylabel('y on the sample (mm)', labelpad=0)
def prof(axis):
    n = np.isfinite(REC).sum(axis); m = np.nanmean(REC, axis=axis); e = np.sqrt(np.nansum(NOI ** 2, axis=axis)) / np.maximum(n, 1)
    k = n >= 10; return np.where(k, m, np.nan), np.where(k, e, np.nan)
pc, ec = prof(0); pr, er = prof(1)
at = fig.add_axes([L, B + H + 0.015, S, 0.17], sharex=a)
at.fill_between(SX, pc - ec, pc + ec, color=C['band2'], lw=0); at.plot(SX, pc, color=C['band1'], lw=0.8); at.axhline(0, color=C['ink'], lw=0.4)
at.set_ylim(-2.5, 2.5); at.set_yticks([-2, 0, 2]); at.tick_params(labelbottom=False); at.set_ylabel('%', labelpad=1, fontsize=6.5)
at.text(0.02, 0.05, 'bare', transform=at.transAxes, fontsize=6.5); at.text(0.98, 0.05, 'Au', transform=at.transAxes, fontsize=6.5, ha='right', color='#b07d0a')
ar = fig.add_axes([L + S + 0.015, B, 0.2, H], sharey=a)
ar.fill_betweenx(SY, pr - er, pr + er, color=C['band2'], lw=0); ar.plot(pr, SY, color=C['band1'], lw=0.8); ar.axvline(0, color=C['ink'], lw=0.4)
ar.set_xlim(-4, 4); ar.set_xticks([-3, 0, 3]); ar.tick_params(labelleft=False); ar.set_xlabel('%', labelpad=1, fontsize=6.5)
cax = fig.add_axes([L + S + 0.04, B + H + 0.08, 0.15, 0.025])
cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-6, 0, 6]); cb.outline.set_linewidth(0.4); cax.tick_params(length=1.5, labelsize=6)
cax.set_title(r'$\delta/\bar\delta-1$ (%)', fontsize=6, pad=2)
save(fig, OUT)
