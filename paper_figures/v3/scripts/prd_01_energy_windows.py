"""PRD Fig. 1 (chain step 01): the balanced 14.4 keV counting window. (a) one pixel's whole-period main-data spectrum (fw + bw),
(b) its nightly OFF - ON (OFF 6.1-9.8 V minus parked 0.001 V) with the Gaussian + step fit that gives mu, sigma; the window
mu - 3 sigma ... E_hi (E_hi: spectrum back at its height at the lower edge) shaded. (c-e) maps of mu, sigma and the window width."""
import pickle, numpy as np, pandas as pd, h5py, matplotlib.pyplot as plt
from scipy.special import erfc
from prd_00_common import setup, C, COL2, label, save, OD, OUTD, dmap, sides, phys
import chain as CH
setup()
W = pd.read_pickle(OD + '01_energy_windows.pkl')['pixels']; g = lambda c: W[c].to_numpy(float).reshape(176, 768)
U = W.usable.to_numpy(bool).reshape(176, 768); MU, SG, LO, HI = g('mu'), g('sigma'), g('window_lo_adu'), g('window_hi_adu')
T = pd.read_pickle(CH.ON_OFF_FIT)['pixels']; t = lambda c: T[c].to_numpy(float).reshape(176, 768)
d2 = np.where(U, (g('x_mm') + 6) ** 2 + (g('y_mm') + 4) ** 2, np.inf); iy, ix = np.unravel_index(np.argmin(d2), d2.shape)
mu, sg, lo, hi = MU[iy, ix], SG[iy, ix], LO[iy, ix], HI[iy, ix]
print(f'pixel ({iy},{ix}) at ({g("x_mm")[iy, ix]:+.1f}, {g("y_mm")[iy, ix]:+.1f}) mm: mu {mu:.1f} sigma {sg:.2f} window {lo:.1f}-{hi:.1f} (mu+{(hi - mu) / sg:.2f} sigma), diff fit chi2/dof {t("diff_fit_chi2_dof")[iy, ix]:.2f}')
mh = pickle.load(open(CH.MAIN_V3, 'rb')); E = np.asarray(mh['bin_centers'], float)[:250]
A_MAIN = pd.read_pickle(OD + '01b_pileup.pkl')['activity_main_mci']
main = sum(mh['counts'][k][iy, ix, :250].astype(float) / float(mh['nframes'][k]) for k in ('fw', 'bw')) / 2 / (CH.EXPOSURE_MS * A_MAIN); del mh
b = pd.read_pickle(str(CH.NIGHTLY_SCAN).replace('.h5', '_blocks.pkl')); b['frames'] = b.nframes_fw + b.nframes_bw; b['act'] = CH.activity_at(0.5 * (b.keep_start + b.keep_end))
act = b.groupby('velocity_index').apply(lambda d: np.average(d['act'], weights=d['frames']), include_groups=False).reindex(range(12)).to_numpy()
with h5py.File(CH.NIGHTLY_SCAN, 'r') as f:
    nf = f['nframes'][:].astype(float); sp = f['spectra'][iy, ix, :, :, :250].astype(float).sum(0)
expo = lambda k: (nf[0, k] + nf[1, k]) * CH.EXPOSURE_MS * act[k]
on = sp[0] / expo(0); off = sum(sp[k] for k in (5, 6, 7, 8)) / sum(expo(k) for k in (5, 6, 7, 8))
don = np.sqrt(sp[0]) / expo(0); doff = np.sqrt(sum(sp[k] for k in (5, 6, 7, 8))) / sum(expo(k) for k in (5, 6, 7, 8)); dd = np.hypot(don, doff)
model = t('diff_fit_amplitude')[iy, ix] * np.exp(-(E - mu) ** 2 / (2 * sg ** 2)) + t('diff_fit_shelf')[iy, ix] * 0.5 * erfc((E - mu) / (np.sqrt(2) * sg))
S = 1e4                                                         # plot unit 1e-4 counts/(pixel mCi ms) per 2 ADU
fig = plt.figure(figsize=(COL2, 2.3))
a = fig.add_axes([0.075, 0.575, 0.25, 0.385]); bb = fig.add_axes([0.075, 0.16, 0.25, 0.385], sharex=a)
for ax in (a, bb): ax.axvspan(lo, hi, color=C['band2'], alpha=0.55, lw=0)
a.plot(E, S * main, color=C['data'], lw=0.8, drawstyle='steps-mid')
hl = np.interp(lo, E, main); a.plot([lo, hi], [S * hl, S * hl], color=C['fit'], lw=0.6, ls=(0, (2, 1.5))); a.plot([lo, hi], [S * hl] * 2, 'o', ms=2, color=C['fit'])
a.text(0.12, 0.95, 'main data, fw+bw', transform=a.transAxes, va='top', fontsize=6); a.tick_params(labelbottom=False); a.set_ylim(0, None)
a.text(0.98, 0.62, f'$\\mu-3\\sigma$ ... $\\mu+{(hi - mu) / sg:.2f}\\sigma$\n({lo:.0f}-{hi:.0f} ADU)', transform=a.transAxes, ha='right', va='top', fontsize=6)
m = (E > 120) & (E < 360) & np.isfinite(dd) & (dd > 0)
c2 = np.sum(((off - on - model)[m] / dd[m]) ** 2) / (m.sum() - 4)
bb.errorbar(E, S * (off - on), S * dd, fmt='o', ms=1.3, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.4, capsize=0)
bb.plot(E, S * model, color=C['fit'], lw=0.8); bb.axhline(0, color=C['grey'], lw=0.4)
bb.text(0.98, 0.95, 'nightly OFF $-$ ON', transform=bb.transAxes, va='top', ha='right', fontsize=6); bb.set_xlabel('energy (ADU)', labelpad=1); bb.set_xlim(100, 400)
bb.text(0.98, 0.8, f'$\\mu$ = {mu:.1f} ADU\n$\\sigma$ = {sg:.1f} ADU\n$\\chi^2/\\nu$ = {c2:.2f}', transform=bb.transAxes, ha='right', va='top', fontsize=6)
fig.text(0.012, 0.56, r'rate ($10^{-4}$ counts/(pixel mCi ms) per 2 ADU)', rotation=90, va='center', fontsize=6.5)
label(a, '(a)', x=0.1, y=0.96); label(bb, '(b)', x=0.1, y=0.96)
for j, (img, vv, cbl, tk) in enumerate(((MU, (200, 270), r'$\mu$'+'\n(ADU)', [200, 230, 260]), (SG, (12, 22), r'$\sigma$'+'\n(ADU)', [12, 17, 22]),
                                        (HI - LO, (45, 90), 'width\n(ADU)', [45, 60, 75, 90]))):
    ax = fig.add_axes([0.405 + j * 0.205, 0.16, 0.135, 0.76])
    im = dmap(fig, ax, phys(np.where(U, img, np.nan)), *vv, cmap='viridis', cbl='', ticks=tk, yl=(j == 0)); sides(ax)
    cax = im.colorbar.ax; cax.text(9.5 if j == 0 else 7.5, 0.5, cbl.replace('\n', ' '), rotation=90, transform=cax.transAxes, va='center', ha='center', fontsize=6.5)
    label(ax, '(%s)' % 'cde'[j], x=-0.22 if j == 0 else -0.04, y=1.12)
    print(cbl, np.nanmedian(img[U]), np.nanpercentile(img[U], [1, 99]))
save(fig, OUTD + 'prd_01_energy_windows')
