"""PRD Fig. 3 (chain step 01b): pile-up. (a) nightly OFF - ON (OFF 6.1-9.8 V minus parked), summed over all usable pixels on each
pixel's E/mu axis: the 14.4 keV line and its 28.8 keV sum peak at 2 mu; (b) the sum peak region per quintile of n3 (3x3 hits per frame
per mCi), normalised to the line; (c) sum peak / line against the activity of each monthly nightly scan, with the line of step 01b;
(d) per occupancy decile, the 14 keV signal lost per mCi (a, nightly scans) and the fall of fw - bw per mCi (b, monthly main data),
with the straight lines of step 01b. Reads the whole-period nightly scan h5 (5 steps, ~1 min) and 01b_pileup.pkl."""
import numpy as np, pandas as pd, h5py, matplotlib.pyplot as plt
from prd_00_common import setup, C, COL2, label, save, OD, OUTD, chi2nu
import chain as CH
setup()
PU = pd.read_pickle(OD + '01b_pileup.pkl'); W = pd.read_pickle(OD + '01_energy_windows.pkl')['pixels']
U = W.usable.to_numpy(bool).reshape(176, 768); MU = W.mu.to_numpy(float).reshape(176, 768)
N3 = PU['pixels'].n3_per_mci.to_numpy(float).reshape(176, 768); A_MAIN = PU['activity_main_mci']
Q = np.clip(np.digitize(N3, np.quantile(N3[U], np.linspace(0, 1, 6))) - 1, 0, 4)
OFF = (5, 6, 7, 8); XB = np.arange(0, 3.0001, 0.01); NBX = XB.size - 1; XC = 0.5 * (XB[1:] + XB[:-1]); E = np.arange(1500) * 2.0 + 1.0
b = pd.read_pickle(str(CH.NIGHTLY_SCAN).replace('.h5', '_blocks.pkl')); b['frames'] = b.nframes_fw + b.nframes_bw
b['act'] = CH.activity_at(0.5 * (b.keep_start + b.keep_end))
act = b.groupby('velocity_index').apply(lambda d: np.average(d['act'], weights=d['frames']), include_groups=False).reindex(range(12)).to_numpy()
STACK = np.zeros((5, NBX))
with h5py.File(CH.NIGHTLY_SCAN, 'r') as f:
    nf = f['nframes'][:].astype(float); sp = f['spectra']
    for x0 in range(0, 768, 64):
        xs = slice(x0, x0 + 64)
        rate = lambda k: (lambda s: (s[:, :, 0] / nf[0, k] + s[:, :, 1] / nf[1, k]) / 2 / (CH.EXPOSURE_MS * act[k]))(sp[:, xs, :, k, :].astype(float))
        D = sum(rate(k) for k in OFF) / len(OFF) - rate(0)
        u = U[:, xs]; xb = np.digitize(E[None, None] / MU[:, xs, None], XB) - 1; ok = u[..., None] & (xb >= 0) & (xb < NBX)
        key = (Q[:, xs, None] * NBX + xb)[ok]; STACK += np.bincount(key, D[ok], 5 * NBX).reshape(5, NBX)
TOT = STACK.sum(0) / U.sum()
line = lambda s: s[(XC > 0.8) & (XC < 1.2)].sum()
fig = plt.figure(figsize=(COL2, 2.35))
a = fig.add_axes([0.085, 0.17, 0.18, 0.74])
a.semilogy(XC, np.where(TOT > 0, TOT, np.nan), color=C['data'], lw=0.8); a.axvline(2, color=C['fit'], lw=0.6, ls=(0, (3, 2)))
a.set_xlim(0.15, 3); a.set_ylim(3e-9, 1e-5); a.set_xlabel(r'$E/\mu$', labelpad=1); a.set_ylabel('OFF $-$ ON per 0.01 in $E/\\mu$\n(counts/(pixel mCi ms))', labelpad=1, fontsize=6.5)
a.text(1.0, 6e-6, '14.4 keV', ha='center', fontsize=6); a.text(2.0, 1.2e-7, 'sum\npeak', ha='center', fontsize=6, color=C['fit'])
label(a, '(a)', x=-0.36, y=1.07)
bx = fig.add_axes([0.335, 0.17, 0.17, 0.74]); cm = plt.get_cmap('viridis')
for qi in range(5):
    bx.plot(XC, 1e3 * STACK[qi] / line(STACK[qi]), color=cm(qi / 4.4), lw=0.8, label=f'Q{qi + 1}')
bx.set_xlim(1.4, 2.7); bx.set_ylim(0, 1.15); bx.set_xlabel(r'$E/\mu$', labelpad=1); bx.set_ylabel(r'OFF $-$ ON / line ($10^{-3}$)', labelpad=1)
bx.legend(title='$n_3$ quintile', title_fontsize=5.5, fontsize=5.5, loc='upper right', handlelength=1.0, ncol=1, labelspacing=0.2); label(bx, '(b)', x=-0.25, y=1.07)
SP = PU['sum_peak'].drop(index='all'); pq = PU['sum_peak_line']
c = fig.add_axes([0.575, 0.17, 0.17, 0.74])
c.errorbar(SP.activity_mCi, SP.sum_peak_pct, SP.sum_peak_err, fmt='o', ms=2.5, color=C['data'], elinewidth=0.6, capsize=0)
aa = np.linspace(0, 29, 50); c.plot(aa, np.polyval(pq, aa), color=C['fit'], lw=0.8)
c2, nu = chi2nu(SP.sum_peak_pct.values, np.polyval(pq, SP.activity_mCi.values), SP.sum_peak_err.values, 2)
c.set_xlim(0, 29); c.set_ylim(0, 1.5); c.set_xlabel('activity (mCi)', labelpad=1); c.set_ylabel('sum peak / line (%)', labelpad=1)
c.text(0.04, 0.96, f'slope {pq[0]:.4f} %/mCi\nintercept {pq[1]:+.3f} %\n$\\chi^2/\\nu$ = {c2:.2f} ($\\nu$ = {nu})',
       transform=c.transAxes, va='top', fontsize=6)
label(c, '(c)', x=-0.25, y=1.07)
d = fig.add_axes([0.815, 0.17, 0.175, 0.74])
DA, DB = PU['deciles_a'], PU['deciles_b']; CA, CB = PU['coefficients']['loss_a'], PU['coefficients']['slope_b']
nn = np.linspace(0.016, 0.036, 20)
d.errorbar(100 * DA.n3, 100 * DA.loss_a, 100 * DA.loss_a_err, fmt='o', ms=2.3, color=C['det'], elinewidth=0.6, capsize=0, label='(a) 14 keV lost')
d.errorbar(100 * DB.n3, -100 * DB.slope_b, 100 * DB.slope_b_err, fmt='s', ms=2.3, color=C['fit'], elinewidth=0.6, capsize=0, label=r'(b) fall of fw$-$bw')
d.plot(100 * nn, 100 * (CA[0] + CA[1] * nn), color=C['det'], lw=0.7); d.plot(100 * nn, -100 * (CB[0] + CB[1] * nn), color=C['fit'], lw=0.7, ls=(0, (3, 2)))
ca, nua = chi2nu(DA.loss_a.values, CA[0] + CA[1] * DA.n3.values, DA.loss_a_err.values, 2)
cb, nub = chi2nu(DB.slope_b.values, CB[0] + CB[1] * DB.n3.values, DB.slope_b_err.values, 0)
print('sum peak chi2', c2, nu, 'a', ca, nua, 'b', cb, nub)
d.set_xlabel(r'$n_3$ ($10^{-2}$ hits/frame/mCi)', labelpad=1); d.set_ylabel('% per mCi', labelpad=1); d.set_ylim(0, 1.2)
d.legend(loc='upper left', fontsize=5.5, handlelength=1.2)
d.text(0.97, 0.04, f'(a) $\\chi^2/\\nu$ = {ca:.2f} ($\\nu$ = {nua})\n(b) $\\chi^2/\\nu$ = {cb:.2f} ($\\nu$ = {nub})', transform=d.transAxes, ha='right', va='bottom', fontsize=5.5)
label(d, '(d)', x=-0.25, y=1.07)
save(fig, OUTD + 'prd_03_pileup')
