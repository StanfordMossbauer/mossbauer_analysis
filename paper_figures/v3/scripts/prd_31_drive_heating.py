"""PRD Fig. 31: heating of the sample by the piezo drive.
(a) nightly velocity scan: Vpp steps and the stacked sample excess temperature (absolute RTD channel, chamber-T part removed);
(b) September scans: measured excess vs the thermal model;
(c) steady-state excess vs drive amplitude.

Calibration: RTD quarter bridge 1.925 mV/K (alpha 0.00385 /K, V_exc 2 V; thermal.ipynb), as sample_vs_camera_temperature.ipynb.
The thermal model of piezo_drive_heating.ipynb (rtd = c0 + c1 t + b T_lag + k [Vpp^p * exp(-t/tau)/tau]) is REFITTED here on the
bridge-calibrated reading; piezo_drive_heating converted with the chamber-T slope (527 uV/K) and its mK are 3.65x larger.
Input: processed_data/slow_control_minutes_20260401_20260915.pkl. TIME = local + 7 h; shown in local time.
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.signal import lfilter
from scipy.optimize import least_squares
from style import setup, C, COL2, label, save
setup()
PD = '/home/analysis/mossbauer_analysis/processed_data'
OUT = '/home/analysis/mossbauer_analysis/paper_figures/v3/prd/prd_31_drive_heating'
K_PER_V = 4 / (0.00385 * 2.0)
FIT_WINDOW = ('2026-08-20', '2026-09-15')        # TIME axis, as piezo_drive_heating
T_LAG_MIN = 130.0

d = pd.read_pickle(f'{PD}/slow_control_minutes_20260401_20260915.pkl').set_index('minute').asfreq('1min')
d['rtd_mK'] = d.rtd_abs_demod * K_PER_V * 1e3
d['scan'] = ((d.vpp_min < 1.79) | (d.vpp_max > 1.81) | (d.sp_abs_min < 1e-9)).fillna(False)

def low_pass(x, tau_min):
    a = np.exp(-1 / tau_min)
    y, _ = lfilter([1 - a], [1, -a], x, zi=[a * x[0]])
    return y

# ---- thermal model, bridge calibration ----
w = d.loc[FIT_WINDOW[0]:FIT_WINDOW[1]].copy()
VV = w.vpp.fillna(1.8).values; T = w['T'].interpolate(limit_direction='both').values; y = w.rtd_mK.interpolate(limit_direction='both').values
tt = np.arange(len(y)) / len(y); TL = low_pass(T, T_LAG_MIN)
def model(p):
    k, pw, tau, b, c0, c1 = p
    return c0 + c1 * tt + b * TL + k * low_pass(VV ** pw, tau)
p0 = [0.005, 2.7, 190, 280, y.mean() - 280 * T.mean(), 0]
fit = least_squares(lambda p: (model(p) - y)[::5], p0, x_scale=[0.005, 0.3, 100, 100, 1000, 10],
                    bounds=([0, 0.5, 5, 0, -1e7, -1e5], [10, 5, 3000, 2000, 1e7, 1e5]))
K, PW, TAU, B, C0, C1 = fit.x
cov = np.linalg.pinv(fit.jac.T @ fit.jac) * np.mean(fit.fun ** 2)
# residual autocorrelation inflation
r = fit.fun; rho = np.corrcoef(r[:-1], r[1:])[0, 1]; cov *= (1 + rho) / (1 - rho)
w['excess'] = y - (C0 + C1 * tt + B * TL); w['heat'] = K * low_pass(VV ** PW, TAU)
print(f'p = {PW:.2f} +/- {np.sqrt(cov[1,1]):.2f}, tau = {TAU:.0f} +/- {np.sqrt(cov[2,2]):.0f} min, k = {K*1e3:.3f} uK/V^p, '
      f'chamber T coefficient {B/1e3:.3f} K/K, residual sd {np.std(r):.2f} mK')
for v in (1.8, 13.5, 20, 37.8): print(f'  steady {v:5.1f} V: {K*v**PW:8.3f} mK')

# ---- nightly stack (sample excess with chamber part removed, as sample_vs_camera_temperature) ----
Tl = low_pass(d['T'].interpolate(limit_direction='both').values, T_LAG_MIN); d['T_lag'] = Tl
day = d[~d.scan].resample('1D').mean(numeric_only=True)[['rtd_mK', 'T_lag']].dropna()
kT, c0T = np.polyfit(day.T_lag, day.rtd_mK, 1); d['excess'] = d.rtd_mK - (c0T + kT * d.T_lag)
s = d.scan.astype(int).values; e = np.diff(np.r_[0, s, 0]); st, en = np.where(e == 1)[0], np.where(e == -1)[0]
nights = [d.index[a] for a, n in zip(st, en - st) if d.index[a].hour == 7 and 55 <= n <= 70 and d.index[a] < pd.Timestamp('2026-09-08')]
M = np.arange(-120, 181)
def stack(col):
    out = []
    for t0 in nights:
        v = d.loc[t0 - pd.Timedelta(minutes=120): t0 + pd.Timedelta(minutes=180), col].values
        if len(v) != len(M): continue
        ok = ((M < 0) | (M >= 90)) & np.isfinite(v)
        if ok.sum() > 100: out.append(v - np.polyval(np.polyfit(M[ok], v[ok], 2), M))
    return np.array(out)
A = stack('excess'); mu = np.nanmean(A, 0); se = np.nanstd(A, 0) / np.sqrt(len(A))
vpp_curve = np.nanmedian([d.loc[t0 - pd.Timedelta(minutes=120): t0 + pd.Timedelta(minutes=180)].vpp.values for t0 in nights
                          if len(d.loc[t0 - pd.Timedelta(minutes=120): t0 + pd.Timedelta(minutes=180)]) == len(M)], 0)
rise = np.nanmean(A[:, (M >= 62) & (M < 72)], 1) - np.nanmean(A[:, (M >= 25) & (M < 45)], 1)
print(f'{len(A)} nights; rise 25-45 -> 62-72 min: {np.nanmean(rise):+.3f} +/- {np.nanstd(rise)/np.sqrt(len(rise)):.3f} mK; peak {mu.max():.3f} mK at {M[np.argmax(mu)]} min')
# model through the same stacking
d['heat'] = K * low_pass(d.vpp.fillna(1.8).values ** PW, TAU)
Am = stack('heat'); mum = np.nanmean(Am, 0)

# ---- figure ----
fig = plt.figure(figsize=(COL2, 2.55))
gs = fig.add_gridspec(2, 3, height_ratios=[0.38, 1], width_ratios=[1, 1.25, 0.95], hspace=0.08, wspace=0.42, left=0.07, right=0.985, bottom=0.17, top=0.97)
a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0)
a0.plot(M, vpp_curve, color=C['ink'], lw=0.8, drawstyle='steps-post'); a0.set_ylabel(r'$V_\mathrm{pp}$ (V)', labelpad=2)
a0.set_ylim(-1, 16); a0.set_yticks([0, 13.5]); a0.set_yticklabels(['0', '13.5']); a0.tick_params(labelbottom=False)
for ax in (a0, a1): ax.axvspan(0, 61, color=C['light'], lw=0, zorder=0)
a1.fill_between(M, mu - se, mu + se, color=C['source'], alpha=0.25, lw=0)
a1.plot(M, mu, color=C['source'], lw=0.9, label=f'measured, {len(A)} nights')
a1.plot(M, mum, color=C['ink'], lw=0.8, ls=(0, (3, 1.5)), label='thermal model')
a1.axhline(0, color=C['grey'], lw=0.4)
a1.set_xlabel('minutes from scan start'); a1.set_ylabel('sample excess (mK)', labelpad=1); a1.set_xlim(-120, 180); a1.set_ylim(-0.18, 0.47)
a1.legend(loc='upper left', fontsize=6, handlelength=1.6, borderaxespad=0.2)
label(a0, '(a)', x=-0.2, y=1.3)

# (b) September
b0 = fig.add_subplot(gs[0, 1]); b1 = fig.add_subplot(gs[1, 1], sharex=b0)
z = w.loc['2026-09-06 07:00':'2026-09-14 19:00'].copy(); z.index = z.index - pd.Timedelta(hours=7)
b0.plot(z.index, z.vpp, color=C['ink'], lw=0.3); b0.set_ylabel(r'$V_\mathrm{pp}$ (V)', labelpad=2); b0.set_ylim(-2, 40); b0.set_yticks([0, 20, 38])
b0.tick_params(labelbottom=False)
b1.plot(z.index, z.excess.rolling(10, center=True).mean(), color=C['source'], lw=0.6, label='measured (10 min)')
b1.plot(z.index, z.heat, color=C['ink'], lw=0.9, ls=(0, (3, 1.5)), label=rf'model $\propto V_\mathrm{{pp}}^{{{PW:.2f}}}$, $\tau$ = {TAU/60:.1f} h')
b1.set_ylabel('sample excess (mK)', labelpad=1); b1.legend(loc='upper right', fontsize=6, handlelength=1.6, borderaxespad=0.2)
b1.set_ylim(-8, 52)
ticks = pd.to_datetime(['2026-09-07', '2026-09-09', '2026-09-11', '2026-09-13'])
b1.set_xticks(ticks); b1.set_xticklabels(['Sep 7', 'Sep 9', 'Sep 11', 'Sep 13']); b1.set_xlim(z.index[0], z.index[-1])
label(b0, '(b)', x=-0.15, y=1.3)

# (c) steady state
c = fig.add_subplot(gs[:, 2])
vv = np.logspace(np.log10(1), np.log10(40), 200)
J = np.c_[np.full_like(vv, 1 / K), np.log(vv)]; C2 = cov[:2, :2]          # error of log(K v^p)
sdl = np.sqrt(np.einsum('ij,jk,ik->i', J, C2, J))
c.fill_between(vv, K * vv ** PW * np.exp(-sdl), K * vv ** PW * np.exp(sdl), color=C['band2'], lw=0, alpha=0.7)
c.loglog(vv, K * vv ** PW, color=C['det'], lw=1.0)
for v, lab, fx, fy in ((1.8, 'operating\n1.8 V', 1.25, 0.12), (13.5, 'top nightly\nstep', 0.85, 0.06)):
    c.plot(v, K * v ** PW, 'o', ms=3, color=C['ink'])
    c.annotate(lab, (v, K * v ** PW), xytext=(v * fx, K * v ** PW * fy), fontsize=6, ha='left', va='center', color=C['ink'],
               arrowprops=dict(arrowstyle='-', lw=0.4, color=C['grey']))
# fine scan: effective amplitude (Vpp^p averaged over the scan) and its measured plateau
fz = w.loc['2026-09-10 08:30':'2026-09-11 20:20']
v_eff = np.nanmean(fz.vpp.values ** PW) ** (1 / PW); meas = fz.excess.mean()
c.plot(v_eff, meas, 's', ms=3.2, mfc='white', mec=C['source'], mew=0.9)
c.annotate('fine scan\n(measured)', (v_eff, meas), xytext=(v_eff * 0.11, meas * 2.6), fontsize=6, color=C['source'], va='center',
           arrowprops=dict(arrowstyle='-', lw=0.4, color=C['grey']))
print(f'fine scan: V_eff {v_eff:.1f} V, measured mean excess {meas:.1f} mK, model steady {K*v_eff**PW:.1f} mK')
c.set_xlabel(r'drive amplitude $V_\mathrm{pp}$ (V)'); c.set_ylabel('steady-state excess (mK)', labelpad=1)
c.set_xlim(1, 40); c.set_ylim(1e-3, 300)
label(c, '(c)', x=-0.2, y=1.0)
save(fig, OUT)
