"""Export the plotted data of PRD Figs. 30, 31, 40 (temperature / drive heating / environment) to figure_data/.
Figs. 32 (RTD bridges) and 33 (technical scheme) are drawn vectors (sketches_prd_d.py); only their facts are dumped.
Computation copied from prd_30_temperature_stability.py, prd_31_drive_heating.py, prd_40_environment.py.
Input: processed_data/slow_control_minutes_20260401_20260915.pkl (minute means of science_run1; TIME = local + 7 h)."""
import numpy as np, pandas as pd
from scipy.signal import lfilter
from scipy.optimize import least_squares
from figkit import dump
PD = '/home/analysis/mossbauer_analysis/processed_data'
K_PER_V = 4 / (0.00385 * 2.0)                    # RTD quarter bridge, 1.925 mV/K -> 519.5 K/V
MAIN = ('2026-04-03', '2026-09-08 23:59'); GAP = ('2026-04-24', '2026-04-28 23:59')
RAW = pd.read_pickle(f'{PD}/slow_control_minutes_20260401_20260915.pkl')

# ======================= prd_30: daily means, operating minutes, local days =======================
d = RAW.copy(); d['local'] = d.minute - pd.Timedelta(hours=7); d = d.set_index('local').asfreq('1min')
d['sample_mK'] = d.rtd_abs_demod * K_PER_V * 1e3
d['scan'] = ((d.vpp_min < 1.79) | (d.vpp_max > 1.81) | (d.sp_abs_min < 1e-9)).fillna(True)
op = d[~d.scan]
dm, ds, dn = op.resample('1D').mean(numeric_only=True), op.resample('1D').std(numeric_only=True), op.resample('1D').size()
ok = dn > 600; dm, ds = dm[ok], ds[ok]
for key, col, scale, name in (('a_chamber', 'T', 1.0, 'chamber $T$'), ('b_room', 'T_room', 1.0, 'room $T$'),
                              ('c_camera', 'T_cam', 1.0, r'camera $T_\mathrm{cam}$'), ('d_sample', 'sample_mK', 1e-3, 'sample (RTD)')):
    m, s = dm[col] * scale, ds[col] * scale; sel = (m.index >= MAIN[0]) & (m.index <= MAIN[1]); ref = float(m[sel].mean())
    y, e = (m - ref) * 1e3, s * 1e3
    dump('prd_30_temperature_stability', key, day=m.index.values, mean_mK=y.values, sd_mK=e.values, period_mean_C=ref, name=name,
         main=MAIN, gap=GAP, day_to_day_rms_mK=float(y[sel].std()), median_daily_sd_mK=float(e[sel].median()),
         note='daily mean minus the Apr 3 - Sep 8 mean (line) +/- daily sd of the minute means (band); operating minutes only '
              '(Vpp 1.8 V, slow-piezo current on); local days; sample = absolute RTD channel x 519.5 K/V')

# ======================= prd_31: drive heating =======================
def low_pass(x, tau_min):
    a = np.exp(-1 / tau_min); y, _ = lfilter([1 - a], [1, -a], x, zi=[a * x[0]]); return y
d = RAW.set_index('minute').asfreq('1min')                      # TIME axis (local + 7 h) for the fit; shifted for display
d['rtd_mK'] = d.rtd_abs_demod * K_PER_V * 1e3
d['scan'] = ((d.vpp_min < 1.79) | (d.vpp_max > 1.81) | (d.sp_abs_min < 1e-9)).fillna(False)
w = d.loc['2026-08-20':'2026-09-15'].copy()
VV = w.vpp.fillna(1.8).values; T = w['T'].interpolate(limit_direction='both').values; y = w.rtd_mK.interpolate(limit_direction='both').values
tt = np.arange(len(y)) / len(y); TL = low_pass(T, 130.0)
def model(p):
    k, pw, tau, b, c0, c1 = p; return c0 + c1 * tt + b * TL + k * low_pass(VV ** pw, tau)
fit = least_squares(lambda p: (model(p) - y)[::5], [0.005, 2.7, 190, 280, y.mean() - 280 * T.mean(), 0], x_scale=[0.005, 0.3, 100, 100, 1000, 10],
                    bounds=([0, 0.5, 5, 0, -1e7, -1e5], [10, 5, 3000, 2000, 1e7, 1e5]))
K, PW, TAU, B, C0, C1 = fit.x
cov = np.linalg.pinv(fit.jac.T @ fit.jac) * np.mean(fit.fun ** 2); r = fit.fun; rho = np.corrcoef(r[:-1], r[1:])[0, 1]; cov *= (1 + rho) / (1 - rho)
sig_white = np.nanstd(np.diff(y)) / np.sqrt(2)                   # minute-to-minute (white) noise of the reading
nu = len(r) - 6; chi2nu = float(np.sum(r ** 2) / sig_white ** 2 / nu)
w['excess'] = y - (C0 + C1 * tt + B * TL); w['heat'] = K * low_pass(VV ** PW, TAU)
print(f'thermal model: p {PW:.2f}, tau {TAU:.0f} min, chi2/nu {chi2nu:.1f} (white noise {sig_white:.3f} mK)')
d['T_lag'] = low_pass(d['T'].interpolate(limit_direction='both').values, 130.0)
day = d[~d.scan].resample('1D').mean(numeric_only=True)[['rtd_mK', 'T_lag']].dropna()
kT, c0T = np.polyfit(day.T_lag, day.rtd_mK, 1); d['excess'] = d.rtd_mK - (c0T + kT * d.T_lag)
d['heat'] = K * low_pass(d.vpp.fillna(1.8).values ** PW, TAU)
s_ = d.scan.astype(int).values; e_ = np.diff(np.r_[0, s_, 0]); st, en = np.where(e_ == 1)[0], np.where(e_ == -1)[0]
nights = [d.index[a] for a, n in zip(st, en - st) if d.index[a].hour == 7 and 55 <= n <= 70 and d.index[a] < pd.Timestamp('2026-09-08')]
M = np.arange(-120, 181)
def stack(col):
    out = []
    for t0 in nights:
        v = d.loc[t0 - pd.Timedelta(minutes=120): t0 + pd.Timedelta(minutes=180), col].values
        if len(v) != len(M): continue
        okk = ((M < 0) | (M >= 90)) & np.isfinite(v)
        if okk.sum() > 100: out.append(v - np.polyval(np.polyfit(M[okk], v[okk], 2), M))
    return np.array(out)
A = stack('excess'); Am = stack('heat')
vpp_curve = np.nanmedian([d.loc[t0 - pd.Timedelta(minutes=120): t0 + pd.Timedelta(minutes=180)].vpp.values for t0 in nights
                          if len(d.loc[t0 - pd.Timedelta(minutes=120): t0 + pd.Timedelta(minutes=180)]) == len(M)], 0)
rise = np.nanmean(A[:, (M >= 62) & (M < 72)], 1) - np.nanmean(A[:, (M >= 25) & (M < 45)], 1)
dump('prd_31_drive_heating', 'a_nightly', minutes=M, mean_mK=np.nanmean(A, 0), sem_mK=np.nanstd(A, 0) / np.sqrt(len(A)), model_mK=np.nanmean(Am, 0),
     vpp=vpp_curve, n_nights=len(A), rise_mK=float(np.nanmean(rise)), rise_err_mK=float(np.nanstd(rise) / np.sqrt(len(rise))), scan_minutes=(0, 61),
     note='158 nightly scans aligned on the scan start; quadratic baseline from -120..0 and 90..180 min removed (model treated the same); '
          'sample excess = RTD (1.925 mV/K) minus the part following the chamber T (0.28 K/K, 130 min lag)')
z = w.loc['2026-09-06 07:00':'2026-09-14 19:00']
dump('prd_31_drive_heating', 'b_september', time=(z.index - pd.Timedelta(hours=7)).values, vpp=z.vpp.values, excess_10min_mK=z.excess.rolling(10, center=True).mean().values,
     model_mK=z.heat.values, power=PW, power_err=float(np.sqrt(cov[1, 1])), tau_min=TAU, tau_err_min=float(np.sqrt(cov[2, 2])), chi2_nu=chi2nu, nu=nu,
     residual_sd_mK=float(np.std(r)), note='local time; thermal model c0 + c1 t + b T_lag + k lowpass(Vpp^p, tau) fitted Aug 20 - Sep 15 on the bridge-calibrated '
     'reading; chi2/nu against the minute-to-minute white noise (residual is dominated by slow drifts); Sep 13 spike with the drive parked not explained')
vv = np.logspace(0, np.log10(40), 200); J = np.c_[np.full_like(vv, 1 / K), np.log(vv)]; sdl = np.sqrt(np.einsum('ij,jk,ik->i', J, cov[:2, :2], J))
fz = w.loc['2026-09-10 08:30':'2026-09-11 20:20']; v_eff = float(np.nanmean(fz.vpp.values ** PW) ** (1 / PW))
dump('prd_31_drive_heating', 'c_steady_state', vpp=vv, excess_mK=K * vv ** PW, lo_mK=K * vv ** PW * np.exp(-sdl), hi_mK=K * vv ** PW * np.exp(sdl),
     points=dict(operating=(1.8, K * 1.8 ** PW), top_nightly=(13.5, K * 13.5 ** PW)), fine_scan=(v_eff, float(fz.excess.mean())),
     note='steady state k Vpp^p of the thermal model, band 1 sigma (autocorrelation-inflated); fine scan: effective amplitude (mean Vpp^p)^(1/p), measured mean excess')

# ======================= prd_32, prd_33: drawn, facts only =======================
dump('prd_32_rtd_bridge', 'facts', alpha_per_K=0.00385, v_exc_V=2.0, mV_per_K=1.925, reversal_s=21,
     note='quarter bridge dV = alpha V_exc dT / 4 (thermal.ipynb V2T); outputs rtd_abs / rtd_diff demodulated (V+ - V-)/2; component values undocumented')
dump('prd_33_technical_scheme', 'facts', note='drawn; facts from CLAUDE.md, thermal.ipynb, mossbauer_analysis/sql.py, prl sketches')

# ======================= prd_40: environment and drive monitors =======================
e = RAW.copy(); e['t'] = pd.to_datetime(e['minute']) - pd.Timedelta(hours=7); e = e.set_index('t').loc['2026-04-03':'2026-09-08']
e = e[(e.vpp_min > 1.79) & (e.vpp_max < 1.81) & (e.sp_abs_min > 1e-9)]
rows = [('a_room_T', 'T_room', 'room $T$ (°C)', 'grey', 1), ('b_chamber_T', 'T', 'chamber $T$ (°C)', 'hopg', 1),
        ('c_room_H', 'H_room', 'room humidity (%)', '#7f6a93', 1), ('d_H', 'H', 'humidity $H$ (%)', '#9b59b6', 1),
        ('e_pressure', 'P', 'pressure (hPa)', 'cu', 1), ('f_slow_piezo', 'sp_abs', r'slow-piezo $|I|$ (nA)', 'det', 1e9),
        ('g_lockin_A', 'A', r'drive lock-in $A$ / median', 'source', None)]
for key, c, lab, col, sc in rows:
    x = e[c].astype(float); x = x / x.median() if sc is None else x * sc
    g = x.resample('1D'); m, lo, hi = g.mean(), g.quantile(0.05), g.quantile(0.95)
    dump('prd_40_environment', key, day=m.index.values, mean=m.values, q05=lo.values, q95=hi.values, label=lab, color=col, gap=('2026-04-24', '2026-04-29'),
         note='daily mean (line) and daily 5-95 % range (band) of the minute means, operating minutes only, local days')
