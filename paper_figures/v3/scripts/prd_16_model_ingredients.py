"""PRD Fig. 16: ingredients of the measurement model. (a) intrinsic transmission T0(v) of the Fe-57 absorber for the Co-57:alpha-Fe
source (autocorrelation of the two sextets; 605 nm and the 03c base width), (b) the 200 Hz drive and the 1.6 ms exposure centred on the
velocity maximum, (c) the transmission against the drive amplitude, at constant velocity and averaged over the exposure (+ smear)."""
import sys, numpy as np, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri
from style import setup, C, COL2, label, save
from prd_10_common import CH, P03C, R03C
from utility.measurement_model import load_T0_grid
setup()
v, TG, T0 = load_T0_grid(CH.T0_WIDE); dv = v[1] - v[0]
T0b = gaussian_filter1d(T0, P03C['b'] / dv, axis=1, mode='nearest')
row = lambda t: np.array([np.interp(t, TG, T0b[:, i]) for i in range(v.size)])
T605 = row(605.0)
M = __import__('pandas').read_pickle(CH.OUT['model'])['meta']; F, TAU = M['drive_hz'], M['exposure_s']
half = np.pi * F * TAU                                                     # half the exposure in drive phase (rad)
w = np.linspace(-half, half, 101)
# exposure average (+ velocity-dependent smear of the 03c fit) at drive amplitude U
Z = ndtri((np.arange(41) + 0.5) / 41)
def averaged(U, smear=True):
    out = np.array([np.interp(u * np.cos(w), v, T605).mean() for u in U])
    if smear:
        out = np.array([np.interp(u * (1 + P03C['smear'] * u ** 2 * Z), U, out).mean() if u else out[i] for i, u in enumerate(U)])
    return out
U = np.linspace(0, 6, 1201); Tc = np.interp(U, v, T605); Ta = averaged(U, False); Ts = averaged(U, True)
print('exposure half phase', half, 'rad; min velocity in window', np.cos(half))

fig = plt.figure(figsize=(COL2, 2.25))
a = fig.add_axes([0.06, 0.17, 0.36, 0.78])
for t, ls, col in ((400, (0, (3, 1.5)), C['grey']), (605, '-', C['ink']), (800, (0, (1, 1)), C['grey'])):
    a.plot(v, row(t), ls=ls, color=col, lw=0.8 if t == 605 else 0.7, label=f'{t} nm')
a.set_xlim(-7, 7); a.set_xlabel('source-absorber velocity (mm/s)', labelpad=1); a.set_ylabel('transmission $T_0$')
a.legend(loc='lower left', fontsize=6, handlelength=1.8)
label(a, '(a)', x=-0.12, y=1.0)

b = fig.add_axes([0.50, 0.17, 0.19, 0.78])
t = np.linspace(-5e-3, 5e-3, 1000); ph = 2 * np.pi * F * t
for t0, col, nm in ((0.0, C['fw'], 'fw'), (2.5, C['bw'], 'bw'), (-2.5, C['bw'], 'bw')):
    b.axvspan(t0 - TAU / 2 * 1e3, t0 + TAU / 2 * 1e3, color=col, alpha=0.15, lw=0, zorder=0)
    b.text(t0, 1.12 if nm == 'fw' else -1.3, nm, ha='center', fontsize=6, color=col)
b.plot(t * 1e3, np.cos(ph), color=C['ink'], lw=0.8)
b.annotate('', xy=(-0.8, 0.2), xytext=(0.8, 0.2), arrowprops=dict(arrowstyle='<->', lw=0.5, color=C['ink']))
b.text(0, 0.27, '1.6 ms', ha='center', fontsize=5.8)
b.set_xlabel('time (ms)', labelpad=1); b.set_ylabel('velocity / amplitude', labelpad=1); b.set_ylim(-1.45, 1.3); b.set_xlim(-5, 5)
label(b, '(b)', x=-0.2, y=1.0)

c = fig.add_axes([0.79, 0.17, 0.20, 0.78])
c.plot(U, Tc, color=C['grey'], lw=0.8, label='constant velocity')
c.plot(U, Ta, color=C['det'], lw=0.8, label='exposure average')
c.plot(U, Ts, color=C['fit'], lw=0.8, ls=(0, (3, 1.5)), label='+ smear')
c.set_xlim(0, 5); c.set_xlabel('drive amplitude (mm/s)', labelpad=1); c.set_ylabel('$T$', labelpad=1)
c.legend(loc='lower right', fontsize=5.8, handlelength=1.6)
label(c, '(c)', x=-0.2, y=1.0)
from style import save as _s
save(fig, CH.REPO_ROOT.as_posix() + '/paper_figures/v3/prd/prd_16_model_ingredients' if hasattr(CH, 'REPO_ROOT') else '/home/analysis/mossbauer_analysis/paper_figures/v3/prd/prd_16_model_ingredients')
i = np.argmin(Tc); print('depth const', 1 - Tc.min() / Tc[-1], 'avg', 1 - Ta.min() / Ta[-1], 'half-width const vs avg', np.interp((Tc.min() + Tc[U > 1].max()) / 2, Tc[:300], U[:300]), np.interp((Ta.min() + Ta[U > 1].max()) / 2, Ta[:300], U[:300]))
