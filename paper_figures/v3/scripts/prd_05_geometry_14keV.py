"""PRD Fig. 5 (chain step 04): 14.4 keV resonant-line amplitude (step-03 per-pixel amplitude s / 122 keV efficiency, pile-up
corrected) and its fit with the Au edge on the sample (edge position, tilt, sample height d_sa, Au absorption) on the geometry of step 02.
Same layout as Fig. 4; the Au edge projected on the detector is drawn dashed and the Au side of the edge shaded in the column marginal.
The 14 keV data map is rebuilt from the saved step-02/03/01b products with the code of notebook 04 (cells 0-3, no fit, nothing written)."""
import json, numpy as np, pandas as pd
from prd_00_common import REPO, OD, OUTD
import prd_04_geometry_122keV as P4
cells = [''.join(c['source']) for c in json.load(open(REPO + '/complete_analysis_v3/04_geometry_14keV.ipynb'))['cells'] if c['cell_type'] == 'code']
ns = {}
exec(cells[0], ns); exec('\n'.join(l for l in cells[1].splitlines() if 'figure_saver' not in l), ns); exec(cells[2], ns)
exec(cells[3].split('t0 = time.time()')[0], ns)
G4 = pd.read_pickle(OD + '04_geometry_14keV.pkl'); F = G4['fit_14keV']; q, e = F['p'], F['err']
names = ['A', 'x_e', 'phi_e', 'd_sa', 'gold_abs', 'g1', 'g2', 'n']; pv = [float(q[n]) for n in names]
V, D14, X, Y, GEO = ns['VALID'], ns['D14'], ns['X'], ns['Y'], ns['GEO']
MOD = np.full(V.shape, np.nan); MOD[V] = ns['model14'](pv, V)
assert np.allclose(X, P4.X) and np.allclose(Y, P4.Y)
SQUARE = V & (np.abs(X) < 15) & (np.abs(Y) < 15)
med = np.nanmedian(D14[SQUARE]); dat = np.where(V, D14, np.nan) / med; mod = MOD / med; res = dat / mod
chk = np.sqrt(np.nanmean((res[SQUARE] - 1) ** 2)) * 100
print(f"rms in square {chk:.2f}% (saved {F['rms_pct']:.2f}%), chi2/dof {F['chi2_dof']:.1f}, median s {med:.4g}")
src = (GEO['x_s'], GEO['y_s']); k = GEO['d_sd'] / q['d_sa']
cy = np.linspace(-30, 30, 50); cx = q['x_e'] + cy * np.tan(np.deg2rad(q['phi_e']))
edge = (src[0] + (cx - src[0]) * k, src[1] + (cy - src[1]) * k); x0 = float(np.interp(0, edge[1], edge[0]))
P4.V = V
import matplotlib.pyplot as plt; plt.rcParams['axes.titleweight'] = 'normal'; P4.setup()
annot = (f"Au edge (sample) {q['x_e']:+.3f} mm, {q['phi_e']:+.2f}$^\\circ$\n$d_{{sa}}$ = {q['d_sa']:.2f} $\\pm$ {e['d_sa']:.2f} mm\n"
         f"Au absorption {100 * q['gold_abs']:.2f}%\n$\\chi^2/\\nu$ = {F['chi2_dof']:.0f}, rms {F['rms_pct']:.2f}%")
P4.draw(dat, mod, res, src, OUTD + 'prd_05_geometry_14keV', lim=(0.4, 1.3), annot=annot, edge=edge, edge_x0=x0, ylim_f=(-3, 5.6))
