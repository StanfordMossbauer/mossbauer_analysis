"""Shared helpers of the PRD figures 10-16 (no figure of its own): fit units (pixels or g x g tiles) of the fine big scan with the
step-03c model.  The shared parameters of the 03c joint fit (curvature, fw/bw scale, velocity offset, line centre, smear, base width,
dilution) and the held calibration (alpha, f_x, f_y, D) are used as they are; per unit only the amplitude s (linear) and the Fe
thickness factor tau are fitted (k = 1, as in v2).  A tile is the exact sum of its pixels (counts summed, model = count-weighted sum
of the pixel models, load_inputs(group=g) of complete_analysis_v3/tools/joint_pixel_fit.py)."""
import sys, numpy as np, pandas as pd
REPO = '/home/analysis/mossbauer_analysis'; sys.path[:0] = [REPO, REPO + '/complete_analysis_v3', REPO + '/complete_analysis_v3/tools']
import chain as CH
from joint_pixel_fit import load_inputs, Model, linear_s
OD = REPO + '/processed_data/complete_analysis_v3/'
OUTD = REPO + '/paper_figures/v3/prd/'
R03C = pd.read_pickle(OD + '03c_joint_pixel_fit.pkl'); P03C = dict(R03C['shared']['value'])
UNIT_KEYS = ('iy', 'ix', 'x', 'y', 'xc', 'yc', 'pw', 'bg', 'rate', 'var', 'tau0', 'k0')


def load_group(group):
    I = load_inputs(slice(None), slice(None), group)
    I['npix'] = (I['pw'] > 0).sum(1)
    return I


def pick(I, sel):
    J = dict(I)
    for k in UNIT_KEYS + ('npix',):
        J[k] = I[k][sel]
    return J


def nearest_units(I, targets_mm, full=True):
    ok = (I['npix'] == I['group'] ** 2) if full else np.ones(I['iy'].size, bool)
    xc, yc = I['xc'] * 1e3, I['yc'] * 1e3
    return np.array([np.where(ok, np.hypot(xc - x, yc - y), np.inf).argmin() for x, y in targets_mm])


def fit_units(J, p=P03C, taus=np.arange(0.55, 1.45, 0.02)):
    """Per unit: tau on a grid (s linear at each), parabola at the minimum, final model; chi2/nu with nu = points - 2."""
    M = Model(J); n = J['iy'].size; sl = slice(0, n); keep = J['keep']; d = p['dilution']
    chi = np.empty((taus.size, n))
    for a, t in enumerate(taus):
        T = M.T(p, np.full(n, t), np.ones(n), sl); s, c = linear_s(T, d, J['rate'], J['var'], keep, J['bg'])
        chi[a] = (keep * (J['rate'] - s[:, None] * T - c[:, None] - J['bg'][:, None]) ** 2 / J['var']).sum(1)
    j = np.clip(chi.argmin(0), 1, taus.size - 2); dt = taus[1] - taus[0]; ar = np.arange(n)
    y0, y1, y2 = chi[j - 1, ar], chi[j, ar], chi[j + 1, ar]; cur = y0 - 2 * y1 + y2
    tau = taus[j] + 0.5 * dt * (y0 - y2) / np.where(cur > 0, cur, np.inf)
    T = M.T(p, tau, np.ones(n), sl); s, c = linear_s(T, d, J['rate'], J['var'], keep, J['bg'])
    mod = s[:, None] * T + c[:, None] + J['bg'][:, None]
    nu = int(keep.sum()) - 2
    chi2 = (keep * (J['rate'] - mod) ** 2 / J['var']).sum(1)
    vt = np.concatenate([M.true_velocity(J['v_drive'], p), M.true_velocity(-J['v_drive'], p)])
    g = (M.g * M.wq).sum(1) / M.wq.sum(1)
    return dict(M=M, tau=tau, s=s, c=c, model=mod, chi2_dof=chi2 / nu, nu=nu, vt=vt, g=g, keep=keep, T=T)
