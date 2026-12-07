"""How are the tiles weighted in the Fig. 3(b) fit, and should they be?  (Lorenzo, 2026-12-04)

Twice over, by counts.  Each column mean is the inverse-variance weighted mean of
its 6 PSF tiles with sigma_tile ~ 1/sqrt(N_pixels), so a tile enters in proportion
to its counts; then the 7 columns enter the step fit c + Dg F with 1/sigma_col^2,
again proportional to counts.  Both published errors are reproduced here from the
42 exported tile values, which confirms the chain: the step fit's bootstrap gives
1.389 against the published 1.388, and the half-vs-half difference gives 1.276
against the published 1.274.

Formally the weighting is wrong.  Counting weights are minimum variance only when
the counting error is the whole error, and it is not: the 7 columns scatter 2.4x
their quoted errors (chi2/dof = 8.2 over the 7 points), and the background rms per
tile is 3.93 frac17 against a counting error of 1.31.  The minimum-variance weight
is 1/(sigma_count^2 + sigma_bg^2), which with sigma_bg dominating is nearly flat.

Doing it formally right makes the fit slightly WORSE, and not by accident: the
clipped outer ring of tiles has the fewest pixels and also the most background
(rms 4.54 against 3.35 in the interior), so counting weights down-weight those
tiles for the wrong reason but in the right direction.

What the weighting does move is the central value, by about half an error bar, and
that is the result worth looking at.  Sign convention: Dg multiplies the gold-
covered fraction F, so bare - Au = -Dg, matching \\dEfitFrac.

Run from paper_figures/v3:  python scripts/study_fit_weights.py
"""
import pickle

import numpy as np

F17 = 1e-17
EV_PER_F17 = 1.4400           # bare - Au: 1 frac17 = 1.44e-13 eV
NBOOT = 20000
NCOL, NROW = 7, 6
BLOCK_OF_COL = np.array([0, 1, 2, 2, 3, 4, 5])      # columns 2 and 3 are one tile


def load(d='figure_data/prl_fig3'):
    m = pickle.load(open(f'{d}/a_delta_map.pkl', 'rb'))
    b = pickle.load(open(f'{d}/b_marginal.pkl', 'rb'))
    col = np.tile(np.arange(NCOL), NROW)
    row = np.repeat(np.arange(NROW), NCOL)
    return dict(
        f=m['frac'] / F17, e=m['err_frac'] / F17, npix=m['n_pixels'], col=col, row=row,
        blk=row * 6 + BLOCK_OF_COL[col],
        bare=np.array([True] * 3 + [False] * 4)[col],
        F=np.interp((b['p_lo'] + b['p_hi']) / 2, b['fit_p'], b['fit_F']),
        pub=b,
    )


def columns(T, idx, w_tile):
    """(F, mean, counting error) per column present in idx, tiles weighted by w_tile."""
    out = []
    for c in range(NCOL):
        k = idx[T['col'][idx] == c]
        if not len(k):
            continue
        w = w_tile[k]
        out.append((T['F'][c], (T['f'][k] * w).sum() / w.sum(),
                    np.sqrt((w ** 2 * T['e'][k] ** 2).sum()) / w.sum()))
    return tuple(np.array(a) for a in zip(*out))


def step_fit(Fc, v, w):
    """Dg of the weighted least squares fit v = c + Dg F."""
    Fb, vb = (Fc * w).sum() / w.sum(), (v * w).sum() / w.sum()
    return (w * (Fc - Fb) * (v - vb)).sum() / (w * (Fc - Fb) ** 2).sum()


def half_diff(T, idx, w_tile):
    """<d>_bare - <d>_Au over the tiles in idx."""
    out = []
    for m in (T['bare'][idx], ~T['bare'][idx]):
        k, w = idx[m], w_tile[idx][m]
        out.append((T['f'][k] * w).sum() / w.sum())
    return out[0] - out[1]


def bootstrap(T, est, n=NBOOT, seed=1):
    """Block bootstrap over the 36 PSF tiles."""
    grp = [np.where(T['blk'] == k)[0] for k in range(36)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = np.concatenate([grp[k] for k in rng.integers(0, 36, 36)])
        v = est(i)
        if np.isfinite(v):
            out.append(v)
    return float(np.std(out))


def main():
    T = load()
    sig_bg = np.sqrt(T['f'].var() - (T['e'] ** 2).mean())
    ev = lambda x: x * EV_PER_F17

    # the published fit against its own counting errors
    b = T['pub']
    c0 = -b['dg_frac17'] * b['fit_Fbar']
    r = (b['p_frac17'] - (c0 + b['dg_frac17'] * T['F'])) / b['p_err17']
    print(f'published columns: residuals / counting error {np.round(r, 2)}')
    print(f'  chi2/dof over the 7 points = {(r ** 2).sum() / 5:.2f}, so they scatter '
          f'{np.sqrt((r ** 2).mean()):.2f}x their quoted errors')
    print(f'  background rms per tile {sig_bg:.2f} frac17 against counting {T["e"].mean():.2f}\n')

    schemes = [('counting only (published)', lambda s: 1 / s ** 2),
               ('counting + background   ', lambda s: 1 / (s ** 2 + sig_bg ** 2 / NROW)),
               ('flat                    ', lambda s: np.ones_like(s))]
    print(f"{'weighting':26s}{'fit, bare - Au':>26s}{'half vs half':>26s}   (1e-13 eV)")
    for name, wf in schemes:
        wt = wf(T['e'])

        def fit(i):
            Fc, v, sc = columns(T, i, wt)
            return -step_fit(Fc, v, wf(sc)) if len(Fc) > 3 else np.nan

        allk = np.arange(len(T['f']))
        d_fit, s_fit = fit(allk), bootstrap(T, fit)
        d_hlf = half_diff(T, allk, wt)
        s_hlf = bootstrap(T, lambda i: half_diff(T, i, wt))
        print(f'{name:26s}{ev(d_fit):+10.2f} +/- {ev(s_fit):<11.2f}{ev(d_hlf):+10.2f} +/- {ev(s_hlf):<11.2f}')

    print('\nbackground by tile class (why counting weights are accidentally near optimal):')
    edge = (T['row'] == 0) | (T['row'] == NROW - 1) | (T['col'] == 0) | (T['col'] == NCOL - 1)
    for lab, k in [('outer ring, clipped', edge & (T['npix'] > 900)),
                   ('interior          ', ~edge & (T['npix'] > 900)),
                   ('edge slivers      ', T['npix'] < 900)]:
        bg = np.sqrt(max((T['f'][k] ** 2).mean() - (T['e'][k] ** 2).mean(), 0))
        print(f'  {lab}  n={k.sum():2d}  {T["npix"][k].mean():6.0f} px  '
              f'counting {T["e"][k].mean():.2f}  background {bg:.2f} frac17')


if __name__ == '__main__':
    main()
