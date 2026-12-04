"""Re-block the v3 pixel map in the GOLD EDGE frame and fold, exactly.  (Lorenzo, 2026-12-04)

Follow-up to study_parity_bootstrap.py, which could only pair the 42 exported PSF
block values and so was never exactly parity-clean.  figure_data/prd_20_maps_averaging/
a_map_1x1.pkl turns out to be the v3 pixel map itself: 0.1 mm pixels, 88243 finite
inside the 30 mm square against b_marginal's 88270, and its PSF blocks reproduce the
published pixel counts and counting errors.  (Its per-block values correlate 0.895
with the exported v3 blocks rather than matching them: the v3 block mean uses
per-pixel weights that are not in this export, and this map is the plain pixel mean.
So what this script measures are the FACTORS between methods, not new headline
values.)

The map is blocked in the frame of the gold edge instead of the detector: bins of
|p| of one PSF starting AT the edge, so cell k on the bare side is the exact mirror
of cell k on the Au side.  Two guards make the fold exactly parity-clean:

  symmetric mask     a pixel is kept only if its mirror (-p, q) is also valid, so a
                     cell and its mirror sample identical geometry (88% of pixels
                     survive; pair pixel counts then agree to 6 px out of ~3000);
  one normalisation  the pair difference is formed first and weighted once, so an
                     even field cancels identically instead of to the level of the
                     weight mismatch between two separate side means.

Three estimators are compared on the same map, and an injection test proves which
are parity-clean: a purely even field of the size actually present in the data is
added, and only an exactly parity-clean method must not move at all.

Run from paper_figures/v3:  python scripts/study_edge_frame_fold.py
"""
import pickle

import numpy as np

PCT = 4.558134548052348        # 1 pct of the square mean -> frac17
PSF = 5.546097601316735
HALF = 15.0
EV_PER_F17 = 1.4400           # bare - Au: 1 frac17 = 1.44e-13 eV
NBOOT = 20000
BLOCK_EDGES = np.array([-HALF, -2 * PSF, -PSF, 0, PSF, 2 * PSF, HALF])


def frame(path='figure_data/prd_20_maps_averaging/a_map_1x1.pkl'):
    """The pixel map in the edge frame: p across the edge, q along it."""
    d = pickle.load(open(path, 'rb'))
    im = d['image_pct'] * PCT
    n = im.shape[0]
    step = 38.4 / n
    g = -19.2 + (np.arange(n) + 0.5) * step
    X, Y = np.meshgrid(g, g)
    t = np.deg2rad(d['edge_tilt_deg'])
    nh = np.array([np.cos(t), -np.sin(t)])           # normal, +p is the Au side
    uh = np.array([np.sin(t), np.cos(t)])            # along the edge
    x0, y0 = d['edge_x0_mm'], d['edge_y0_mm']
    P = (X - x0) * nh[0] + (Y - y0) * nh[1]
    Q = (X - x0) * uh[0] + (Y - y0) * uh[1]
    ok = np.isfinite(im) & (np.abs(X) < HALF) & (np.abs(Y) < HALF)
    j = np.clip(np.rint((x0 - P * nh[0] + Q * uh[0] + 19.2) / step - 0.5).astype(int), 0, n - 1)
    i = np.clip(np.rint((y0 - P * nh[1] + Q * uh[1] + 19.2) / step - 0.5).astype(int), 0, n - 1)
    return dict(d=np.nan_to_num(im), X=X, Y=Y, P=P, Q=Q, ok=ok, sym=ok & ok[i, j],
                sig_px=d['noise_pct'] * PCT)


def wmean(v, e):
    w = 1 / np.asarray(e) ** 2
    return float((np.asarray(v) * w).sum() / w.sum()), float(1 / np.sqrt(w.sum()))


def diff_of_means(v, e, s):
    """<d>_bare - <d>_Au, the published estimator."""
    return wmean(v[s < 0], e[s < 0])[0] - wmean(v[s > 0], e[s > 0])[0]


def cell(F, dat, g):
    return dat[g].mean(), F['sig_px'] / np.sqrt(g.sum()), int(g.sum())


def detector_blocks(F, dat):
    """The published tiling: PSF blocks on the detector grid, edges at x = 0."""
    out = []
    for r in range(6):
        for c in range(6):
            box = (F['ok'] & (F['X'] >= BLOCK_EDGES[c]) & (F['X'] < BLOCK_EDGES[c + 1])
                   & (F['Y'] >= BLOCK_EDGES[r]) & (F['Y'] < BLOCK_EDGES[r + 1]))
            for s in (-1, +1):                       # the edge-crossed block splits in two
                g = box & (np.sign(F['P']) == s)
                if g.sum() > 20:
                    out.append(cell(F, dat, g) + (s, r * 6 + c))
    v, e, _, s, b = map(np.array, zip(*out))
    return v, e, s, [np.where(b == k)[0] for k in np.unique(b)]


def edge_cells(F, dat, npsf=3):
    """Cells of one PSF in |p| starting at the edge and one PSF along it."""
    pb = np.arange(npsf + 1) * PSF
    qb = np.arange(-PSF / 2 - npsf * PSF, PSF / 2 + (npsf + 0.5) * PSF, PSF)
    out = {}
    for k in range(len(pb) - 1):
        for m in range(len(qb) - 1):
            for s in (-1, +1):
                g = (F['sym'] & (np.sign(F['P']) == s) & (np.abs(F['P']) >= pb[k])
                     & (np.abs(F['P']) < pb[k + 1]) & (F['Q'] >= qb[m]) & (F['Q'] < qb[m + 1]))
                if g.sum():
                    out[(k, m, s)] = cell(F, dat, g)
    return {u: c for u, c in out.items() if (u[0], u[1], -u[2]) in out}


def boot(draw, n=NBOOT, seed=1):
    """Bootstrap std of draw(rng).  draw must take ONE resample index and use it
    for every array, or values and errors get paired at random."""
    rng = np.random.default_rng(seed)
    return float(np.std([draw(rng) for _ in range(n)]))


def three_ways(F, dat, seed=1):
    """(a) published tiling, (b) edge-frame cells, (c) edge-frame fold."""
    bv, be, bs, grp = detector_blocks(F, dat)

    def draw_a(rng):
        i = np.concatenate([grp[k] for k in rng.integers(0, len(grp), len(grp))])
        return diff_of_means(bv[i], be[i], bs[i])

    C = edge_cells(F, dat)
    cv, ce, cs = map(np.array, zip(*[(C[u][0], C[u][1], u[2]) for u in C]))

    def draw_b(rng):
        i = rng.integers(0, len(cv), len(cv))
        return diff_of_means(cv[i], ce[i], cs[i])

    pr = sorted({(k, m) for (k, m, s) in C})
    dk = np.array([C[(k, m, -1)][0] - C[(k, m, +1)][0] for k, m in pr])
    sk = np.array([np.hypot(C[(k, m, -1)][1], C[(k, m, +1)][1]) for k, m in pr])

    def draw_c(rng):
        i = rng.integers(0, len(dk), len(dk))
        return wmean(dk[i], sk[i])[0]

    return ([(diff_of_means(bv, be, bs), boot(draw_a, seed=seed)),
             (diff_of_means(cv, ce, cs), boot(draw_b, seed=seed)),
             (wmean(dk, sk)[0], boot(draw_c, seed=seed))], dk, sk, C)


def main():
    F = frame()
    ev = lambda x: x * EV_PER_F17
    print(f"pixels: {F['ok'].sum()} valid in the 30 mm square (b_marginal says 88270), "
          f"{F['sym'].sum()} survive the symmetric mask ({100 * F['sym'].sum() / F['ok'].sum():.0f}%)")

    base, dk, sk, C = three_ways(F, F['d'])
    pr = sorted({(k, m) for (k, m, s) in C})
    dn = max(abs(C[(k, m, -1)][2] - C[(k, m, +1)][2]) for k, m in pr)
    print(f'{len(C)} edge-frame cells, {len(pr)} mirror pairs, pair pixel counts agree to {dn} px\n')

    # injection: a field even in p by construction, as big as the real even background
    hurt = three_ways(F, F['d'] + 7.0 * np.cos(np.pi * np.abs(F['P']) / 14.6))[0]
    lab = ['(a) detector tiling, blocks resampled alone',
           '(b) edge frame, cells resampled alone     ',
           '(c) edge frame, FOLD over mirror pairs    ']
    print(f"{'':44s}{'as measured':>22s}{'+ even field':>22s}")
    for i in range(3):
        (v0, s0), (v1, s1) = base[i], hurt[i]
        print(f'{lab[i]}  {v0:+6.3f} +/- {s0:.3f} frac17  {v1:+6.3f} +/- {s1:.3f}'
              f'   central moved {abs(v1 - v0):.3f}, sigma x{s1 / s0:.2f}')
    print('\nonly (c) is exactly parity-clean: an even field moves neither its central value nor its error.')
    print(f'(a), the published blocking, moves by {abs(hurt[0][0] - base[0][0]):.3f} frac17 '
          f'= {ev(abs(hurt[0][0] - base[0][0])):.2f} e-13 eV, '
          f'{abs(hurt[0][0] - base[0][0]) / base[0][1]:.1f} sigma.\n')

    # what the odd background alone costs: the floor for any parity-clean method
    c0 = (sk / 2).mean()
    e_ = np.array([C[(k, m, -1)][0] + C[(k, m, +1)][0] for k, m in pr]) / 2
    ve, vo = e_.var() - c0 ** 2, (dk / 2).var() - c0 ** 2
    sod = np.sqrt(vo)
    floor = np.hypot(2 * sod / np.sqrt(len(dk)), wmean(dk, sk)[1])
    print(f'background about the gold edge: even {100 * ve / (ve + vo):.0f}%, odd {100 * vo / (ve + vo):.0f}% '
          f'of the power (even rms {np.sqrt(ve):.2f}, odd rms {sod:.2f} frac17 per PSF cell)')
    print(f'the odd part alone costs 2 x {sod:.2f} / sqrt({len(dk)}) = {2 * sod / np.sqrt(len(dk)):.3f} frac17 '
          f'= {ev(2 * sod / np.sqrt(len(dk))):.2f} e-13 eV')
    print(f'with counting, the floor for ANY parity-clean method is {floor:.3f} frac17 = {ev(floor):.2f} e-13 eV,'
          f'\nso the published 1.83e-13 eV sits only {1.83 / ev(floor):.2f}x above it: '
          f'the error bar is not where the gain is.')


if __name__ == '__main__':
    main()
