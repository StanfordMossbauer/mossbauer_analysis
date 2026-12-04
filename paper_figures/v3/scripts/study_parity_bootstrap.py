"""Does a parity-respecting bootstrap shrink the error on bare - Au?  (Lorenzo, 2026-12-04)

The headline estimator is a difference of two inverse-variance weighted means,
D = <d>_bare - <d>_Au, so it projects the map onto sign(p), with p the signed
distance from the gold edge: an exactly odd template.  A background that is an
EVEN function of p is orthogonal to it and cannot bias D.  The published block
bootstrap resamples the 36 PSF blocks independently, which destroys that parity
(a resampled replica of an even field is no longer even), so it charges the even
background into the error anyway.  Three things are measured here:

  1. the published estimator and bootstrap, reproduced from the exported blocks;
  2. the even / odd split of the background about the gold edge, which sets the
     ceiling on anything this idea can buy;
  3. two parity-respecting bootstraps, which resample reflected PAIRS of blocks
     instead of blocks:
       "fold"  changes the estimator to the weighted mean of the pair
               differences (exactly blind to an even field, different weighting);
       "paired" keeps the published estimator and changes only the resampling
               unit (same central value, so it only reports a smaller error).

Null test for 3: scramble the pairing (match bare to a random Au block of the
same row).  If sigma_matched ~ sigma_scrambled then the distance matching bought
nothing and the background is not an even function of p.

Input is figure_data/prl_fig3/a_delta_map.pkl alone, the 42 drawn block values
(36 blocks, the edge-crossed column split into its bare and Au parts).  No
pixel-level product is needed, and that is also the limitation: the block grid
has edges at x = 0 while the gold edge sits at x = -1.078 mm, so reflected pairs
are mismatched in |p| and neither bootstrap is exactly parity-clean.  Collecting
the full ceiling needs re-blocking in the edge frame, in bins of distance from
the edge, which needs the pixel map.

Run from paper_figures/v3:  python scripts/study_parity_bootstrap.py
"""
import pickle

import numpy as np

F17 = 1e-17
NROW, NCOL = 6, 7                    # 7 columns: the edge-crossed one counts twice
CROSSED = np.array([0, 1, 2, 2, 3, 4, 5])      # column -> block column (2 and 3 merge)
NBOOT = 40000


def load(d='figure_data/prl_fig3'):
    m = pickle.load(open(f'{d}/a_delta_map.pkl', 'rb'))
    s = pickle.load(open(f'{d}/b_angle_scan.pkl', 'rb'))
    cen = np.array([np.array(q).mean(axis=0) for q in m['polygons']])
    (x0, y0), (x1, y1) = m['edge_line']                 # edge: x = ea + eb * y
    eb = (x1 - x0) / (y1 - y0)
    ea = x0 - eb * y0
    row = np.repeat(np.arange(NROW), NCOL)
    return dict(
        f=m['frac'] / F17,
        e=m['err_frac'] / F17,
        p=cen[:, 0] - (ea + eb * cen[:, 1]),            # signed distance from the edge
        bare=m['side'] == 'bare',
        row=row,
        blk=row * 6 + CROSSED[np.tile(np.arange(NCOL), NROW)],
        ev_per_f17=F17 * s['ev_per_delta'] / s['frac_per_delta'],
        edge_p0=ea,
    )


def wmean(f, e):
    """Inverse-variance weighted mean and its counting error."""
    w = 1 / e ** 2
    return (f * w).sum() / w.sum(), 1 / np.sqrt(w.sum())


def diff_of_means(D, idx):
    """The published estimator, <d>_bare - <d>_Au, over the blocks listed in idx."""
    b = D['bare'][idx]
    return (wmean(D['f'][idx][b], D['e'][idx][b])[0]
            - wmean(D['f'][idx][~b], D['e'][idx][~b])[0])


def match_pairs(D, rng=None):
    """Pair each bare block with the Au block of its own row nearest in |p|.

    Each Au block is used once; the leftovers (the thin slivers of the
    edge-crossed column) are returned separately.  With rng the pairing is
    scrambled instead of matched, which is the null test.  Also returns the |p|
    mismatch of each pair, the residual asymmetry of the fold.
    """
    pairs, miss = [], []
    for r in range(NROW):
        here = np.where(D['row'] == r)[0]
        bare = [i for i in here if D['bare'][i]]
        au = [i for i in here if not D['bare'][i]]
        if rng is not None:
            au = list(rng.permutation(au))
        for i in sorted(bare, key=lambda k: abs(D['p'][k])):
            j = au.pop() if rng is not None else min(au, key=lambda k: abs(abs(D['p'][k]) - abs(D['p'][i])))
            if rng is None:
                au.remove(j)
            pairs.append((i, j))
            miss.append(abs(abs(D['p'][j]) - abs(D['p'][i])))
    pairs = np.array(pairs)
    return pairs, np.setdiff1d(np.arange(len(D['f'])), pairs.ravel()), np.array(miss)


def boot(draw, n=NBOOT, seed=1):
    rng = np.random.default_rng(seed)
    return float(np.std([draw(rng) for _ in range(n)]))


def main():
    D = load()
    ev = lambda x: x * D['ev_per_f17'] / 1e-13          # frac17 -> 1e-13 eV
    say = lambda lab, v, s: print(f'{lab:<46s} {v:+.3f} +/- {s:.3f} frac17'
                                 f'   = {ev(v):+.2f} +/- {ev(s):.2f} e-13 eV')

    blocks = [np.where(D['blk'] == b)[0] for b in range(36)]
    pairs, slivers, miss = match_pairs(D)
    i, j = pairs[:, 0], pairs[:, 1]

    print(f"gold edge at p0 = {D['edge_p0']:+.3f} mm in a field of +/-15 mm, "
          f"{abs(D['edge_p0']) / 15 * 100:.0f}% off centre")
    print(f'{len(pairs)} reflected pairs, |p| mismatch {miss.min():.2f} to {miss.max():.2f} mm '
          f'(median {np.median(miss):.2f}), {len(slivers)} unpaired Au slivers\n')

    # 1. the published estimator and bootstrap
    d0 = diff_of_means(D, np.arange(len(D['f'])))
    s0 = boot(lambda r: diff_of_means(D, np.concatenate([blocks[k] for k in r.integers(0, 36, 36)])))
    count = np.hypot(*[wmean(D['f'][m], D['e'][m])[1] for m in (D['bare'], ~D['bare'])])
    say('published, 36 blocks resampled alone', d0, s0)
    print(f'  counting floor {count:.3f} frac17 = {ev(count):.2f} e-13 eV, '
          f'so background is {100 * (1 - count ** 2 / s0 ** 2):.0f}% of the variance\n')

    # 2. the even / odd split of the background about the gold edge
    c = (np.hypot(D['e'][i], D['e'][j]) / 2).mean()
    v_even = ((D['f'][i] + D['f'][j]) / 2).var() - c ** 2
    v_odd = ((D['f'][i] - D['f'][j]) / 2).var() - c ** 2
    odd_share = v_odd / (v_even + v_odd)
    ceiling = np.sqrt(count ** 2 + odd_share * (s0 ** 2 - count ** 2))
    print(f'background about the edge: even {100 * (1 - odd_share):.0f}%, odd {100 * odd_share:.0f}% '
          f'of the power (even rms {np.sqrt(v_even):.2f}, odd rms {np.sqrt(v_odd):.2f} frac17)')
    print(f'  ceiling, even part gone and no weight lost: {ceiling:.3f} frac17 '
          f'= {ev(ceiling):.2f} e-13 eV, a factor {s0 / ceiling:.2f}\n')

    # 3. the two parity-respecting bootstraps
    dk, sk = D['f'][i] - D['f'][j], np.hypot(D['e'][i], D['e'][j])
    df, cf = wmean(dk, sk)
    pick = lambda r: r.integers(0, len(dk), len(dk))
    say('fold, weighted mean of pair differences', df,
        boot(lambda r: wmean(dk[(k := pick(r))], sk[k])[0]))
    print(f'  counting floor {cf:.3f} frac17, pair differences rms {dk.std():.2f} '
          f'vs counting {sk.mean():.2f}, chi2/dof {np.mean((dk / sk) ** 2):.2f}')
    units = [np.array(p) for p in pairs]
    say('paired, published estimator, pairs resampled', d0,
        boot(lambda r: diff_of_means(D, np.concatenate([units[k] for k in r.integers(0, 18, 18)] + [slivers]))))

    # null: the same fold with the pairing scrambled
    s = [boot(lambda r: wmean(*[a[pick(r)] for a in (lambda q: (D['f'][q[:, 0]] - D['f'][q[:, 1]],
                                                               np.hypot(D['e'][q[:, 0]], D['e'][q[:, 1]])))(
            match_pairs(D, np.random.default_rng(100 + t))[0])])[0], n=8000, seed=t)
         for t in range(40)]
    print(f'\nnull, fold with the pairing scrambled: {np.mean(s):.3f} +/- {np.std(s):.3f} frac17 '
          f'= {ev(np.mean(s)):.2f} e-13 eV')


if __name__ == '__main__':
    main()
