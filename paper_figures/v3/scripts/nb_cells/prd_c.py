# %% [markdown]
# ## PRD Figs. 20-29 (group c): the δ map, its time behaviour, the slow-piezo test, radial / sample-plane views and the error budget
# (prd_24 retired). Data from `scripts/export_prd_c.py`.

# %%
from figkit import panel_size_mm
def edge_line(ax, D, **kw):
    s_ = np.array([-25, 25]); t = np.deg2rad(D['edge_tilt_deg'])
    ax.plot(D['edge_x0_mm'] + s_ * np.sin(t), D['edge_y0_mm'] + s_ * np.cos(t), color=C['ink'], lw=kw.get('lw', 0.5), ls=(0, (4, 2)))
def det_axes(ax, ylabel=True):
    ax.set_xlim(-18.6, 18.6); ax.set_ylim(18.6, -18.6); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15]); ax.set_xlabel('x (mm)')
    if ylabel: ax.set_ylabel('y (mm)')
    else: ax.tick_params(labelleft=False)
def row_layout(fig, keys, x0, y0, gap, letters):
    out, x = [], x0
    for k, l in zip(keys, letters):
        out.append((k, x, y0, l)); x += panel_size_mm(fig, k)[0] + gap
    return out
def ev_twin(ax, ev, scale, power, axis='y', label=r'$\delta$'):   # the eV twin of a shift axis
    lo, hi = ax.get_ylim() if axis == 'y' else ax.get_xlim()
    if axis == 'y':
        a2 = ax.twinx(); a2.set_ylim(lo * scale * ev / 10 ** power, hi * scale * ev / 10 ** power); a2.set_ylabel(f'{label} ($10^{{{power}}}$ eV)'); ax.tick_params(right=False)
    else:
        a2 = ax.twiny(); a2.set_xlim(lo * scale * ev / 10 ** power, hi * scale * ev / 10 ** power); a2.set_xlabel(f'{label} ($10^{{{power}}}$ eV)'); ax.tick_params(top=False)
    return a2

# no W (user 2026-12-12): shifts in ΔE/E (eV on the twin axes). The chain's delta is the shift / 0.2944 mm/s; FRAC converts it to ΔE/E.
FRAC = load('prd_29_uncertainty_budget', 'b_values')['ev_per_delta'] / 14400.0     # = 0.2944 mm/s / c (the chain converts at E = 14.4 keV)
K17 = FRAC * 1e-5 / 1e-17                                                          # '1e-5 of delta' columns -> 1e-17 of E

# %% [markdown]
# ### prd_20 — δ map at 1×1, 4×4, 8×8, 16×16 pixels, with the column and row profiles

# %%
F = 'prd_20_maps_averaging'
for j, key in enumerate(('a_map_1x1', 'b_map_4x4', 'c_map_8x8', 'd_map_16x16')):
    D = load(F, key); n, r = D['block_px'], D['scale_pct']
    fig, ax = panel(41, 41)
    im = ax.imshow(D['image_pct'], extent=D['extent_mm'], cmap='RdBu_r', vmin=-r, vmax=r, interpolation='nearest')
    edge_line(ax, D, lw=0.4); det_axes(ax, ylabel=(j == 0))
    ax.set_title(('per pixel' if n == 1 else f'{n}$\\times${n} pixels') + f"\nnoise {D['noise_pct']:.2f} %, real {D['real_pct']:.2f} %", pad=2, fontsize=FS_SMALL)
    cbar(fig, ax, im, '%', ticks=[-r, 0, r], w='5%', h='60%')
    save_panel(fig, F, key)

# %%
for key, xl, nm in (('e_column_profile', 'x (mm): bare | Au', 'column profile'), ('f_row_profile', 'y (mm): top | bottom', 'row profile')):
    D = load(F, key); fig, ax = panel(100, 26)
    cols = {1: C['grey'], 4: C['band2'], 8: C['band1'], 16: C['fit']}
    for n in (1, 4, 8, 16):
        x, p, e = D[f'x_{n}'], D[f'pct_{n}'], D[f'err_{n}']
        if n == 1: ax.fill_between(x, p - e, p + e, color=cols[n], alpha=0.35, lw=0, label='per line')
        else: ax.errorbar(x, p, e, fmt='o-', ms=1.2, lw=0.5, elinewidth=0.4, color=cols[n], label=f'{n} lines')
    ax.axhline(0, color=C['ink'], lw=0.3); ax.set_xlim(-18.6, 18.6); ax.set_ylim(-4, 4); ax.set_yticks([-3, 0, 3])
    if D['edge_x0_mm'] is not None: ax.axvline(D['edge_x0_mm'], color=C['au'], lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel(xl); ax.set_ylabel(r'$\delta/\bar\delta-1$ (%)'); ax.text(0.01, 0.95, nm, transform=ax.transAxes, va='top', fontsize=FS_SMALL)
    if key.startswith('f'): ax.legend(loc='lower right', ncol=4, handlelength=1.0, columnspacing=0.8)
    save_panel(fig, F, key)

# %%
L = row_layout(F, ['a_map_1x1', 'b_map_4x4', 'c_map_8x8', 'd_map_16x16'], 3, 3, 2.5, 'abcd')
ym = max(panel_size_mm(F, k)[1] for k in ('a_map_1x1', 'b_map_4x4')) + 6
assemble(F, L + row_layout(F, ['e_column_profile', 'f_row_profile'], 3, ym, 5, 'ef'), COL2_MM)

# %% [markdown]
# ### prd_21 — δ in 8×8 blocks with its marginals

# %%
F = 'prd_21_map_marginals'; D = load(F, 'a_map_marginals')
style(); fig = plt.figure(figsize=(84 * MM, 84 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[3.4, 1], height_ratios=[1, 3.4], wspace=0.05, hspace=0.05)
a = fig.add_subplot(gs[1, 0]); at = fig.add_subplot(gs[0, 0], sharex=a); ar = fig.add_subplot(gs[1, 1], sharey=a)
im = a.imshow(D['image_pct'], extent=D['extent_mm'], cmap='RdBu_r', vmin=-5, vmax=5, interpolation='nearest'); edge_line(a, D); det_axes(a)
x = D['x_mm']
at.fill_between(x, D['col_pct'] - D['col_err'], D['col_pct'] + D['col_err'], color=C['band2'], lw=0); at.plot(x, D['col_pct'], 'o-', ms=1.0, lw=0.5, color=C['band1'])
at.axhline(0, color=C['ink'], lw=0.3); at.axvline(D['edge_x0_mm'], color=C['au'], lw=0.6, ls=(0, (3, 2))); at.set_ylim(-2.5, 2.5); at.set_yticks([-2, 0, 2])
at.tick_params(labelbottom=False); at.set_ylabel('%'); at.text(0.02, 0.05, 'bare', transform=at.transAxes, fontsize=FS_SMALL)
at.text(0.98, 0.05, 'Au', transform=at.transAxes, fontsize=FS_SMALL, ha='right', color=C['au_text'])
at.text(0.5, 0.93, rf"$\chi^2/\nu$ = {D['chi2_col']:.1f}", transform=at.transAxes, fontsize=FS_SMALL, ha='center', va='top')
ar.fill_betweenx(x, D['row_pct'] - D['row_err'], D['row_pct'] + D['row_err'], color=C['band2'], lw=0); ar.plot(D['row_pct'], x, 'o-', ms=1.0, lw=0.5, color=C['band1'])
ar.axvline(0, color=C['ink'], lw=0.3); ar.set_xlim(-2.5, 2.5); ar.set_xticks([-2, 0, 2]); ar.tick_params(labelleft=False); ar.set_xlabel('%')
ar.text(0.95, 0.5, rf"$\chi^2/\nu$" + f"\n{D['chi2_row']:.1f}", transform=ar.transAxes, fontsize=FS_SMALL, ha='right', va='center')
ax_c = fig.add_subplot(gs[0, 1]); ax_c.axis('off')
cax = ax_c.inset_axes([0.05, 0.45, 0.9, 0.14]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-5, 0, 5]); cb.outline.set_linewidth(0.4)
cax.tick_params(length=1.5, labelsize=FS_SMALL); cax.set_title(r'$\delta/\bar\delta-1$ (%)', fontsize=FS_SMALL, pad=2)
save_panel(fig, F, 'a_map_marginals')

# %%
assemble(F, [('a_map_marginals', 2, 2, '')], COL1_MM)

# %% [markdown]
# ### prd_22 — the normalisation of the daily δ step by step

# %%
F = 'prd_22_correction_sequence'; COLS = ['#9aa0a6', '#3d7bbf', '#5fa777', '#e0a526', '#d1495b']
D = load(F, 'a_delta_vs_activity'); A = D['activity']
fig, ax = panel(100, 44)
for i in D['show']:
    ax.errorbar(A, 1e15 * FRAC * D['delta'][i], 1e15 * FRAC * D['err'][i], fmt='o', ms=1.0, lw=0, elinewidth=0.3, color=COLS[i], alpha=0.8)
    xx = np.array([A.min(), A.max()]); ax.plot(xx, 1e15 * FRAC * (D['intercept'][i] + D['slope_abs'][i] * (xx - D['a_mean'])), color=COLS[i], lw=0.8)
    ax.text(28.15, 1e15 * FRAC * (D['intercept'][i] + D['slope_abs'][i] * (28.15 - D['a_mean'])), D['stages'][i][0], color=COLS[i], fontsize=FS, va='center')
ax.set_xlim(18.3, 28.8); ax.set_xlabel('source activity of the day (mCi)'); ax.set_ylabel(r'whole-detector $\delta/E$ ($10^{-15}$)')
save_panel(fig, F, 'a_delta_vs_activity')

# %%
D = load(F, 'b_slope'); fig, ax = panel(40, 44)
for i in range(5):
    s, e, c2 = D['slope_pct'][i], D['slope_err'][i], D['chi2_line'][i]
    ax.errorbar(i, s, e, fmt='o', ms=2.2, color=COLS[i], elinewidth=0.6)
    ax.text(i, s + (0.05 if s < -0.3 else -0.05), f'{c2:.2f}', ha='center', va='bottom' if s < -0.3 else 'top', fontsize=FS_SMALL, color='#5f6368')
ax.axhline(0, color=C['ink'], lw=0.3); ax.set_xticks(range(5)); ax.set_xticklabels([s[0] for s in D['stages']]); ax.set_xlim(-0.5, 4.5); ax.set_ylim(-0.8, 0.15)
ax.set_xlabel('stage'); ax.set_ylabel(r'd$\ln\delta$/d$A$ (%/mCi)')
ax.text(0.96, 0.04, r'labels: $\chi^2/\nu$ of the line', transform=ax.transAxes, fontsize=FS_SMALL, ha='right', color='#5f6368')
save_panel(fig, F, 'b_slope')

# %%
D = load(F, 'c_mean'); fig, ax = panel(36, 44)
for i in range(5):
    m, e = 1e15 * FRAC * D['mean'][i], 1e15 * FRAC * D['mean_err'][i]
    ax.errorbar(i, m, e, fmt='o', ms=2.2, color=COLS[i], elinewidth=0.6); ax.text(i, m - 0.006, f"{D['chi2_mean'][i]:.1f}", ha='center', va='top', fontsize=FS_SMALL, color='#5f6368')
ax.set_xticks(range(5)); ax.set_xticklabels([s[0] for s in D['stages']]); ax.set_xlim(-0.5, 4.5); ax.set_ylim(4.42, 4.62); ax.set_yticks([4.45, 4.5, 4.55, 4.6])
ax.set_xlabel('stage'); ax.set_ylabel(r'mean $\delta/E$ ($10^{-15}$)')
ax.text(0.04, 0.97, r'labels: $\chi^2/\nu$' + '\nabout the mean', transform=ax.transAxes, fontsize=FS_SMALL, va='top', color='#5f6368')
ev_twin(ax, 14400.0, 1e-15, -11)
save_panel(fig, F, 'c_mean')

# %%
assemble(F, row_layout(F, ['a_delta_vs_activity', 'b_slope', 'c_mean'], 2.5, 3, 3.5, 'abc'), COL2_MM)

# %% [markdown]
# ### prd_23 — daily whole-detector δ and its Allan deviation

# %%
F = 'prd_23_daily_allan'; D = load(F, 'a_daily_delta')
import matplotlib.dates as mdates, pandas as pd
fig, ax = panel(133, 44); mu, s = D['mean'], D['mean_err'] * np.sqrt(D['chi2_dof'])
ax.axhspan(1e15 * FRAC * (mu - s), 1e15 * FRAC * (mu + s), color=C['fit'], alpha=0.25, lw=0); ax.axhline(1e15 * FRAC * mu, color=C['fit'], lw=0.6)
ax.errorbar(pd.to_datetime(D['date']), 1e15 * FRAC * D['delta'], 1e15 * FRAC * D['err'], fmt='o', ms=1.2, lw=0, elinewidth=0.35, color=C['data'])
ax.text(0.02, 0.96, rf"$\bar\delta/E$ = {1e15 * FRAC * mu:.3f}$\times10^{{-15}}$, $\bar\delta$ = {mu * D['ev_per_delta'] * 1e11:.3f}$\times10^{{-11}}$ eV,  $\chi^2/\nu$ = {D['chi2_dof']:.2f} ($\nu$ = {D['nu']})",
        transform=ax.transAxes, fontsize=FS_SMALL, va='top')
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
ax.set_xlim(pd.Timestamp('2026-03-31'), pd.Timestamp('2026-09-12')); ax.set_ylim(4.483, 4.690); ax.set_ylabel(r'whole-detector $\delta/E$ ($10^{-15}$)'); ax.set_xlabel('2026')
ev_twin(ax, 14400.0, 1e-15, -11)
save_panel(fig, F, 'a_daily_delta')

# %%
from matplotlib.ticker import NullFormatter, FixedLocator
D = load(F, 'b_allan'); fig, ax = panel(48, 44)
ax.loglog(D['tau_days'], 1e17 * FRAC * D['counting_noise'], '--', color=C['grey'], lw=0.7, label='counting noise')
ax.errorbar(D['tau_days'], 1e17 * FRAC * D['allan'], 1e17 * FRAC * D['allan'] / np.sqrt(np.maximum(D['pairs'], 1)), fmt='o-', ms=1.8, lw=0.6, elinewidth=0.5, color=C['fit'], label='measured')
ax.plot(D['tau_min'], 1e17 * FRAC * D['allan_min'], 'o', ms=5, mfc='none', mec=C['ink'], mew=0.5)
ax.annotate(f"{1e17 * FRAC * D['allan_min']:.2f}$\\times10^{{-17}}$\nat {D['tau_min']} d", (D['tau_min'], 1e17 * FRAC * D['allan_min']), xytext=(-20, -16), textcoords='offset points', fontsize=FS_SMALL, ha='center')
ax.set_xlim(0.8, 60); ax.set_ylim(0.2, 3); ax.set_xticks([1, 10]); ax.set_xticklabels(['1', '10'])
ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3])); ax.set_yticklabels(['0.3', '1', '3']); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r'$\tau$ (days)'); ax.set_ylabel(r'Allan deviation of $\delta/E$ ($10^{-17}$)'); ax.legend(loc='upper right', handlelength=1.2)
b2 = ax.twinx(); b2.set_yscale('log'); l2, h2 = ax.get_ylim(); b2.set_ylim(l2 * 1e-17 * 14400.0 * 1e13, h2 * 1e-17 * 14400.0 * 1e13)
b2.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4])); b2.set_yticklabels(['0.5', '1', '2', '4']); b2.yaxis.set_minor_formatter(NullFormatter())
b2.set_ylabel(r'$\delta$ ($10^{-13}$ eV)'); ax.tick_params(which='both', right=False)
save_panel(fig, F, 'b_allan')

# %%
assemble(F, row_layout(F, ['a_daily_delta', 'b_allan'], 2.5, 3, 5, 'ab'), COL2_MM)

# %% [markdown]
# ### prd_25 — selection of the outlier days

# %%
from matplotlib.colors import ListedColormap, BoundaryNorm
F = 'prd_25_outlier_days'; D = load(F, 'a_score_matrix')
fig, ax = panel(186, 48); t = mdates.date2num(pd.to_datetime(D['date']).to_pydatetime())
cmap = ListedColormap(['#f4f6f9', '#c9d3e0', '#e0a526', '#d1495b']); norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
im = ax.pcolormesh(np.r_[t - 0.5, t[-1] + 0.5], np.arange(len(D['metrics']) + 1), D['category'], cmap=cmap, norm=norm, shading='flat')
ax.set_yticks(np.arange(len(D['metrics'])) + 0.5); ax.set_yticklabels(D['metrics']); ax.invert_yaxis(); ax.tick_params(left=False, right=False, top=False, labelbottom=False)
for d in pd.to_datetime(D['excluded']): ax.axvline(mdates.date2num(d), color=C['ink'], lw=0.25, alpha=0.35, zorder=0)
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.set_xlim(t[0] - 1, t[-1] + 1)
cb = cbar(fig, ax, im, '|score|', ticks=[0, 1, 2, 3], w='1.2%', h='90%'); cb.set_ticklabels(D['category_labels']); cb.ax.tick_params(length=0)
save_panel(fig, F, 'a_score_matrix')

# %%
D = load(F, 'b_frames_flagged'); fig, ax = panel(186, 24); dt = pd.to_datetime(D['date']); k = D['keep']
ax.plot(dt[k], D['frames_main'][k] / 1e6, 'o', ms=1.2, color=C['det']); ax.plot(dt[~k], D['frames_main'][~k] / 1e6, 'o', ms=2.6, mfc='none', mec=C['det'], mew=0.6)
ax.set_ylabel('main frames\n($10^6$)', color=C['det']); ax.set_ylim(5, 18.5)
b2 = ax.twinx(); fl = np.clip(D['flagged'], 0.5, None)
b2.semilogy(dt[k], fl[k], 's', ms=1.0, color=C['fit']); b2.semilogy(dt[~k], fl[~k], 's', ms=2.4, mfc='none', mec=C['fit'], mew=0.6)
b2.set_ylabel('night flagged\npixels', color=C['fit']); b2.set_ylim(0.3, 5000); ax.tick_params(right=False)
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b')); ax.set_xlim(dt[0] - pd.Timedelta(days=1), dt[-1] + pd.Timedelta(days=1))
ax.set_xlabel('2026  (open symbols: the 17 days left out)')
save_panel(fig, F, 'b_frames_flagged')

# %%
wa = panel_size_mm(F, 'a_score_matrix'); wb = panel_size_mm(F, 'b_frames_flagged')
assemble(F, [('a_score_matrix', 2, 3, 'a'), ('b_frames_flagged', 2 + wa[0] - wb[0] - 2.5, 3 + wa[1] + 3, 'b')], COL2_MM)   # axes aligned (b's twin labels stick out 2.5 mm more than a's colour bar)

# %% [markdown]
# ### prd_26 — slow-piezo polarity D = δ(+) − δ(−), with the strain-gauge comparison

# %%
F = 'prd_26_slow_piezo'; D = load(F, 'a_D_map')
style(); fig = plt.figure(figsize=(66 * MM, 66 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[3.4, 1.1], height_ratios=[1.1, 3.4], wspace=0.05, hspace=0.05)
a = fig.add_subplot(gs[1, 0]); at = fig.add_subplot(gs[0, 0], sharex=a); ar = fig.add_subplot(gs[1, 1], sharey=a)
im = a.imshow(K17 * np.asarray(D['image_e5']), extent=D['extent_mm'], cmap='RdBu_r', vmin=-15, vmax=15, interpolation='nearest'); edge_line(a, D); det_axes(a)
x = D['x_mm']
at.errorbar(x, K17 * np.asarray(D['col_e5']), K17 * np.asarray(D['col_err']), fmt='o', ms=1.4, elinewidth=0.5, color=C['band1']); at.axhline(0, color=C['ink'], lw=0.3); at.set_ylim(-6, 6); at.set_yticks([-4, 0, 4])
at.tick_params(labelbottom=False); at.set_ylabel(r'$D/E$ ($10^{-17}$)'); at.text(0.98, 0.93, rf"$\chi^2/\nu$ {D['chi2_col']:.2f}", transform=at.transAxes, fontsize=FS_SMALL, ha='right', va='top')
ar.errorbar(K17 * np.asarray(D['row_e5']), x, xerr=K17 * np.asarray(D['row_err']), fmt='o', ms=1.4, elinewidth=0.5, color=C['band1']); ar.axvline(0, color=C['ink'], lw=0.3); ar.set_xlim(-6, 6); ar.set_xticks([-4, 0, 4])
ar.tick_params(labelleft=False); ar.set_xlabel(r'$D/E$ ($10^{-17}$)'); ar.text(0.97, 0.5, rf"$\chi^2/\nu$" + f"\n{D['chi2_row']:.2f}", transform=ar.transAxes, fontsize=FS_SMALL, ha='right', va='center')
ax_c = fig.add_subplot(gs[0, 1]); ax_c.axis('off')
cax = ax_c.inset_axes([0.05, 0.5, 0.9, 0.14]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-15, 0, 15]); cb.outline.set_linewidth(0.4)
cax.tick_params(length=1.5, labelsize=FS_SMALL); cax.set_title(r'$D/E$ ($10^{-17}$)', fontsize=FS_SMALL, pad=2)
a.text(0.02, 0.02, rf"blocks $\chi^2/\nu$ {D['chi2_blocks']:.2f}", transform=a.transAxes, fontsize=FS_SMALL, va='bottom', bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.8))
save_panel(fig, F, 'a_D_map')

# %%
D = load(F, 'b_daily_D'); fig, ax = panel(132, 26); dt = pd.to_datetime(D['date'])
ax.axhspan(1e17 * FRAC * (D['D_mean'] - D['D_mean_err']), 1e17 * FRAC * (D['D_mean'] + D['D_mean_err']), color=C['fit'], alpha=0.3, lw=0); ax.axhline(1e17 * FRAC * D['D_mean'], color=C['fit'], lw=0.6)
ax.errorbar(dt, 1e17 * FRAC * D['D'], 1e17 * FRAC * D['D_err'], fmt='o', ms=1.0, lw=0, elinewidth=0.3, color=C['data']); ax.axhline(0, color=C['ink'], lw=0.3)
ax.text(0.01, 0.97, rf"$\bar D/E$ = ({1e17 * FRAC * D['D_mean']:+.2f}$\pm${1e17 * FRAC * D['D_mean_err']:.2f})$\times10^{{-17}}$, $\bar D$ = ({D['D_eV'] * 1e13:+.2f}$\pm${D['D_err_eV'] * 1e13:.2f})$\times10^{{-13}}$ eV,  $\chi^2/\nu$ {D['chi2_dof']:.2f}",
        transform=ax.transAxes, fontsize=FS_SMALL, va='top', bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.8))
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b')); ax.set_ylim(-15, 19); ax.set_ylabel(r'daily $D/E$ ($10^{-17}$)'); ax.set_xlabel('2026')
save_panel(fig, F, 'b_daily_D')

# %%
D = load(F, 'c_allan'); fig, ax = panel(46, 26)
ax.loglog(D['tau_days'], 1e17 * FRAC * D['counting_noise'], '--', color=C['grey'], lw=0.7, label='counting')
ax.errorbar(D['tau_days'], 1e17 * FRAC * D['allan'], 1e17 * FRAC * D['allan'] / np.sqrt(np.maximum(D['pairs'], 1)), fmt='o-', ms=1.6, lw=0.6, elinewidth=0.5, color=C['fit'], label='$D/E$')
ax.plot(D['tau_min'], 1e17 * FRAC * D['allan_min'], 'o', ms=4, mfc='none', mec=C['ink'], mew=0.5)
ax.text(0.04, 0.05, f"min {1e17 * FRAC * D['allan_min']:.2f} at {D['tau_min']} d", transform=ax.transAxes, fontsize=FS_SMALL)
ax.set_xlim(0.8, 60); ax.set_ylim(0.3, 8); ax.set_xticks([1, 10]); ax.set_xticklabels(['1', '10'])
ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5])); ax.set_yticklabels(['0.5', '1', '2', '5']); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r'$\tau$ (days)'); ax.set_ylabel(r'Allan dev. ($10^{-17}$)'); ax.legend(loc='upper right', handlelength=1.0)
save_panel(fig, F, 'c_allan')

# %%
D = load(F, 'd_strain_gauge'); fig, ax = panel(42, 26)
cols = [C['fit'], C['det'], C['band2']]
for i in range(3):
    ax.errorbar(D['dv_nm_s'][i], i, xerr=D['dv_err'][i] if D['dv_err'][i] > 0 else None, fmt='o' if i == 0 else 's', ms=2.2, color=cols[i], elinewidth=0.6)
ax.set_yticks(range(3)); ax.set_yticklabels(D['labels']); ax.invert_yaxis(); ax.set_ylim(2.6, -0.6); ax.set_xlim(0, 4); ax.tick_params(left=False, right=False)
ax.set_xlabel(r'$|\Delta v|$ (nm/s)'); ax.text(0.97, 0.05, f"ratio {D['ratio_moessbauer_over_sg']:.2f}", transform=ax.transAxes, fontsize=FS_SMALL, ha='right')
save_panel(fig, F, 'd_strain_gauge')

# %%
wa, ha = panel_size_mm(F, 'a_D_map'); hb = panel_size_mm(F, 'b_daily_D')[1]; xb = 3 + wa + 5
wc = panel_size_mm(F, 'c_allan')[0]
assemble(F, [('a_D_map', 3, 3, 'a'), ('b_daily_D', xb, 3, 'b'), ('c_allan', xb, 3 + hb + 4, 'c'), ('d_strain_gauge', xb + wc + 4, 3 + hb + 4, 'd')], COL2_MM)

# %% [markdown]
# ### prd_27 — radial profiles of δ, bare vs Au side

# %%
F = 'prd_27_radial_profiles'; D = load(F, 'a_bare_au'); K = D['k_sample']
fig, ax = panel(104, 44)
for v, e, col, nm, dx in ((D['bare'], D['bare_err'], C['det'], 'bare side', -0.12), (D['au'], D['au_err'], C['au'], 'Au side', 0.12)):
    ax.errorbar(D['r_mm'] + dx, v, e, fmt='o-', ms=1.8, lw=0.6, elinewidth=0.5, color=col, label=nm)
ax.axvspan(D['partial_from_mm'], 25, color=C['light'], lw=0, zorder=0); ax.axhline(0, color=C['ink'], lw=0.3)
ax.set_xlim(0, 24); ax.set_ylim(-6, 2); ax.set_xlabel('distance from the source foot on the detector (mm)'); ax.set_ylabel(r'$\delta/\bar\delta-1$ (%)'); ax.legend(loc='lower center')
top = ax.secondary_xaxis('top', functions=(lambda r: r * K, lambda s: s / K)); top.set_xlabel('sample-plane radius (mm)'); ax.tick_params(top=False)
ev_twin(ax, D['ev_per_delta'], D['mean_delta'] / 100, -13, label=r'$\delta-\bar\delta$')
save_panel(fig, F, 'a_bare_au')

# %%
D = load(F, 'b_au_minus_bare'); fig, ax = panel(78, 44); K = D['k_sample']
ax.errorbar(D['r_mm'], D['diff'], D['err'], fmt='o', ms=1.8, elinewidth=0.5, color=C['ink']); ax.axhline(0, color=C['ink'], lw=0.3)
ax.axhspan(D['mean'] - D['mean_err'], D['mean'] + D['mean_err'], color=C['fit'], alpha=0.3, lw=0); ax.axhline(D['mean'], color=C['fit'], lw=0.6)
ax.axvspan(D['partial_from_mm'], 25, color=C['light'], lw=0, zorder=0)
ax.text(0.03, 0.96, f"mean {D['mean']:+.2f}$\\pm${D['mean_err']:.2f} %\n$\\chi^2/\\nu$ {D['chi2_const']:.2f} (constant), {D['chi2_zero']:.2f} (zero)", transform=ax.transAxes, fontsize=FS_SMALL, va='top')
ax.set_xlim(0, 24); ax.set_ylim(-4, 3); ax.set_xlabel('distance from the source foot (mm)'); ax.set_ylabel('Au $-$ bare (%)')
top = ax.secondary_xaxis('top', functions=(lambda r: r * K, lambda s: s / K)); top.set_xlabel('sample-plane radius (mm)'); ax.tick_params(top=False)
save_panel(fig, F, 'b_au_minus_bare')

# %%
assemble(F, row_layout(F, ['a_bare_au', 'b_au_minus_bare'], 3, 3, 6, 'ab'), COL2_MM)

# %% [markdown]
# ### prd_28 — δ reconstructed in the sample plane

# %%
F = 'prd_28_sample_plane'; D = load(F, 'a_sample_map'); SX, SY = D['x_mm'], D['y_mm']; p_ = SX[1] - SX[0]
ext = [SX[0] - p_ / 2, SX[-1] + p_ / 2, SY[-1] + p_ / 2, SY[0] - p_ / 2]
style(); fig = plt.figure(figsize=(84 * MM, 82 * MM))
gs = fig.add_gridspec(2, 2, width_ratios=[3.4, 1], height_ratios=[1, 3.2], wspace=0.05, hspace=0.05)
a = fig.add_subplot(gs[1, 0]); at = fig.add_subplot(gs[0, 0], sharex=a); ar = fig.add_subplot(gs[1, 1], sharey=a)
im = a.imshow(D['image_pct'], extent=ext, cmap='RdBu_r', vmin=-6, vmax=6, interpolation='nearest', aspect='auto')
a.contour(SX, SY, D['gold'].astype(float), levels=[0.5], colors=C['ink'], linewidths=0.5)
a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_xticks([-10, 0, 10]); a.set_yticks([-10, 0, 10]); a.set_xlabel('x on the sample (mm)'); a.set_ylabel('y on the sample (mm)')
at.fill_between(SX, D['col_pct'] - D['col_err'], D['col_pct'] + D['col_err'], color=C['band2'], lw=0); at.plot(SX, D['col_pct'], color=C['band1'], lw=0.6); at.axhline(0, color=C['ink'], lw=0.3)
at.set_ylim(-2.5, 2.5); at.set_yticks([-2, 0, 2]); at.tick_params(labelbottom=False); at.set_ylabel('%')
at.text(0.02, 0.05, 'bare', transform=at.transAxes, fontsize=FS_SMALL); at.text(0.98, 0.05, 'Au', transform=at.transAxes, fontsize=FS_SMALL, ha='right', color=C['au_text'])
ar.fill_betweenx(SY, D['row_pct'] - D['row_err'], D['row_pct'] + D['row_err'], color=C['band2'], lw=0); ar.plot(D['row_pct'], SY, color=C['band1'], lw=0.6); ar.axvline(0, color=C['ink'], lw=0.3)
ar.set_xlim(-4, 4); ar.set_xticks([-3, 0, 3]); ar.tick_params(labelleft=False); ar.set_xlabel('%')
ax_c = fig.add_subplot(gs[0, 1]); ax_c.axis('off')
cax = ax_c.inset_axes([0.05, 0.45, 0.9, 0.14]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-6, 0, 6]); cb.outline.set_linewidth(0.4)
cax.tick_params(length=1.5, labelsize=FS_SMALL); cax.set_title(r'$\delta/\bar\delta-1$ (%)', fontsize=FS_SMALL, pad=2)
save_panel(fig, F, 'a_sample_map')

# %%
assemble(F, [('a_sample_map', 2, 2, '')], COL1_MM)

# %% [markdown]
# ### prd_29 — uncertainty of the half differences: block bootstrap in point-spread blocks (30 mm square)

# %%
F = 'prd_29_uncertainty_budget'; D = load(F, 'a_block_scan'); Q = ['bare − Au', 'top − bottom']
QL = {'bare − Au': 'Au − bare (split)', 'top − bottom': 'top − bottom'}; QS = {'bare − Au': -1.0, 'top − bottom': 1.0}   # the result is Au − bare (user 2026-12-12); this row is the gold-edge split
#   # the two half-split rows are exported but not drawn
COLS = ['#d1495b', '#3d7bbf']
fig, ax = panel(86, 50)
for q, col in zip(Q, COLS):
    k_ = D['n_blocks'][q] >= 8
    ax.plot(D['block_mm'][k_], K17 * np.asarray(D['err'][q])[k_], 'o-', color=col, ms=2, lw=0.7, label=QL[q])
    ax.axhline(K17 * D['stat'][q], color=col, lw=0.5, ls=':')
ax.axvline(D['psf_mm'], color=C['ink'], lw=0.5, ls='--'); ax.text(D['psf_mm'] - 0.15, 0.04, f"point-spread\ndisc {D['psf_mm']:.1f} mm", fontsize=FS_SMALL, va='bottom', ha='right')
ax.set_xlim(0, 10); ax.set_ylim(0, 2.2); ax.set_xlabel('block size (mm)'); ax.set_ylabel(r'bootstrap error, $\Delta E/E$ ($10^{-17}$)')
ax.legend(loc='upper left', handlelength=1.2); ax.text(9.8, 0.42, 'dotted: counting only', fontsize=FS_SMALL, ha='right', color='#5f6368')
ev_twin(ax, 14400.0, 1e-17, -13, axis='y', label='error')
save_panel(fig, F, 'a_block_scan')

# %%
D = load(F, 'b_values'); KQ = [list(D['quantities']).index(q) for q in Q]; D = {**D, **{k: np.asarray(D[k])[KQ] for k in ('value', 'stat', 'total')}}; D['value'] = D['value'] * np.array([QS[q] for q in Q]) * K17; D['stat'] = D['stat'] * K17; D['total'] = D['total'] * K17
fig, ax = panel(86, 50); yy = np.arange(len(Q))
ax.errorbar(D['value'], yy + 0.12, xerr=D['total'], fmt='s', ms=2.2, color=C['fit'], elinewidth=0.7, capsize=1.5, label=f"counting + structure ({D['psf_mm']:.1f} mm blocks)")
ax.errorbar(D['value'], yy - 0.12, xerr=D['stat'], fmt='o', ms=2.2, color=C['band1'], elinewidth=0.7, capsize=1.5, label='counting only')
for k_ in range(len(Q)):
    ax.text(-5.8, k_ - 0.33, f"{QL[Q[k_]]}: {D['value'][k_]:+.2f}$\\pm${D['total'][k_]:.2f}", fontsize=FS_SMALL, va='center', ha='left', color='#5f6368')
ax.axvline(0, color=C['ink'], lw=0.3); ax.set_yticks(yy); ax.set_yticklabels([]); ax.set_xlim(-6, 6); ax.set_ylim(1.6, -0.9); ax.tick_params(left=False, right=False)
ax.set_xlabel(r'difference, $\Delta E/E$ ($10^{-17}$)'); ax.legend(loc='upper right', handlelength=1.0)
ev_twin(ax, 14400.0, 1e-17, -13, axis='x', label='difference')
save_panel(fig, F, 'b_values')

# %%
assemble(F, row_layout(F, ['a_block_scan', 'b_values'], 3, 4, 4, 'ab'), COL2_MM)
