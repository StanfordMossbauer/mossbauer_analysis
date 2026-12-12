# %% [markdown]
# ## PRD Figs. 10-17 (group b) — fine-scan model fits, 03c maps, nightly depth, velocity axis, model ingredients, drive tilt
# Data from `scripts/export_prd_b.py`. Grids of fit examples: every tile / pixel is its own panel (with its residual sub-axis).

# %%
from figkit import panel_size_mm
import sketches_prd_b as SK

def prdb_fit_panel(fig_name, key, w_mm, h_mm, ylim, xlim, ylab=True, xlab=True, res='pct', res_lim=1.3, xlabel='drive velocity (mm/s)',
                   tl=None, tr=None, tl_color=None, ms=1.0):
    """One fit unit: data + model on top, residual below (one plot, one png)."""
    D = load(fig_name, key); D = {**D, 'v_mm_s': -np.asarray(D['v_mm_s'])}   # usual velocity convention (user 2026-12-12): v > 0 = source toward the absorber = -(the chain's axis)
    style(); f = plt.figure(figsize=(w_mm * MM, h_mm * MM)); gs = f.add_gridspec(2, 1, height_ratios=[3, 1.15], hspace=0, left=0.02, right=0.98, top=0.98, bottom=0.02)
    a = f.add_subplot(gs[0]); ar = f.add_subplot(gs[1], sharex=a)
    a.errorbar(D['v_mm_s'], D['rate'], D['err'], fmt='o', ms=ms, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, zorder=2)
    a.plot(D['v_mm_s'], D['model'], color=C['fit'], lw=0.6, zorder=3)
    r = D['residual_pct'] if res == 'pct' else D['residual_sigma']
    ar.plot(D['v_mm_s'], r, 'o', ms=0.7, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.45)
    ar.set_ylim(-res_lim, res_lim); ar.set_yticks([-1, 0, 1] if res == 'pct' else [-3, 0, 3])
    a.set_ylim(*ylim); a.set_xlim(*xlim); a.tick_params(labelbottom=False)
    if ylab:
        a.set_ylabel('rate / off-res. level'); ar.set_ylabel('res. (%)' if res == 'pct' else r'res. ($\sigma$)')
    else:
        a.tick_params(labelleft=False); ar.tick_params(labelleft=False)
    if xlab: ar.set_xlabel(xlabel)
    else: ar.tick_params(labelbottom=False)
    if tl: a.text(0.03, 0.04, tl(D), transform=a.transAxes, fontsize=FS_SMALL, va='bottom', color=tl_color(D) if tl_color else C['ink'])
    if tr: a.text(0.97, 0.04, tr(D), transform=a.transAxes, fontsize=FS_SMALL, va='bottom', ha='right')
    save_panel(f, fig_name, key)

def prdb_grid(fig_name, rows, x0=3.0, y0=3.0, gap_x=1.2, gap_y=2.0, letters=True):
    """Place pngs row by row, each next to the previous one; returns the layout list."""
    lay, y, n = [], y0, 0
    for keys in rows:
        x, hmax = x0, 0
        for k in keys:
            w, h = panel_size_mm(fig_name, k); lay.append((k, x, y, 'abcdefghijklmnop'[n] if letters else '')); n += 1
            x += w + gap_x; hmax = max(hmax, h)
        y += hmax + gap_y
    return lay

xy = lambda D: f"({round(D['x_mm']) + 0:+d}, {round(D['y_mm']) + 0:+d}) mm\n$g$ = {D['g']:.2f}"
fechi = lambda D: f"Fe {D['fe_nm']:.0f} nm\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}"

# %% [markdown]
# ### PRD Fig. 10 — nine 8x8 tiles of the fine scan with the measurement model

# %%
F10 = 'prd_10_tile_fits_grid'; K10 = [f'{"abcdefghi"[n]}_tile_r{n // 3}c{n % 3}' for n in range(9)]
for n, k in enumerate(K10):
    r, c = divmod(n, 3)
    prdb_fit_panel(F10, k, 55, 39, (0.71, 1.06), (-5.0, 5.0), ylab=(c == 0), xlab=(r == 2), tl=xy, tr=fechi)

# %%
assemble(F10, prdb_grid(F10, [K10[0:3], K10[3:6], K10[6:9]], x0=3.0, gap_x=3.0, gap_y=4.0), COL2_MM)

# %% [markdown]
# ### PRD Fig. 11 — the same place as one pixel and as 4x4, 8x8, 16x16 tiles

# %%
F11 = 'prd_11_grouping'; K11 = ['a_group1', 'b_group4', 'c_group8', 'd_group16']
for n, k in enumerate(K11):
    g = load(F11, k)['group']
    name = 'single pixel' if g == 1 else f'{g}$\\times${g} tile'
    prdb_fit_panel(F11, k, 42, 40, (0.77, 1.10), (-4.6, 4.6), ylab=(n == 0), res='sigma', res_lim=4.5, xlabel='velocity seen (mm/s)', ms=0.9,
                   tl=lambda D, name=name: f"{name}\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}", tr=lambda D: f"error/point\n{D['err_per_point_pct']:.2g} %")

# %%
D = load(F11, 'd_group16'); print(f"centre ({D['x_mm']:+.1f}, {D['y_mm']:+.1f}) mm, g = {D['g']:.2f}  -> caption")
assemble(F11, prdb_grid(F11, [K11], x0=3.0, gap_x=3.0), COL2_MM)

# %% [markdown]
# ### PRD Fig. 12 — step 03c per-pixel fits (six pixels) and the models on the drive / seen axes

# %%
F12 = 'prd_12_pixel_examples'; K12 = ['a1_pixel_bare_low', 'a2_pixel_bare_median', 'a3_pixel_bare_high', 'a4_pixel_Au_low', 'a5_pixel_Au_median', 'a6_pixel_Au_high']
for n, k in enumerate(K12):
    r, c = divmod(n, 3)
    prdb_fit_panel(F12, k, 55, 38, (0.72, 1.12), (-5.3, 5.3), ylab=(c == 0), xlab=(r == 1), res='sigma', res_lim=4.5, xlabel='velocity seen by the pixel (mm/s)', ms=0.8,
                   tl=lambda D: f"{D['side']}, {D['which']} $g$\n({D['x_mm']:+.1f}, {D['y_mm']:+.1f}) mm",
                   tl_color=lambda D: C['au_text'] if D['side'] == 'Au' else C['ink'],
                   tr=lambda D: f"$g$ = {D['g']:.2f}, Fe {D['fe_nm']:.0f} nm\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}")

# %%
cols12 = plt.cm.viridis(np.linspace(0.0, 0.85, 3))
for key, vk, xl in (('b_models_drive_axis', 'v_drive', 'drive velocity (mm/s)'), ('c_models_seen_axis', 'v_seen', 'velocity seen by the pixel (mm/s)')):
    D = load(F12, key); fig_, ax = panel(81, 38)
    for j, cv in enumerate(D['curves']):
        ax.plot(-np.asarray(cv[vk]), cv['model_drive'],   # usual convention: v -> -v
                lw=0.7, color=cols12[j % 3], ls='-' if cv['side'] == 'bare' else (0, (3, 1.5)), label=f"{cv['side']}, $g$ = {cv['g']:.2f}")
    ax.set_xlim(-5.2, 5.2); ax.set_xlabel(xl)
    if key.startswith('b'):
        ax.set_ylabel('model (norm.)'); hs, ls = ax.get_legend_handles_labels(); ax.legend(hs[:3], ls[:3], loc='lower left', handlelength=2.0)
    else:
        ax.tick_params(labelleft=False); hs, ls = ax.get_legend_handles_labels(); ax.legend(hs[3:], ls[3:], loc='lower right', handlelength=2.0)
    ax.set_ylim(0.62, 1.02)
    save_panel(fig_, F12, key)

# %%
lay12 = prdb_grid(F12, [K12[:3], K12[3:]], x0=3.0, gap_x=3.0, gap_y=3.0, letters=False)
lay12 = [(k, x, y, 'a' if k == K12[0] else '') for k, x, y, _ in lay12]
yb = max(y for _, _, y, _ in lay12) + panel_size_mm(F12, K12[3])[1] + 4.0
wb = panel_size_mm(F12, 'b_models_drive_axis')[0]
lay12 += [('b_models_drive_axis', 3.0, yb, 'b'), ('c_models_seen_axis', 3.0 + wb + 2.0, yb, 'c')]
assemble(F12, lay12, COL2_MM)

# %% [markdown]
# ### PRD Fig. 13 — step 03c parameter maps

# %%
F13 = 'prd_13_pixel_maps'
P13 = [('a_amplitude', 'viridis', '$s$', lambda D: f"$s$ ($10^{{-4}}$): median {D['median']:.2f}, err. {D['rel_err_pct']:.1f} %"),
       ('b_fe_thickness', 'YlGnBu', 'Fe (nm)', lambda D: f"median {D['median']:.0f} nm, err. {D['err_nm']:.0f} nm"),
       ('c_chi2', 'RdBu_r', r'$\chi^2/\nu$', lambda D: f"median {D['median']:.3f} ($\\nu$ = {D['nu']})"),
       ('d_velocity_fraction', 'magma', '$g$', lambda D: f"$g$ = {D['gmin']:.2f} – {D['gmax']:.2f}")]
for n, (key, cm, cbl, txt) in enumerate(P13):
    D = load(F13, key); fig_, ax = panel(33, 30)
    im = ax.imshow(D['image'], extent=D['extent_mm'], cmap=cm, vmin=D['lim'][0], vmax=D['lim'][1], interpolation='nearest')
    ax.set_xlim(-19.2, 19.2); ax.set_ylim(17.6, -17.6); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15]); ax.set_xlabel('x (mm)')
    if n == 0: ax.set_ylabel('y (mm)')
    else: ax.tick_params(labelleft=False)
    ax.text(0.5, 1.02, txt(D), transform=ax.transAxes, fontsize=FS_SMALL, ha='center', va='bottom')
    cbar(fig_, ax, im, cbl)
    save_panel(fig_, F13, key)

# %%
assemble(F13, prdb_grid(F13, [[k for k, *_ in P13]], x0=3.0, gap_x=10.0), COL2_MM)   # colour bars sit outside the png's tight box

# %% [markdown]
# ### PRD Fig. 14 — nightly 12-step scan with the model; v2 depth-ratio spatial response

# %%
F14 = 'prd_14_nightly_depth'; D = load(F14, 'a_nightly_scan'); D = {**D, 'v_mm_s': -np.asarray(D['v_mm_s']), 'model_v': -np.asarray(D['model_v'])}   # usual velocity convention (user 2026-12-12): v > 0 = source toward the absorber = -(the chain's axis)
style(); fig_ = plt.figure(figsize=(72 * MM, 48 * MM)); gs = fig_.add_gridspec(2, 1, height_ratios=[3, 1.3], hspace=0)
a = fig_.add_subplot(gs[0]); ar = fig_.add_subplot(gs[1], sharex=a)
a.plot(D['model_v'], D['model'], color=C['fit'], lw=0.6, zorder=2)
f_, d_ = D['in_fit'], D['depth_step']
for u, mfc, mec in ((d_, C['data'], C['data']), (f_ & ~d_, C['grey'], C['grey']), (~f_, 'w', C['grey'])):
    a.errorbar(D['v_mm_s'][u], D['rate'][u], D['err'][u], fmt='o', ms=1.8, mfc=mfc, mec=mec, mew=0.5, ecolor=C['grey'], elinewidth=0.4, zorder=3)
    ar.plot(D['v_mm_s'][u], D['residual_pct'][u], 'o', ms=1.4, mfc=mfc, mec=mec, mew=0.5)
ar.axhline(0, color=C['fit'], lw=0.45)
a.set_ylabel('rate / off-res. level'); a.tick_params(labelbottom=False); ar.set_ylabel('res. (%)'); ar.set_xlabel('velocity (mm/s)')
a.text(0.97, 0.05, f"whole detector\n$\\chi^2/\\nu$ = {D['chi2_dof']:.0f} ($\\nu$ = {D['nu']})", transform=a.transAxes, ha='right', va='bottom', fontsize=FS_SMALL)
a.text(0.03, 0.05, 'black: depth steps\ngrey: fitted\nopen: not fitted', transform=a.transAxes, fontsize=FS_SMALL, va='bottom')
save_panel(fig_, F14, 'a_nightly_scan')

# %%
D = load(F14, 'b_depth_ratio_map'); fig_, ax = panel(44, 41)
im = ax.imshow(D['image_pct'], extent=D['extent_mm'], cmap='RdBu_r', vmin=D['lim'][0], vmax=D['lim'][1], interpolation='nearest')
ax.set_xlim(-19.2, 19.2); ax.set_ylim(17.6, -17.6); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15]); ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.text(0.5, 1.02, 'depth: measured / model', transform=ax.transAxes, ha='center', va='bottom', fontsize=FS_SMALL)
cbar(fig_, ax, im, '%')
save_panel(fig_, F14, 'b_depth_ratio_map')

# %%
D = load(F14, 'c_depth_ratio_pulls'); fig_, ax = panel(34, 41)
ax.hist(D['pull'], bins=np.linspace(-16, 16, 65), density=True, color=C['band2'], ec='none')
xx = np.linspace(-16, 16, 400); ax.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color=C['ink'], lw=0.6)
ax.set_xlabel('(ratio $-$ 1) / error'); ax.set_ylabel('tiles (norm.)'); ax.set_yticks([0, 0.2, 0.4]); ax.set_ylim(0, 0.56)
ax.text(0.03, 0.97, f"{D['n_tiles']} tiles\ntile error {D['tile_err_pct']:.2f} %\nstructure {D['structure_pct']:.2f} %", transform=ax.transAxes, va='top', fontsize=FS_SMALL)
save_panel(fig_, F14, 'c_depth_ratio_pulls')

# %%
w14 = [panel_size_mm(F14, k)[0] for k in ('a_nightly_scan', 'b_depth_ratio_map')]
assemble(F14, [('a_nightly_scan', 3.0, 3.0, 'a'), ('b_depth_ratio_map', 3.0 + w14[0] + 5.0, 3.0, 'b'), ('c_depth_ratio_pulls', 3.0 + w14[0] + 5.0 + w14[1] + 11.0, 3.0, 'c')], COL2_MM)

# %% [markdown]
# ### PRD Fig. 15 — the velocity axis

# %%
F15 = 'prd_15_velocity_axis'; D = load(F15, 'a_velocity_vs_vpp')
style(); fig_ = plt.figure(figsize=(90 * MM, 50 * MM)); gs = fig_.add_gridspec(2, 1, height_ratios=[2, 1], hspace=0)
a = fig_.add_subplot(gs[0]); ab = fig_.add_subplot(gs[1], sharex=a)
a.plot(D['vpp_fine'], D['v_fine_smooth'], color=C['fit'], lw=0.6, zorder=2, label='fine scan, smooth (model)')
a.plot(D['vpp_fine'], D['v_fine_reading'], 'o', ms=1.2, mfc='none', mec=C['ink'], mew=0.35, zorder=3, label='fine scan, per setting')
a.plot(D['vpp_main'], D['v_main'], 's', ms=1.8, color=C['det'], zorder=4, label='main-data period')
a.set_ylabel('velocity (mm/s)'); a.tick_params(labelbottom=False); a.legend(loc='upper left', handlelength=1.4)
ins = a.inset_axes([0.64, 0.10, 0.33, 0.40])
ins.plot(D['vpp_fine'], D['v_fine_smooth'], color=C['fit'], lw=0.6); ins.plot(D['vpp_fine'], D['v_fine_reading'], 'o', ms=1.2, mfc='none', mec=C['ink'], mew=0.35)
ins.plot(D['vpp_main'], D['v_main'], 's', ms=1.6, color=C['det']); ins.axvline(1.8, color=C['grey'], lw=0.4, ls=':')
ins.set_xlim(0, 3.2); ins.set_ylim(0, 0.31); ins.set_xticks([0, 1.8, 3]); ins.set_xticklabels(['0', '1.8', '3']); ins.tick_params(labelsize=FS_SMALL - 0.5, length=1.2)
m = D['vpp_fine'] > 0.2; mm_ = D['vpp_main'] > 0.2
ab.plot(D['vpp_fine'][m], 1e3 * D['v_fine_smooth'][m] / D['vpp_fine'][m], color=C['fit'], lw=0.6)
ab.plot(D['vpp_fine'][m], 1e3 * D['v_fine_reading'][m] / D['vpp_fine'][m], 'o', ms=1.2, mfc='none', mec=C['ink'], mew=0.35)
ab.plot(D['vpp_main'][mm_], 1e3 * D['v_main'][mm_] / D['vpp_main'][mm_], 's', ms=1.8, color=C['det'])
ab.set_ylabel(r'$v/V_{pp}$ ($\mu$m/s/V)'); ab.set_xlabel('set amplitude $V_{pp}$ (V)'); ab.set_xlim(-0.5, 38.5)
fig_.align_ylabels([a, ab])
save_panel(fig_, F15, 'a_velocity_vs_vpp')

# %%
import matplotlib.dates as mdates
D = load(F15, 'b_daily_velocity'); fig_, b = panel(76, 47)
other = ~np.isin(D['dates_all'], D['dates_used'])
b.plot(D['dates_all'][other], 1e3 * D['v_all'][other], 'o', ms=1.5, mfc='none', mec=C['grey'], mew=0.4, label='other days')
b.plot(D['dates_used'], 1e3 * D['v_used'], 'o', ms=1.6, color=C['det'], mec='none', label=f"{len(D['dates_used'])} analysed days")
b.axhline(1e3 * D['v1'], color=C['ink'], lw=0.4, ls='--'); b.text(D['dates_all'][0], 1e3 * D['v1'] + 0.04, 'whole-period value', fontsize=FS_SMALL, va='bottom')
b.set_ylabel(r'lock-in velocity at 1.8 V ($\mu$m/s)'); b.legend(loc='lower left')
b.xaxis.set_major_locator(mdates.MonthLocator()); b.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
b.text(0.97, 0.95, f"April $\\to$ August mean: {100 * D['apr_to_aug']:+.2f} %", transform=b.transAxes, ha='right', va='top', fontsize=FS_SMALL)
save_panel(fig_, F15, 'b_daily_velocity')

# %%
assemble(F15, prdb_grid(F15, [['a_velocity_vs_vpp', 'b_daily_velocity']], x0=3.0, gap_x=5.0), COL2_MM)

# %% [markdown]
# ### PRD Fig. 16 — measurement-model ingredients

# %%
F16 = 'prd_16_model_ingredients'; D = load(F16, 'a_T0'); D = {**D, 'v_mm_s': -np.asarray(D['v_mm_s'])}; fig_, a = panel(70, 42)   # usual velocity convention (user 2026-12-12): v > 0 = source toward the absorber = -(the chain's axis)
for t, ls, col in ((400, (0, (3, 1.5)), C['grey']), (605, '-', C['ink']), (800, (0, (1, 1)), C['grey'])):
    a.plot(D['v_mm_s'], D['T'][t], ls=ls, color=col, lw=0.7 if t == 605 else 0.6, label=f'{t} nm')
a.set_xlim(-7, 7); a.set_xlabel('source-absorber velocity (mm/s)'); a.set_ylabel('transmission $T_0$'); a.legend(loc='lower left', handlelength=1.8)
save_panel(fig_, F16, 'a_T0')

# %%
D = load(F16, 'b_drive_exposure'); fig_, b = panel(40, 42); P_, TAU = D['period_ms'], D['exposure_ms']
t = np.linspace(-5, 5, 1000)
for t0, col, nm in ((0.0, C['fw'], 'fw'), (P_ / 2, C['bw'], 'bw'), (-P_ / 2, C['bw'], 'bw')):
    b.axvspan(t0 - TAU / 2, t0 + TAU / 2, color=col, alpha=0.15, lw=0, zorder=0)
    b.text(t0, 1.12 if nm == 'fw' else -1.32, nm, ha='center', fontsize=FS_SMALL, color=col)
b.plot(t, np.cos(2 * np.pi * t / P_), color=C['ink'], lw=0.7)
b.annotate('', xy=(-TAU / 2, 0.2), xytext=(TAU / 2, 0.2), arrowprops=dict(arrowstyle='<->', lw=0.4, color=C['ink']))
b.text(0, 0.28, f'{TAU:.1f} ms', ha='center', fontsize=FS_SMALL)
b.set_xlabel('time (ms)'); b.set_ylabel('velocity / amplitude'); b.set_ylim(-1.45, 1.3); b.set_xlim(-5, 5)
save_panel(fig_, F16, 'b_drive_exposure')

# %%
D = load(F16, 'c_averaging'); fig_, c = panel(46, 42)
c.plot(D['amplitude_mm_s'], D['constant'], color=C['grey'], lw=0.7, label='constant velocity')
c.plot(D['amplitude_mm_s'], D['exposure'], color=C['det'], lw=0.7, label='exposure average')
c.plot(D['amplitude_mm_s'], D['smear'], color=C['fit'], lw=0.7, ls=(0, (3, 1.5)), label='+ smear')
c.set_xlim(0, 5); c.set_xlabel('drive amplitude (mm/s)'); c.set_ylabel('transmission $T$, 605 nm'); c.legend(loc='lower right', handlelength=1.6)
save_panel(fig_, F16, 'c_averaging')

# %%
assemble(F16, prdb_grid(F16, [['a_T0', 'b_drive_exposure', 'c_averaging']], x0=3.0, gap_x=5.0), COL2_MM)

# %% [markdown]
# ### PRD Fig. 17 — tilted effective drive axis: sketch (vector), g map, schematic dips

# %%
F17 = 'prd_17_drive_tilt'; D = load(F17, 'b_g_map'); fig_, b = panel(44, 41)
im = b.imshow(D['image'], extent=D['extent_mm'], cmap='viridis', vmin=0.5, vmax=1.1, interpolation='nearest')
b.contour(D['contour_x'], D['contour_x'], D['contour_g'], levels=D['levels'], colors='w', linewidths=0.4)
b.set_xlim(-18.6, 18.6); b.set_ylim(18.6, -18.6); b.set_xticks([-15, 0, 15]); b.set_yticks([-15, 0, 15]); b.set_xlabel('x (mm)'); b.set_ylabel('y (mm)')
b.text(0.02, 1.015, 'top', transform=b.transAxes, fontsize=FS_SMALL, va='bottom')
cbar(fig_, b, im, '$g$')
save_panel(fig_, F17, 'b_g_map')

# %%
D = load(F17, 'c_schematic_dips'); fig_, c = panel(44, 41); V = np.linspace(-1.2, 1.2, 600)
for gg, col, name in ((D['g_top'], C['fw'], 'top'), (D['g_bottom'], C['bw'], 'bottom')):
    c.plot(V, 1 - D['depth'] / (1 + (gg * V / D['gamma']) ** 2), color=col, lw=0.8, label=f'{name}: {gg:.2f}')
c.axvline(D['v_op'], color=C['grey'], lw=0.4, ls=(0, (2, 2))); c.text(D['v_op'] + 0.05, 0.86, 'operating\npoint', fontsize=FS_SMALL, color=C['grey'], va='bottom')
c.set_xlabel('drive velocity (mm/s)'); c.set_ylabel('transmission (schematic)'); c.set_yticks([0.85, 0.9, 0.95, 1.0])
c.legend(loc='lower left', handlelength=0.8, title='$g$'); c.set_xlim(-1.2, 1.2); c.set_ylim(0.8, 1.025)
save_panel(fig_, F17, 'c_schematic_dips')

# %%
A17 = load(F17, 'a_sketch'); wa, ha = SK.DRIVE_TILT_MM; wb = panel_size_mm(F17, 'b_g_map')[0]
assemble(F17, [('a_sketch', 3.0, 3.0, 'a'), ('b_g_map', 3.0 + wa + 6.0, 8.0, 'b'), ('c_schematic_dips', 3.0 + wa + 6.0 + wb + 11.0, 8.0, 'c')], COL2_MM,
         vector={'a_sketch': (lambda ax: SK.draw_drive_tilt(ax, **A17), wa, ha)})
