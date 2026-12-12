# %% [markdown]
# ## PRD Figs. 1-6 (group a: chain steps 01, 01a, 01b, 02, 04) — helpers

# %%
def pa_map(D, w=40, title=None, cmap='viridis', ylabel=True, ticks=None, sides=True):
    """Detector map in the physical layout (right half = Au side, y downward) with an inset colour bar."""
    fig_, ax = panel(w, w * 35.2 / 38.4)
    im = ax.imshow(D['image'], extent=D['extent_mm'], cmap=D.get('cmap', cmap), vmin=D['lim'][0], vmax=D['lim'][1], interpolation='nearest')
    ax.set_xlim(-19.2, 19.2); ax.set_ylim(17.6, -17.6); ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15]); ax.set_xlabel('x (mm)')
    if ylabel: ax.set_ylabel('y (mm)')
    else: ax.tick_params(labelleft=False)
    if sides:
        ax.text(0.02, 1.015, 'bare', transform=ax.transAxes, fontsize=FS_SMALL, va='bottom')
        ax.text(0.98, 1.015, 'Au side', transform=ax.transAxes, fontsize=FS_SMALL, va='bottom', ha='right', color=C['au_text'])
    cb = cbar(fig_, ax, im, '', ticks=ticks)
    cb.ax.text(0.0, 1.04, title if title is not None else D['label'], transform=cb.ax.transAxes, fontsize=FS_SMALL, ha='left', va='bottom')
    return fig_, ax

# %% [markdown]
# ## PRD Fig. 1 — the balanced 14.4 keV window (step 01)

# %%
D = load('prd_01_energy_windows', 'a_main_spectrum'); S = 1e4
fig_, a = panel(72, 30)
a.axvspan(D['lo'], D['hi'], color=C['band2'], alpha=0.55, lw=0)
a.plot(D['E_adu'], S * D['rate'], color=C['data'], lw=0.7, drawstyle='steps-mid')
a.plot([D['lo'], D['hi']], [S * D['height_lo']] * 2, color=C['fit'], lw=0.5, ls=(0, (2, 1.5)), marker='o', ms=1.6)
a.set_xlim(100, 400); a.set_ylim(0, None); a.set_xlabel('energy (ADU)'); a.set_ylabel('rate per 2 ADU\n($10^{-4}$/(pixel mCi ms))')
a.text(0.98, 0.95, f"main data, fw + bw, pixel at ({D['pixel_mm'][0]:+.0f}, {D['pixel_mm'][1]:+.0f}) mm", transform=a.transAxes, ha='right', va='top', fontsize=FS_SMALL)
a.text(0.98, 0.78, f"window $\\mu-3\\sigma$ ... $\\mu+{D['k_hi']:.2f}\\sigma$\n({D['lo']:.0f}-{D['hi']:.0f} ADU)\nequal heights at the edges",
       transform=a.transAxes, ha='right', va='top', fontsize=FS_SMALL)
save_panel(fig_, 'prd_01_energy_windows', 'a_main_spectrum')

# %%
D = load('prd_01_energy_windows', 'b_on_off'); S = 1e4
fig_, b = panel(72, 30)
b.axvspan(D['lo'], D['hi'], color=C['band2'], alpha=0.55, lw=0)
b.errorbar(D['E_adu'], S * D['diff'], S * D['err'], fmt='o', ms=1.0, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3)
b.plot(D['E_adu'], S * D['model'], color=C['fit'], lw=0.7); b.axhline(0, color=C['grey'], lw=0.3)
b.set_xlim(100, 400); b.set_xlabel('energy (ADU)'); b.set_ylabel('OFF $-$ ON per 2 ADU\n($10^{-4}$/(pixel mCi ms))')
b.text(0.98, 0.95, f"nightly scan, same pixel\nGaussian + step\n$\\mu$ = {D['mu']:.1f}, $\\sigma$ = {D['sigma']:.1f} ADU\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f} ($\\nu$ = {D['nu']})",
       transform=b.transAxes, ha='right', va='top', fontsize=FS_SMALL)
save_panel(fig_, 'prd_01_energy_windows', 'b_on_off')

# %%
for j, (key, tk) in enumerate((('c_mu_map', [200, 230, 260]), ('d_sigma_map', [12, 17, 22]), ('e_width_map', [45, 60, 75, 90]))):
    D = load('prd_01_energy_windows', key)
    fig_, ax = pa_map(D, w=48, ticks=tk, ylabel=(j == 0))
    save_panel(fig_, 'prd_01_energy_windows', key)

# %%
assemble('prd_01_energy_windows', [('a_main_spectrum', 3, 3, 'a'), ('b_on_off', 92, 3, 'b'),
                                   ('c_mu_map', 3, 40, 'c'), ('d_sigma_map', 64, 40, 'd'), ('e_width_map', 119, 40, 'e')], COL2_MM)

# %% [markdown]
# ## PRD Fig. 2 — fw/bw energy offset and width difference (step 01a)

# %%
for j, (key, tk) in enumerate((('a_eps_map', [-40, -20, 0, 20, 40]), ('b_w_map', [-0.1, -0.05, 0, 0.05, 0.1]))):
    D = load('prd_02_fwbw_shape', key); D = {**D, 'image': -np.asarray(D['image'])}   # fw / bw by the usual convention (fw = toward the absorber = the chain's bw): eps, w of fw - bw flip sign
    fig_, ax = pa_map(D, w=46, cmap='RdBu_r', ticks=tk, ylabel=(j == 0))
    if j == 0:
        ax.text(0.0, -0.2, f"tile fits: median $\\chi^2/\\nu$ = {D['chi2_tile_median']:.3f} ({D['chi2_without_shape']:.2f} without $\\epsilon$, $w$)",
                transform=ax.transAxes, fontsize=FS_SMALL, va='top')
    save_panel(fig_, 'prd_02_fwbw_shape', key)

# %%
for key in ('c_eps_by_product', 'd_w_by_product'):
    D = load('prd_02_fwbw_shape', key); xs = np.array([0, 1, 2, 3, 4, 5, 6.6, 8.0])
    D = {**D, 'value': -np.asarray(D['value']), 'whole': -D['whole']}   # usual fw / bw names: sign flips
    fig_, ax = panel(46, 17)
    ax.errorbar(xs[:6], D['value'][:6], D['err'][:6], fmt='o', ms=1.8, color=C['data'], elinewidth=0.5)
    ax.errorbar(xs[6:], D['value'][6:], D['err'][6:], fmt='s', ms=1.8, color=C['det'], elinewidth=0.5)
    ax.axhline(D['whole'], color=C['fit'], lw=0.5, ls=(0, (3, 2))); ax.axhline(0, color=C['grey'], lw=0.3)
    ax.set_ylabel(D['ylabel']); ax.set_xticks(xs); ax.set_xlim(-0.6, 8.7)
    if key.startswith('c'):
        ax.tick_params(labelbottom=False); ax.text(0.03, 0.06, 'dashed: whole main data', transform=ax.transAxes, fontsize=FS_SMALL, color=C['fit'])
    else:
        ax.set_xticklabels(D['labels'])
    save_panel(fig_, 'prd_02_fwbw_shape', key)

# %%
assemble('prd_02_fwbw_shape', [('a_eps_map', 3, 3, 'a'), ('b_w_map', 64, 3, 'b'), ('c_eps_by_product', 131.7, 3, 'c'), ('d_w_by_product', 126, 24, 'd')], COL2_MM)

# %% [markdown]
# ## PRD Fig. 3 — pile-up (step 01b), single column

# %%
D = load('prd_03_pileup', 'a_off_on_stack')
fig_, a = panel(30, 28)
a.semilogy(D['x'], np.where(D['stack'] > 0, D['stack'], np.nan), color=C['data'], lw=0.6); a.axvline(2, color=C['fit'], lw=0.4, ls=(0, (3, 2)))
a.set_xlim(0.15, 3); a.set_ylim(3e-9, 1e-5); a.set_xlabel(r'$E/\mu$'); a.set_ylabel('OFF $-$ ON per 0.01\n(counts/(pixel mCi ms))')
a.text(1.12, 3e-6, '14.4 keV', ha='left', fontsize=FS_SMALL); a.text(2.0, 1.3e-7, 'sum\npeak', ha='center', fontsize=FS_SMALL, color=C['fit'])
save_panel(fig_, 'prd_03_pileup', 'a_off_on_stack')

# %%
D = load('prd_03_pileup', 'b_sum_peak_quintiles'); cm = plt.get_cmap('viridis')
fig_, b = panel(30, 28)
for qi in range(5): b.plot(D['x'], 1e3 * D['stacks_over_line'][qi], color=cm(qi / 4.4), lw=0.6, label=f'Q{qi + 1}')
b.set_xlim(1.4, 2.7); b.set_ylim(0, 1.15); b.set_xlabel(r'$E/\mu$'); b.set_ylabel(r'OFF $-$ ON / line (‰)')
b.legend(title='$n_3$ quintile', loc='upper right', handlelength=0.9, labelspacing=0.15)
save_panel(fig_, 'prd_03_pileup', 'b_sum_peak_quintiles')

# %%
D = load('prd_03_pileup', 'c_sum_peak_activity')
fig_, c = panel(30, 28)
c.errorbar(D['activity'], D['pct'], D['err'], fmt='o', ms=1.8, color=C['data'], elinewidth=0.5)
aa = np.linspace(0, 29, 50); c.plot(aa, np.polyval(D['line'], aa), color=C['fit'], lw=0.6)
c.set_xlim(0, 29); c.set_ylim(0, 1.5); c.set_xlabel('activity (mCi)'); c.set_ylabel('sum peak / line (%)')
c.text(0.96, 0.04, f"{D['line'][0]:.4f} %/mCi\n{D['line'][1]:+.3f} % at 0\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f} ($\\nu$ = {D['nu']})", transform=c.transAxes, va='bottom', ha='right', fontsize=FS_SMALL)
save_panel(fig_, 'prd_03_pileup', 'c_sum_peak_activity')

# %%
D = load('prd_03_pileup', 'd_loss_vs_n3'); nn = np.linspace(0.016, 0.036, 20)
fig_, d = panel(30, 28)
d.errorbar(100 * D['n3_a'], 100 * D['loss_a'], 100 * D['loss_a_err'], fmt='o', ms=1.6, color=C['det'], elinewidth=0.5, label=f"(a) 14 keV lost\n$\\chi^2/\\nu$ = {D['chi2_a']:.2f} ($\\nu$ = {D['nu_a']})")
d.errorbar(100 * D['n3_b'], -100 * D['slope_b'], 100 * D['slope_b_err'], fmt='s', ms=1.6, color=C['fit'], elinewidth=0.5, label=f"(b) fall of fw$-$bw\n$\\chi^2/\\nu$ = {D['chi2_b']:.2f} ($\\nu$ = {D['nu_b']})")
d.plot(100 * nn, 100 * (D['coef_a'][0] + D['coef_a'][1] * nn), color=C['det'], lw=0.5)
d.plot(100 * nn, -100 * (D['coef_b'][0] + D['coef_b'][1] * nn), color=C['fit'], lw=0.5, ls=(0, (3, 2)))
d.set_xlabel(r'$n_3$ ($10^{-2}$/frame/mCi)'); d.set_ylabel('% per mCi'); d.set_ylim(0, 2.0)
d.legend(loc='upper left', handlelength=1.0, labelspacing=0.3, borderaxespad=0.2)
pass
save_panel(fig_, 'prd_03_pileup', 'd_loss_vs_n3')

# %%
assemble('prd_03_pileup', [('a_off_on_stack', 3, 3, 'a'), ('b_sum_peak_quintiles', 46, 3, 'b'),
                           ('c_sum_peak_activity', 3, 35, 'c'), ('d_loss_vs_n3', 46, 35, 'd')], COL1_MM)

# %% [markdown]
# ## PRD Figs. 4 and 5 — the 122 keV and 14 keV geometry fits (steps 02, 04)

# %%
def pa_geometry(F, annot_text, ylim_f):
    for j, key in enumerate(('a_data_map', 'b_model_map', 'c_residual_map')):
        D = load(F, key); fig_, ax = pa_map(D, w=48, ylabel=(j == 0))
        sq = D['square_mm']; ax.plot(sq * np.array([-1, 1, 1, -1, -1]), sq * np.array([-1, -1, 1, 1, -1]), color=C['ink'], lw=0.4, ls=(0, (3, 2)))
        ax.plot(*D['src'], '+', color='k', ms=4, mew=0.6)
        if D['edge'] is not None: ax.plot(*D['edge'], color='w' if j < 2 else C['ink'], lw=0.6, ls=(0, (4, 2)))
        save_panel(fig_, F, key)
    for key in ('d_column_marginal', 'e_row_marginal'):
        D = load(F, key); style(); fig_ = plt.figure(figsize=(54 * MM, 40 * MM)); gs = fig_.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.07)
        ax = fig_.add_subplot(gs[0]); ar = fig_.add_subplot(gs[1], sharex=ax); x = D['coord']
        ax.fill_between(x, D['data_p10'], D['data_p90'], color=C['band2'], alpha=0.6, lw=0, label='data 10-90 %')
        ax.plot(x, D['data_med'], color=C['data'], lw=0.7, label='data median'); ax.plot(x, D['model_med'], color=C['fit'], lw=0.6, label='model median')
        ar.plot(x, D['res_pct'], color=C['data'], lw=0.5); ar.axhline(0, color=C['fit'], lw=0.5)
        for a_ in (ax, ar):
            [a_.axvline(s, color=C['grey'], lw=0.4, ls=':') for s in (-D['square_mm'], D['square_mm'])]
            if D['edge_x0'] is not None: a_.axvspan(D['edge_x0'], 19.2, color=C['au'], alpha=0.08, lw=0)
        lo_, hi_ = np.nanmin(D['data_p10']), np.nanmax(D['data_p90']); ax.set_ylim(lo_ - 0.03 * (hi_ - lo_), hi_ + 0.4 * (hi_ - lo_))
        ax.set_xlim(np.nanmin(x), np.nanmax(x)); ar.set_ylim(-3, 3); ar.set_yticks([-2, 0, 2]); ax.tick_params(labelbottom=False)
        ax.set_ylabel('intensity / median'); ar.set_ylabel('res. (%)'); ar.set_xlabel(D['xlabel'])
        ax.text(0.5, 0.04, D['note'], transform=ax.transAxes, ha='center', fontsize=FS_SMALL)
        if key.startswith('d'): ax.legend(loc='upper left', handlelength=1.0, borderaxespad=0.2, ncol=3, columnspacing=0.8)
        save_panel(fig_, F, key)
    D = load(F, 'f_residual_radius'); fig_, ax = panel(46, 36)
    for (lb, (r, v)), col in zip(D['curves'].items(), (C['bw'], C['au'])): ax.plot(r, v, '.-', color=col, ms=1.5, lw=0.5, label=lb)
    [ax.axvline(s, color=C['grey'], lw=0.4, ls=':') for s in (D['square_mm'], D['square_mm'] * np.sqrt(2))]
    ax.axhline(0, color=C['ink'], lw=0.4); ax.set_ylim(*ylim_f); ax.set_xlim(0, 24.5)
    ax.set_xlabel('distance from source foot (mm)'); ax.set_ylabel('data/model $-$ 1 (%)'); ax.legend(loc='lower center', handlelength=1.0)
    ax.text(0.03, 0.97, annot_text(D['annot']), transform=ax.transAxes, va='top', fontsize=FS_SMALL, linespacing=1.3)
    save_panel(fig_, F, 'f_residual_radius')
    assemble(F, [('a_data_map', 3, 4, 'a'), ('b_model_map', 64, 4, 'b'), ('c_residual_map', 120, 4, 'c'),
                 ('d_column_marginal', 3, 52, 'd'), ('e_row_marginal', 64, 52, 'e'), ('f_residual_radius', 125, 52, 'f')], COL2_MM)

# %%
pa_geometry('prd_04_geometry_122keV', lambda A: (f"$d_{{sd}}$ = {A['d_sd']:.3f} $\\pm$ {A['d_sd_err']:.3f} mm\nsource ({A['x_s']:+.3f}, {A['y_s']:+.3f}) mm\n"
                                                 f"$\\chi^2/\\nu$ = {A['chi2_dof']:.1f}, rms {A['rms_pct']:.2f} %"), (-3, 3))

# %%
pa_geometry('prd_05_geometry_14keV', lambda A: (f"Au edge (sample) {A['x_e']:+.3f} mm, {A['phi_e']:+.2f}$^\\circ$\n$d_{{sa}}$ = {A['d_sa']:.2f} $\\pm$ {A['d_sa_err']:.2f} mm\n"
                                                f"Au absorption {100 * A['gold_abs']:.2f} %\n$\\chi^2/\\nu$ = {A['chi2_dof']:.0f}, rms {A['rms_pct']:.2f} %"), (-3, 5.6))

# %% [markdown]
# ## PRD Fig. 6 — the Au step across the edge (step 04)

# %%
D = load('prd_06_gold_ratio', 'a_ratio_map')
fig_, ax = pa_map(D, w=50, title='data / model w/o Au', ticks=[0.88, 0.92, 0.96, 1.0, 1.04])
ax.plot(*D['edge'], color='w', lw=0.6, ls=(0, (4, 2))); ax.plot(*D['src'], '+', color='w', ms=4, mew=0.6)
save_panel(fig_, 'prd_06_gold_ratio', 'a_ratio_map')

# %%
D = load('prd_06_gold_ratio', 'b_edge_profile')
fig_, b = panel(114, 42)
b.axvspan(*D['seam_u_mm'], color=C['grey'], alpha=0.25, lw=0); b.axvspan(0, 6, color=C['au'], alpha=0.08, lw=0); b.axvline(0, color=C['au'], lw=0.6, ls=(0, (3, 2)))
b.errorbar(D['u_mm'], D['ratio'], D['err'], fmt='o', ms=1.3, mfc=C['ink'], mec='none', ecolor=C['ink'], elinewidth=0.3, label='data, |y| < 15 mm')
b.plot(D['u_mm'], D['model'], color=C['fit'], lw=0.8, label='model Au factor')
b.text(np.mean(D['seam_u_mm']), 0.62, 'detector\nseam', transform=b.get_xaxis_transform(), ha='center', fontsize=FS_SMALL, color='0.35')
b.text(0.98, 0.97, 'Au side', transform=b.transAxes, ha='right', va='top', color=C['au_text'], fontsize=FS)
b.set_xlim(-6, 6); b.set_xlabel('distance from the projected Au edge on the detector (mm)'); b.set_ylabel('14 keV data / model w/o Au')
b.legend(loc='upper right', bbox_to_anchor=(1, 0.9), handlelength=1.0)
b.text(0.02, 0.04, f"$\\chi^2/\\nu$ = {D['chi2_dof']:.0f} ($\\nu$ = {D['nu']}); Au absorption {100 * D['gold_abs']:.2f} % on axis", transform=b.transAxes, fontsize=FS_SMALL)
save_panel(fig_, 'prd_06_gold_ratio', 'b_edge_profile')

# %%
assemble('prd_06_gold_ratio', [('a_ratio_map', 3, 3, 'a'), ('b_edge_profile', 72, 3, 'b')], COL2_MM)
