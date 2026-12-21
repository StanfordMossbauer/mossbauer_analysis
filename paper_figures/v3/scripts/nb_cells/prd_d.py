# %% [markdown]
# ## PRD Fig. 30 — the sample RTDs over the run: absolute T and Delta T across the sample (daily means, operating minutes)

# %%
import pandas as pd
import sketches_prd_d as SK
from figkit import panel_size_mm
def stacked(fig, keys, left=4.0, top=3.5, gap=2.5):
    """strips one above the other, left-aligned (the y label sits at a fixed offset from each axes)"""
    out, y = [], top
    for k in keys:
        w, h = panel_size_mm(fig, k); out.append((k, left, y, k[0])); y += h + gap
    return out
MONTHS = pd.to_datetime(['2026-04-01', '2026-05-01', '2026-06-01', '2026-07-01', '2026-08-01', '2026-09-01'])
def time_strip(D, y, lo, hi, col, name, ylabel, w=160, h=17, bottom=False, sym=False):
    fig_, ax = panel(w, h); fig_.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.fill_between(D['day'], lo, hi, color=col, alpha=0.22, lw=0, step='mid')
    ax.plot(D['day'], y, color=col, lw=0.6, drawstyle='steps-mid')
    g = D['gap']; ax.axvspan(pd.Timestamp(g[0]), pd.Timestamp(g[1]).ceil('D'), color=C['light'], lw=0, zorder=0)
    ax.set_xlim(pd.Timestamp('2026-04-01'), pd.Timestamp('2026-09-12')); ax.set_xticks(MONTHS)
    ax.set_xticklabels(['Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep'] if bottom else [])
    ax.text(0.995, 0.92, name, transform=ax.transAxes, fontsize=FS, va='top', ha='right', color=col, bbox=dict(fc='white', ec='none', pad=0.4, alpha=0.85))
    ax.set_ylabel(ylabel); ax.yaxis.set_label_coords(-0.045, 0.5)          # fixed offset -> strips align when left-aligned
    if not sym:
        y0, y1 = np.nanmin(lo), np.nanmax(hi); r = (y1 - y0) or 0.02 * abs(y1); ax.set_ylim(y0 - 0.08 * r, y1 + 0.45 * r)
    if sym:
        sel = np.isfinite(lo) & np.isfinite(hi); yl = np.nanpercentile(np.abs(np.r_[lo[sel], hi[sel]]), 99.5) * 1.25; ax.set_ylim(-yl, yl)
    return fig_, ax
FIG = 'prd_30_temperature_stability'
for key in ('a_abs', 'b_diff'):
    D = load(FIG, key); col = {'a': C['source'], 'b': C['det']}[key[0]]
    fig_, ax = time_strip(D, D['mean_mK'], D['mean_mK'] - D['sd_mK'], D['mean_mK'] + D['sd_mK'], col,
                          f"{D['name']}   (day-to-day rms {D['day_to_day_rms_mK']:.2g} mK)", r'change (mK)', w=152, h=24,
                          bottom=key == 'b_diff', sym=True)
    for t in D['main']: ax.axvline(pd.Timestamp(t), color=C['grey'], lw=0.4, ls=(0, (2, 2)))
    if key == 'b_diff':                       # what Delta T does to the line: second-order Doppler, 2.44e-15 of E per K
        a2 = ax.twinx(); y0, y1 = ax.get_ylim(); k = 1e-3 * D['sod_per_K'] / 1e-19
        a2.set_ylim(y0 * k, y1 * k); a2.set_ylabel(r'$\Delta E/E$ ($10^{-19}$)'); a2.tick_params(labelsize=FS_SMALL)
        ax.tick_params(right=False)
    save_panel(fig_, FIG, key)

# %%
assemble(FIG, stacked(FIG, ('a_abs', 'b_diff')), COL2_MM)

# %% [markdown]
# ## PRD Fig. 31 — heating of the sample by the piezo drive

# %%
FIG = 'prd_31_drive_heating'
D = load(FIG, 'a_nightly'); M = D['minutes']
style(); fig_ = plt.figure(figsize=(58 * MM, 48 * MM)); gs = fig_.add_gridspec(2, 1, height_ratios=[0.35, 1], hspace=0.08)
a0 = fig_.add_subplot(gs[0]); a1 = fig_.add_subplot(gs[1], sharex=a0)
a0.plot(M, D['vpp'], color=C['ink'], lw=0.6, drawstyle='steps-post'); a0.set_ylabel(r'$V_\mathrm{pp}$ (V)')
a0.set_ylim(-1, 16); a0.set_yticks([0, 13.5]); a0.set_yticklabels(['0', '13.5']); a0.tick_params(labelbottom=False)
for ax in (a0, a1): ax.axvspan(*D['scan_minutes'], color=C['light'], lw=0, zorder=0)
a1.fill_between(M, D['mean_mK'] - D['sem_mK'], D['mean_mK'] + D['sem_mK'], color=C['source'], alpha=0.25, lw=0)
a1.plot(M, D['mean_mK'], color=C['source'], lw=0.7, label=f"measured, {D['n_nights']} nights")
a1.plot(M, D['model_mK'], color=C['ink'], lw=0.6, ls=(0, (3, 1.5)), label='thermal model')
a1.axhline(0, color=C['grey'], lw=0.3)
a1.set_xlabel('minutes from scan start'); a1.set_ylabel('sample excess (mK)'); a1.set_xlim(-120, 180); a1.set_ylim(-0.18, 0.5)
a1.legend(loc='upper left', handlelength=1.4, borderaxespad=0.2)
save_panel(fig_, FIG, 'a_nightly')

# %%
D = load(FIG, 'b_september')
style(); fig_ = plt.figure(figsize=(72 * MM, 50 * MM)); gs = fig_.add_gridspec(2, 1, height_ratios=[0.35, 1], hspace=0.08)
b0 = fig_.add_subplot(gs[0]); b1 = fig_.add_subplot(gs[1], sharex=b0)
b0.plot(D['time'], D['vpp'], color=C['ink'], lw=0.25); b0.set_ylabel(r'$V_\mathrm{pp}$ (V)'); b0.set_ylim(-2, 40); b0.set_yticks([0, 20, 38]); b0.tick_params(labelbottom=False)
b1.plot(D['time'], D['excess_10min_mK'], color=C['source'], lw=0.5, label='measured (10 min)')
b1.plot(D['time'], D['model_mK'], color=C['ink'], lw=0.7, ls=(0, (3, 1.5)),
        label=rf"model $\propto V_\mathrm{{pp}}^{{{D['power']:.2f}}}$, $\tau$ = {D['tau_min']/60:.1f} h")
b1.text(0.98, 0.95, rf"$\chi^2/\nu$ = {D['chi2_nu']:.0f}" + '\n(vs. white noise)', transform=b1.transAxes, fontsize=FS_SMALL, va='top', ha='right')
b1.set_ylabel('sample excess (mK)'); b1.set_ylim(-8, 55); b1.legend(loc='upper left', handlelength=1.4, borderaxespad=0.2)
tk = pd.to_datetime(['2026-09-07', '2026-09-09', '2026-09-11', '2026-09-13']); b1.set_xticks(tk); b1.set_xticklabels(['Sep 7', 'Sep 9', 'Sep 11', 'Sep 13'])
b1.set_xlim(D['time'][0], D['time'][-1])
save_panel(fig_, FIG, 'b_september')

# %%
D = load(FIG, 'c_steady_state')
fig_, c = panel(50, 50)
c.fill_between(D['vpp'], D['lo_mK'], D['hi_mK'], color=C['band2'], lw=0, alpha=0.7)
c.loglog(D['vpp'], D['excess_mK'], color=C['det'], lw=0.8)
for (lab, fx, fy), (v, h) in zip((('operating\n1.8 V', 1.3, 0.12), ('top nightly\nstep', 0.8, 0.07)), (D['points']['operating'], D['points']['top_nightly'])):
    c.plot(v, h, 'o', ms=2.2, color=C['ink'])
    c.annotate(lab, (v, h), xytext=(v * fx, h * fy), fontsize=FS_SMALL, ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.3, color=C['grey']))
v, h = D['fine_scan']; c.plot(v, h, 's', ms=2.4, mfc='white', mec=C['source'], mew=0.7)
c.annotate('fine scan\n(measured)', (v, h), xytext=(v * 0.1, h * 2.8), fontsize=FS_SMALL, color=C['source'], va='center', arrowprops=dict(arrowstyle='-', lw=0.3, color=C['grey']))
c.set_xlabel(r'drive amplitude $V_\mathrm{pp}$ (V)'); c.set_ylabel('steady-state excess (mK)'); c.set_xlim(1, 40); c.set_ylim(1e-3, 300)
save_panel(fig_, FIG, 'c_steady_state')

# %%
assemble(FIG, [('a_nightly', 3, 3, 'a'), ('b_september', 62, 3, 'b'), ('c_steady_state', 130.5, 3, 'c')], COL2_MM)

# %% [markdown]
# ## PRD Fig. 32 — RTD Wheatstone bridges and the excitation reversal (drawn as vectors)

# %%
assemble('prd_32_rtd_bridge', [('a_abs_bridge', 3, 3, 'a'), ('b_diff_bridge', 92, 3, 'b'), ('c_timing', 5, 56, 'c')], COL2_MM,
         vector={'a_abs_bridge': (SK.draw_abs_bridge, *SK.BRIDGE_MM), 'b_diff_bridge': (SK.draw_diff_bridge, *SK.BRIDGE_MM),
                 'c_timing': (SK.draw_timing, *SK.TIMING_MM)})

# %% [markdown]
# ## PRD Fig. 33 — technical scheme (drawn as vectors)

# %%
assemble('prd_33_technical_scheme', [('a_scheme', 0, 1, '')], COL2_MM, vector={'a_scheme': (SK.draw_scheme, *SK.SCHEME_MM)})

# %% [markdown]
# ## PRD Fig. 40 — environment and drive monitors (daily mean and 5-95 % range, operating minutes)

# %%
FIG = 'prd_40_environment'
KEYS = ('a_room_T', 'b_chamber_T', 'c_room_H', 'd_H', 'e_pressure', 'f_slow_piezo', 'g_lockin_A')
for key in KEYS:
    D = load(FIG, key); col = C.get(D['color'], D['color'])
    name, unit = (D['label'].rsplit(' (', 1) + [''])[:2] if ' (' in D['label'] else (D['label'], 'rel.)')
    fig_, ax = time_strip(D, D['mean'], D['q05'], D['q95'], col, name, unit.rstrip(')'), h=12, bottom=key == KEYS[-1])
    ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    save_panel(fig_, FIG, key)

# %%
assemble(FIG, stacked(FIG, KEYS), COL2_MM)
