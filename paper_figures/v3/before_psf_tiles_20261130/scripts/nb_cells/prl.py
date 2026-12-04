# %% [markdown]
# ## PRL Fig. 1 — set-up with the drive timing as inset (vectors in the Illustrator file), absorber stack + SEM

# %%
D = load('prl_fig1', 'd_timing'); T, TAU, V0 = D['period_ms'], D['exposure_ms'], D['v0_mm_s']
fig, c = panel(34, 11.5)                                                      # inset inside the Cu enclosure of (a), on the enclosure colour
fig.patch.set_facecolor('#fbf4ef'); c.set_facecolor('#fbf4ef')
t = np.linspace(-1.3, 8.8, 1500); v = V0 * np.cos(2 * np.pi * t / T)
c.plot(t, v, color=C['grey'], lw=0.5)
for k in range(2):
    for t0, col in ((k * T, C['fw']), (k * T + T / 2, C['bw'])):
        c.axvspan(t0 - TAU / 2, t0 + TAU / 2, color=col, alpha=0.15, lw=0)
        m = np.abs(t - t0) <= TAU / 2; c.plot(t[m], v[m], color=col, lw=1.2, solid_capstyle='round')
c.text(0, V0 * 1.15, 'fw', color=C['fw'], ha='center', va='bottom', fontsize=FS_SMALL); c.text(T / 2, -V0 * 1.15, 'bw', color=C['bw'], ha='center', va='top', fontsize=FS_SMALL)
c.annotate('', (T - TAU / 2, V0 * 1.3), (T + TAU / 2, V0 * 1.3), arrowprops=dict(arrowstyle='<|-|>', lw=0.4, color=C['ink'], mutation_scale=3))
c.text(T, V0 * 1.45, f'{TAU} ms', va='bottom', ha='center', fontsize=FS_SMALL)
c.set_xlim(-1.3, 8.8); c.set_ylim(-0.33, 0.36); c.set_yticks([-0.2, 0, 0.2]); c.set_xticks([0, 2.5, 5, 7.5])
c.set_xlabel('time (ms)'); c.set_ylabel('mm/s')
c.spines[['top', 'right']].set_visible(False); c.tick_params(top=False, right=False)
save_panel(fig, 'prl_fig1', 'd_timing', facecolor='#fbf4ef')

# %%
D = load('prl_fig1', 'c_sem'); img = D['image']; ny, nx = img.shape
S = np.sin(np.radians(D['tilt_deg'])); W_MM = 46.0
fig, ax = panel(W_MM, W_MM * ny / nx)
ax.imshow(img, cmap='gray', interpolation='bilinear', aspect='equal'); ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_linewidth(0.4)
names = dict(Au='Au attractor', gap='graphene gap', Fe=r'$^{57}$Fe', quartz='quartz')
ylab = dict(Au=0.08, gap=0.30, Fe=0.55, quartz=0.88)                     # label heights (fraction of the panel), leader lines to the layer centre
for k, (a, b) in D['layers'].items():
    if k != 'quartz': ax.axhline(b, color='white', lw=0.3, ls=(0, (2, 2)), alpha=0.7)
    t = f" {D['thickness_nm'][k]:.0f} nm" if k in ('Au', 'Fe') else ''
    yl = ylab[k] * ny
    ax.annotate(names[k] + t, xy=(nx, (a + b) / 2), xytext=(nx * 1.12, yl), fontsize=FS_SMALL, va='center', ha='left',
                annotation_clip=False, arrowprops=dict(arrowstyle='-', lw=0.3, color=C['ink'], shrinkA=0, shrinkB=0))
Lh = 500 / D['nm_per_px']; y1 = ny * 0.93                               # horizontal 500 nm
ax.plot([nx * 0.95 - Lh, nx * 0.95], [y1, y1], color='white', lw=1.0, solid_capstyle='butt')
ax.text(nx * 0.95 - Lh / 2, y1 - ny * 0.03, '500 nm', color='white', ha='center', va='bottom', fontsize=FS_SMALL)
Lv = 200 * S / D['nm_per_px']; x0 = nx * 0.06; yb = ny * 0.96           # vertical 200 nm, tilt-corrected
ax.plot([x0, x0], [yb - Lv, yb], color='white', lw=1.0, solid_capstyle='butt')
ax.text(x0 + nx * 0.03, yb - Lv / 2, "200 nm\n(52° tilt)", color='white', ha='left', va='center', fontsize=FS_SMALL, linespacing=0.9)
save_panel(fig, 'prl_fig1', 'c_sem')

# %%
DS = load('prl_fig1', 'c_sem')
AW, AH, AX, AY = 83.0, 56.0, 2.0, 3.0                                       # set-up panel (a): size and position (mm); data range x -13..37.5, y -30..24
to_mm = lambda x, y: (AX + (x + 13) / 50.5 * AW, AY + (24 - y) / 54 * AH)
ix, iy = to_mm(-9.8, -11.3)                                                 # timing inset: top-left corner inside the enclosure
assemble('prl_fig1', [('a_setup', AX, AY, 'a'), ('d_timing', ix, iy, ''), ('b_stack_sem', 3, AY + AH + 4, 'b')], COL1_MM,   # one column
         vector={'a_setup': (sketches.draw_setup, AW, AH), 'b_stack_sem': (lambda ax: sketches.draw_stack_sem(ax, DS), *sketches.STACK_SEM_MM)})

# %% [markdown]
# ## PRL Fig. 2 — one pixel's fine scan with the model; Au and Fe thickness on the camera

# %%
D = load('prl_fig2', 'a_pixel_spectrum')
style(); fig = plt.figure(figsize=(72 * MM, 42 * MM)); gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
a = fig.add_subplot(gs[0]); ar = fig.add_subplot(gs[1], sharex=a)
a.errorbar(D['v_mm_s'], D['rate'], D['err'], fmt='o', ms=1.0, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, zorder=2)
a.plot(D['v_mm_s'], D['model'], color=C['fit'], lw=0.7, zorder=3)
a.set_ylabel('counts (norm.)'); a.tick_params(labelbottom=False)
a.text(0.97, 0.05, f"single pixel\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}", transform=a.transAxes, ha='right', va='bottom', fontsize=FS_SMALL)
ar.plot(D['v_mm_s'], D['residual_sigma'], 'o', ms=0.8, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.5)
ar.set_ylim(-4, 4); ar.set_yticks([-3, 0, 3]); ar.set_ylabel(r'res. ($\sigma$)'); ar.set_xlabel('velocity seen by the pixel (mm/s)')
save_panel(fig, 'prl_fig2', 'a_pixel_spectrum')

# %%
def camera_map(D, key, lim, cmap, cbl, title, ylabel=True):
    fig, ax = panel(30, 30)
    im = ax.imshow(D['image_nm'], extent=D['extent_mm'], cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation='nearest')
    ax.set_xlim(-15, 15); ax.set_ylim(15, -15); ax.set_xticks([-15, -5, 5, 15]); ax.set_yticks([-15, -5, 5, 15])
    ax.set_xlabel('x (mm)'); ax.set_title(title, pad=2)
    if ylabel: ax.set_ylabel('y (mm)')
    else: ax.tick_params(labelleft=False)
    cbar(fig, ax, im, cbl)
    save_panel(fig, 'prl_fig2', key)
camera_map(load('prl_fig2', 'b_au_camera'), 'b_au_camera', (0, 320), 'YlOrBr', 'Au (nm)', 'Au attractor')
camera_map(load('prl_fig2', 'c_fe_camera'), 'c_fe_camera', (480, 660), 'YlGnBu', r'$^{57}$Fe (nm)', r'$^{57}$Fe absorber', ylabel=False)

# %%
assemble('prl_fig2', [('a_pixel_spectrum', 12, 3, 'a'), ('b_au_camera', 4, 47, 'b'), ('c_fe_camera', 46, 47, 'c')], COL1_MM)   # one column

# %% [markdown]
# ## PRL Fig. 3 — δ per pixel and the gold-edge angle scan

# %%
D = load('prl_fig3', 'a_delta_map')
fig, ax = panel(50, 50)
im = ax.imshow(D['image_pct'], extent=D['extent_mm'], cmap='RdBu_r', vmin=-30, vmax=30, interpolation='nearest')
s_ = np.array([-25, 25]); ax.plot(D['edge_x0_mm'] + s_ * np.sin(np.deg2rad(D['edge_tilt_deg'])), D['edge_y0_mm'] + s_ * np.cos(np.deg2rad(D['edge_tilt_deg'])),
                                  color=C['ink'], lw=0.5, ls=(0, (4, 2)))
ax.set_xlim(-15, 15); ax.set_ylim(15, -15); ax.set_xticks([-15, -5, 5, 15]); ax.set_yticks([-15, -5, 5, 15])
ax.set_xlabel('x (mm)'); ax.set_ylabel('y (mm)')
ax.text(0.02, 1.015, 'bare', transform=ax.transAxes, fontsize=FS_SMALL, va='bottom'); ax.text(0.98, 1.015, 'Au side', transform=ax.transAxes, fontsize=FS_SMALL, va='bottom', ha='right', color=C['au_text'])
cbar(fig, ax, im, r'$\delta/\bar\delta-1$ (%)', ticks=[-30, -15, 0, 15, 30])
save_panel(fig, 'prl_fig3', 'a_delta_map')

# %%
D = load('prl_fig3', 'b_angle_scan'); th = D['theta_deg']
fig, b = panel(66, 42)
b.fill_between(th, 1e5 * D['p025'], 1e5 * D['p975'], color=C['band2'], alpha=0.45, lw=0, label='95 % (counting + structure)')
b.fill_between(th, 1e5 * D['p16'], 1e5 * D['p84'], color=C['band2'], alpha=0.95, lw=0, label='68 % (counting + structure)')
b.fill_between(th, 1e5 * (D['diff'] - D['stat']), 1e5 * (D['diff'] + D['stat']), color=C['band1'], alpha=0.6, lw=0, label='counting only')
b.plot(th, 1e5 * D['diff'], color=C['ink'], lw=0.8); b.axhline(0, color=C['ink'], lw=0.4)
b.text(2, 0.97, 'gold edge', transform=b.get_xaxis_transform(), fontsize=FS_SMALL, color=C['au_text'], va='top')
b.set_xlim(0, 180); b.set_xticks(np.arange(0, 181, 45))
b.set_xlabel(r'angle $\theta$ of the dividing line from the Au edge (deg)'); b.set_ylabel(r'$\bar\delta_A-\bar\delta_B$  ($10^{-5}$)')
b.legend(loc='lower left', handlelength=1.0)
lo, hi = b.get_ylim(); b2 = b.twinx(); b2.set_ylim(lo * 1e-5 * D['ev_per_delta'] * 1e13, hi * 1e-5 * D['ev_per_delta'] * 1e13)
b2.set_ylabel(r'$\Delta E$ ($10^{-13}$ eV)'); b2.tick_params(labelsize=FS_SMALL); b.tick_params(right=False)
save_panel(fig, 'prl_fig3', 'b_angle_scan')

# %%
assemble('prl_fig3', [('a_delta_map', 15, 3, 'a'), ('b_angle_scan', 11, 56, 'b')], COL1_MM)   # one column
