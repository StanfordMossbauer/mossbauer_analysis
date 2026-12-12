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
from figkit import PRL, PRL_CBAR, FS_PRL, FS_PRL_NOTE        # the letter's sizes (user 2026-12-10): 7 pt axes and labels, 6 pt legends, 8 pt bold letters
D = load('prl_fig2', 'a_pixel_spectrum')
style(**PRL); fig = plt.figure(figsize=(84 * MM, 42 * MM)); gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.06, left=0.1, right=0.98)   # full column width
a = fig.add_subplot(gs[0]); ar = fig.add_subplot(gs[1], sharex=a)
FWBW = dict(fw=('#bf573a', '#bf573a'), bw=('#3888ba', '#3888ba'))            # (band, label): cmocean balance at 0.75 (brick) / 0.25 (teal), equal lightness
for d_, (lo_, hi_) in D['main_band_mm_s'].items():                            # velocities this pixel sees during the main-data fw / bw exposures
    for ax_ in (a, ar): ax_.axvspan(lo_, hi_, color=FWBW[d_][0], alpha=0.16, lw=0, zorder=0)
    a.text(hi_ + 0.06 if d_ == 'fw' else lo_ - 0.06, 0.97, d_, color=FWBW[d_][1], ha='left' if d_ == 'fw' else 'right', va='top',
           transform=a.get_xaxis_transform(), fontsize=FS_PRL)
a.errorbar(D['v_mm_s'], D['rate'], D['err'], fmt='o', ms=1.0, mfc=C['data'], mec='none', ecolor=C['grey'], elinewidth=0.3, zorder=2)
a.plot(D['v_mm_s'], D['model'], color=C['fit'], lw=0.7, zorder=3)
a.set_ylabel('counts (norm.)'); a.tick_params(labelbottom=False)
a.text(0.97, 0.05, f"single pixel\n$\\chi^2/\\nu$ = {D['chi2_dof']:.2f}", transform=a.transAxes, ha='right', va='bottom', fontsize=FS_PRL_NOTE)
ar.plot(D['v_mm_s'], D['residual_sigma'], 'o', ms=0.8, color=C['data'], mec='none'); ar.axhline(0, color=C['fit'], lw=0.5)
ar.set_ylim(-4, 4); ar.set_yticks([-3, 0, 3]); ar.set_ylabel(r'res. ($\sigma$)'); ar.set_xlabel('velocity seen by the pixel (mm/s)')
save_panel(fig, 'prl_fig2', 'a_pixel_spectrum')

# %%
MAP_MM = 34.5                                                               # panel figure size; the map frame is ~0.775 of it (29.4 mm): b and c fill the column width (no titles; the colour-bar labels name the maps, unit on its own line)
def camera_map(D, key, lim, cmap, cbl, ylabel=True):
    fig, ax = panel(MAP_MM, MAP_MM, sizes=PRL)
    im = ax.imshow(D['image_nm'], extent=D['extent_mm'], cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation='nearest')
    ax.set_xlim(-15, 15); ax.set_ylim(15, -15); ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])   # at 7 pt, ticks at +/-15 collide in the corner
    ax.set_xlabel('x (mm)')
    if ylabel: ax.set_ylabel('y (mm)')
    else: ax.tick_params(labelleft=False)
    cbar(fig, ax, im, cbl, **PRL_CBAR)
    save_panel(fig, 'prl_fig2', key)
camera_map(load('prl_fig2', 'b_au_camera'), 'b_au_camera', (0, 320), 'YlOrBr', 'Au\n(nm)')
camera_map(load('prl_fig2', 'c_fe_camera'), 'c_fe_camera', (480, 660), 'YlGnBu', r'$^{57}$Fe' + '\n(nm)', ylabel=False)

# %%
from figkit import panel_size_mm
(WB, HB), HC, HA = panel_size_mm('prl_fig2', 'b_au_camera'), panel_size_mm('prl_fig2', 'c_fe_camera')[1], panel_size_mm('prl_fig2', 'a_pixel_spectrum')[1]
YB = 3 + HA + 4.0                                                              # below (a), room for the letters
# b's '-15' y tick label sticks out above its frame and c has none: same bottom (x labels), so c moves down by the height difference
assemble('prl_fig2', [('a_pixel_spectrum', 3, 3, 'a'), ('b_au_camera', 3, YB, 'b'), ('c_fe_camera', 3 + WB + 2.0, YB + HB - HC, 'c')], COL1_MM, png_dpi=300)   # one column

# %% [markdown]
# ## PRL Fig. 3 — δ in PSF tiles and its marginal across the gold edge, with the signal fit
# `prl_fig3` (the letter's): the headline's tiles on the camera (x, y); `prl_fig3_rotated`: the same in the gold-edge frame (u, v), kept as an alternative.

# %%
from matplotlib.collections import PolyCollection
from matplotlib.ticker import MaxNLocator
from figkit import PRL, PRL_CBAR, FS_PRL
from cmap_balance import BALANCE                # cmocean balance, white at 0 (teal / brick arms as the fw / bw bands of Fig. 2)
from figkit import frame_mm, panel_size_mm
MAP3_MM = 71.5                                  # map panel size; the frame is ~0.775 of it: (a) spans the column width
def fig3(name):
    A, B = load(name, 'a_delta_map'), load(name, 'b_marginal')
    det = A['frame'] == 'detector'
    XL = 'x (mm)' if det else 'u (mm), across the gold edge'; YL = 'y (mm)' if det else 'v (mm), along the edge'
    # (a) the map; a tile the edge crosses drawn as its two parts
    fig, ax = panel(MAP3_MM, MAP3_MM, sizes=PRL)
    f17 = 1e17 * A['frac']; lim = np.ceil(np.abs(f17).max())                 # (delta - mean delta) / E in 1e-17, symmetric scale
    pc = PolyCollection(A['polygons'], array=f17, cmap=BALANCE, edgecolors='white', linewidths=0.35); pc.set_clim(-lim, lim); ax.add_collection(pc)
    (x0, y0), (x1, y1) = A['edge_line']
    u_ = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0); E_ = 1.5           # the edge runs 1.5 mm past the square at both ends
    ax.plot([x0 - E_ * u_[0], x1 + E_ * u_[0]], [y0 - E_ * u_[1], y1 + E_ * u_[1]], color=C['ink'], lw=1.0, ls=(0, (4, 2)), clip_on=False)
    ax.set_xlim(-15, 15); ax.set_ylim(15, -15); ax.set_aspect('equal'); ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])   # +/-15 collide in the corner at 7 pt
    ax.set_xlabel(XL); ax.set_ylabel(YL)
    ax.text(0.02, 1.015, 'bare', transform=ax.transAxes, fontsize=FS_PRL, va='bottom'); ax.text(0.98, 1.015, 'Au side', transform=ax.transAxes, fontsize=FS_PRL, va='bottom', ha='right', color=C['au_text'])
    cbar(fig, ax, pc, r'$(\delta-\bar\delta)/E$' + '\n' + r'($10^{-17}$)', ticks=np.arange(-lim, lim + 1, 2 if lim > 5 else 1).astype(int).tolist(), **PRL_CBAR)
    FRA = frame_mm(fig, ax); save_panel(fig, name, 'a_delta_map')
    # (b) marginal across the edge, its frame as wide as (a)'s: bar at each block-column mean over its extent, shaded +/- 1 sigma (counting)
    FW = FRA[1] - FRA[0]; WB = FW + 16.0
    style(**PRL); fig = plt.figure(figsize=(WB * MM, 30 * MM)); b = fig.add_axes([14.0 / WB, 0.24, FW / WB, 0.62])
    for lo_, hi_, m_, e_ in zip(B['p_lo'], B['p_hi'], B['p_frac17'], B['p_err17']):
        b.fill_between([lo_, hi_], m_ - e_, m_ + e_, color=C['grey'], alpha=0.35, lw=0, zorder=2)
        b.plot([lo_, hi_], [m_, m_], color=C['data'], lw=0.9, solid_capstyle='butt', zorder=3)
    BRICK = BALANCE(0.75)                                                     # signal fit c + Dg F, band Dg +/- 1 sigma (block bootstrap) about the mean
    b.fill_between(B['fit_p'], B['fit_lo17'], B['fit_hi17'], color=BRICK, alpha=0.22, lw=0, zorder=1); b.plot(B['fit_p'], B['fit_frac17'], color=BRICK, lw=0.8, zorder=4)
    r_ = [min(np.min(B['p_frac17'] - B['p_err17']), B['fit_lo17'].min()), max(np.max(B['p_frac17'] + B['p_err17']), B['fit_hi17'].max())]
    pad = 0.06 * (r_[1] - r_[0]); b.set_ylim(r_[0] - pad, r_[1] + pad); b.yaxis.set_major_locator(MaxNLocator(4, integer=True))   # as tight as bars and band allow
    b.axhline(0, color=C['ink'], lw=0.4, zorder=0); b.set_xlim(-15, 15); b.set_xticks(np.arange(-15, 16, 5))
    b.axvline(B['p_edge0'], color=C['ink'], lw=1.0, ls=(0, (4, 2)), zorder=0)   # the edge (at y = 0 in the detector frame, where it is tilted)
    b.text(0, 1.03, 'bare', transform=b.transAxes, fontsize=FS_PRL, va='bottom'); b.text(1, 1.03, 'Au side', transform=b.transAxes, fontsize=FS_PRL, va='bottom', ha='right', color=C['au_text'])
    b.set_xlabel(XL if not det else 'x (mm), across the gold edge'); b.set_ylabel(r'$(\delta-\bar\delta)/E$' + '\n' + r'($10^{-17}$)')
    FRB = frame_mm(fig, b); save_panel(fig, name, 'b_marginal')
    # assembly: (b)'s frame directly under (a)'s (the same axis across the edge), the wider label side at x = 3
    XA = 3 + max(0.0, FRB[0] - FRA[0]); XB = XA + FRA[0] - FRB[0]; HA = panel_size_mm(name, 'a_delta_map')[1]
    assert XA + panel_size_mm(name, 'a_delta_map')[0] <= COL1_MM - 0.3 and XB + panel_size_mm(name, 'b_marginal')[0] <= COL1_MM - 0.3, 'wider than the column'
    print(f"{name}: fit bare - Au = ({-B['dg_frac17']:+.2f} +/- {B['dg_err_frac17']:.2f}) e-17; frames {XA + FRA[0]:.2f}-{XA + FRA[1]:.2f} / {XB + FRB[0]:.2f}-{XB + FRB[1]:.2f} mm")
    assemble(name, [('a_delta_map', XA, 3, 'a'), ('b_marginal', XB, 3 + HA + 4.0, 'b')], COL1_MM, png_dpi=300)   # one column

# %%
fig3('prl_fig3')            # the letter's

# %%
fig3('prl_fig3_rotated')    # alternative: tiles in the gold-edge frame
