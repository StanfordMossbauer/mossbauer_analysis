# Paper figures from complete_analysis_v2 — explanations

Every figure is in `prl/` or `prd/` as `.pdf` + `.png`; the script that makes it is `scripts/<same name>.py`
(run with `/home/analysis/anaconda3/bin/python`, shared look in `scripts/style.py`). All inputs are read-only products of the
v2 chain in `processed_data/complete_analysis_v2/` unless stated. Built 2026-11-21 – 11-23.


**Pipeline (2026-11-23).** Every figure is now also made by `make_figures.ipynb`: data in `figure_data/<fig>/<panel>.pkl` (from `scripts/export_*.py`), one panel per cell -> `panels/<fig>/<panel>.png` (300 dpi, 6/5 pt), assembled with 8 pt letters into `illustrator/<fig>.ai` (PDF-compatible; sketches as vectors). Rebuild: `python scripts/build_notebook.py --execute`; rules in `scripts/FIGURE_PIPELINE.md`. The `prd/`, `prl/` files are the earlier single-file versions.

## Conventions used in every figure

- **Detector maps** are drawn as seen from the source: $x$ to the right, **$y$ downward** (top of the map = $y<0$).
  The **right half is the gold (Au) side**, the left half is bare. Coordinates in mm, relative to the source centre
  $(+0.28,\,-0.84)$ mm unless stated.
- **fw / bw**: the camera takes 1.6 ms exposures alternately at the positive (fw) and negative (bw) velocity maximum of the
  200 Hz sinusoidal source drive, 2.5 ms apart.
- **$\delta$** (the measured quantity) is the line shift $\Delta$ between source and absorber in units of the line width $W$,
  $\delta = \Delta/W$. A pixel $i$ measures it through the difference of its fw and bw counting rates,

  $$\delta_i = -\frac{\mathrm{fw}_i - \mathrm{bw}_i}{R_i\,W},$$

  where $R_i$ is the pixel's response to a line shift (rate change per unit shift, from the measurement model, normalised
  with the data; see prd_14, prd_22), and $W = 0.2913$ mm/s. In energy $\Delta E = \delta\,(W/c)\,E_\gamma$ with
  $E_\gamma = 14.4$ keV, i.e. **$1\times10^{-5}$ of $\delta$ = $1.40\times10^{-13}$ eV**; the whole-detector
  $\bar\delta = 4.6702\times10^{-3} = 6.53\times10^{-11}$ eV.
- **$\chi^2/\nu$** is quoted for every fit ($\nu$ = degrees of freedom). Values $\gg 1$ on very high-statistics data mean the
  residual structure is larger than the counting error, not that the fit failed; each case is explained below.
- **$g$**: the fraction of the drive velocity a pixel sees along its line of sight (prd_17).

---

## PRL

### fig1_setup — apparatus, absorber and timing (drawn)
(a) Side view. The ⁵⁷Co source (in α-Fe) is mounted on a piezo stack (drawn as a box with a spring) and moved at 200 Hz.
Its effective motion is drawn tilted by 25° from the beam axis: the piezo moves the source along the axis and the mount
vibrates laterally in phase with it, so the velocity vector is tilted (fitted value, see prd_17). The 14.4 keV photons
(cone, red arrows) cross the ⁵⁷Fe absorber, half of which is covered by the Au attractor, the HOPG window of the Cu
enclosure, and are detected by the ePix10k camera ($35\times38$ mm²). Distances are the design values 22 mm (source–absorber)
and 10 mm (absorber–camera); the fits give source–absorber $d_{sa} = 16.9$ mm and source–camera $d_{sd} = 28.4$ mm
(prd_05, prd_04). (b) Absorber stack, not to scale: quartz substrate 200 µm, ⁵⁷Fe 600 nm, Ti/Au cap 2/20 nm, graphene
10 nm, and on the Au side the 200 nm Au attractor (design values; the 14 keV fit gives ≈ 245 nm, prd_05).
(c) Source velocity $v(t) = v_0\cos(2\pi t/T)$, $T = 5$ ms, with $v_0 = 0.158$ mm/s at the 1.8 Vpp operating point; shaded
are the 1.6 ms fw and bw exposures, centred on the extremes. During one exposure the velocity falls to
$\cos(\pi\cdot 1.6/5) = 0.54$ of its peak, which the measurement model includes.

### fig2_spectrum_thickness (+ `_nowafer`, `_camera`) — one pixel's velocity spectrum, Au and Fe thickness
(a) Fine velocity scan of 2026-09-09/11 (127 drive amplitudes, fw at $+V$ and bw at $-V$, 252 points) for ONE pixel at
$(-3.4,\,-1.6)$ mm on the bare side, against the velocity this pixel sees, $gV$ ($g = 1.02$). Red: the per-pixel measurement
model of step 03c,

$$r_i(V) = s_i\,\big[T(V;\,\tau_i,\,g_i) + d\big] + b_{\mathrm{Al},i},$$

where $T$ is the exposure-averaged transmission of the α-Fe source and absorber sextets (the autocorrelation of the two
six-line patterns: central dip at 0 and satellites at $\pm2.23$ and $\pm3.91$ mm/s), $\tau_i$ the pixel's Fe thickness factor
(on 605 nm), $d$ a shared dilution and $b_{\mathrm{Al}}$ the aluminium-measured background; $s_i$ and $\tau_i$ are free per
pixel, the line parameters are shared by all pixels. $\chi^2/\nu = 1.00$ ($\nu = 249$). Bottom: residuals in units of the
counting error. Counts are normalised to the model maximum.
(b, c) **Wafer version**: Au and Fe thickness on the sample plane, reconstructed from the camera maps (ridge inversion of
the source blur) inside the white line; outside it a smooth extrapolation (faded): Au = constant 245 nm from the step-4 fit
on the gold side, Fe = broad Gaussian minus a central dip, $t(r) = A\,e^{-r^2/2\sigma^2} - a\,e^{-r^2/2s^2}$. Black
circle = 2″ wafer, dashed = 45 mm holder opening. **`_nowafer`**: the reconstruction only, ±12 mm. **`_camera`**: as measured
on the camera, nothing reconstructed: (b) apparent Au thickness per pixel, $t_{\mathrm{Au},i} = -\ln R_i\,/\,(\mu_{200}\sec\theta_i)\times200$ nm, with $R_i$ = 14 keV data / (step-4 model without Au), $\mu_{200} = 0.0700$ the step-4 attenuation of 200 nm (so 8.23 % ↔ 245 nm) and $\sec\theta_i = r_i/d_{sd}$ the slant of the ray; median 251 nm on the gold side, 6 nm on the bare side; near the edge the value is blurred by the 8 mm source disc (partial shadow); the outer 1 mm ($|x|, |y| > 16.5$ mm), where the 14 keV model fails, is masked. (c) Fe thickness $605\,\mathrm{nm}\times\tau_i$ from the step-03c fit, averaged over $4\times4$ pixels (single-pixel error 24 nm), median 567 nm, thinner at the centre and corners.

### fig3_delta_map_angle — δ per pixel and the gold-edge test
(a) $\delta_i/\bar\delta - 1$ for the 88,270 usable pixels inside the 30 mm square $|x|, |y| \le 15$ mm (±30 %), headline v2
normalisation (prd_22), % from the square mean $\bar\delta = 4.6675\times10^{-3}$ ($6.58\times10^{-11}$ eV). Outside the
square the other metrics are irregular, so it is left out. Dashed: the gold edge projected on the camera ($x = -1.11$ mm at
the source height, tilt $-3.4°$). (b) A line through the gold edge, rotated by $\theta$, divides the square into halves A
and B ($\theta = 0$: A = bare side, B = gold side). Plotted is the weighted-mean difference

$$D(\theta) = \bar\delta_A - \bar\delta_B = \frac{\sum_A w_i\delta_i}{\sum_A w_i} - \frac{\sum_B w_i\delta_i}{\sum_B w_i},\qquad w_i = \sigma_i^{-2},$$

from 0 to 180° (beyond 180° the halves swap). Dark band: counting error only; lighter bands: 68 % and 95 % intervals of a
block bootstrap in blocks of the point-spread disc of one sample point on the detector, $2R_{src}(d_{sd}-d_{sa})/d_{sa} = 5.45$ mm (edges at $x, y = 0$), 2000 resamples, which includes the spatial structure of the map (prd_29). Right axis: $\Delta E$.
The physics test is $\theta = 0$, the gold edge: $D(0) = (+0.06 \pm 0.34_{\mathrm{count}})\times10^{-5}$, 68 % interval
$[-1.26,\,+1.23]\times10^{-5}$, i.e. $[-1.8,\,+1.7]\times10^{-13}$ eV — compatible with zero. (The straight line through the
edge differs slightly from the split by gold fraction of prd_29, which gives $-0.16$.) Other angles show the structure of
the map.

---

## PRD — data and geometry

### prd_01_energy_windows — the 14.4 keV counting window (step 01)
(a) Whole-period spectrum (fw + bw) of one bare-side pixel at $(-6,\,-4)$ mm, in counts/(pixel mCi ms) per 2 ADU. Shaded:
the **balanced window** $[E_{lo}, E_{hi}]$ with $E_{lo} = \mu - 3\sigma$ and $E_{hi}$ the energy where the spectrum is back at
its lower-edge height, $\rho(E_{hi}) = \rho(E_{lo})$ (here $\mu + 1.45\sigma$, 177–258 ADU). A small fw/bw energy offset
$\varepsilon$ changes the counts in the window by $\varepsilon\,[\rho(E_{lo}) - \rho(E_{hi})] = 0$, so it cannot fake a
fw − bw difference. (b) $\mu$ and $\sigma$ come from the nightly scan: OFF − ON = rate at 6–10 V (off resonance) minus rate
at 0.001 V (on resonance) contains only the resonantly absorbed 14.4 keV photons; it is fitted with

$$f(E) = A\,G(E;\,\mu,\sigma) + S\cdot\tfrac12\,\mathrm{erfc}\!\left(\frac{E-\mu}{\sqrt2\,\sigma}\right)$$

(line + charge-sharing step). This pixel: $\mu = 231.7$, $\sigma = 18.3$ ADU, $\chi^2/\nu = 2.04$ over 120–360 ADU.
(c–e) Maps of $\mu$ (median 236 ADU; column bands = readout gain), $\sigma$ (median 16.9 ADU) and window width (median 75 ADU,
1–99 %: 57–86).

### prd_02_fwbw_shape — fw/bw energy offset and width difference (step 01a)
fw and bw spectra are not identical. Per $8\times8$ tile,

$$\mathrm{fw}(E) - \mathrm{bw}(E) = k\,T(E) + q\,\rho(E) - \varepsilon\,\rho'(E) + \tfrac{w}{2}\,\rho''(E),$$

with $T$ the OFF − ON template (a true rate difference), $q$ a normalisation, $\varepsilon$ an energy offset, $w$ a variance
(width) difference and $\rho$ the mean spectrum. (a) $\varepsilon$ per tile, ±40 mADU, stepping at the readout-row bands
(it comes from a row common mode of the readout locked to the drive). (b) $w$, ±0.12 ADU² (negative = bw wider).
(c, d) Detector means by month and for the two velocity scans: main data $\varepsilon = 2.47$ mADU, $w = -0.018$ ADU²; $w$
drifts from +0.030 (Apr) to −0.038 ADU² (Aug). Median tile $\chi^2/\nu = 1.007$, against 1.79 without the $\varepsilon$ and $w$
terms. The $\varepsilon$ and $w$ terms are subtracted from fw − bw of every product.

### prd_03_pileup — pile-up (step 01b)
In a 1.6 ms frame a 14 keV photon can share its pixel with other charge and leave the window; the loss grows with the
local hit rate. $n_3$ = mean number of hits in the $3\times3$ neighbourhood per frame per mCi. (a) OFF − ON summed over all
pixels on the $E/\mu$ axis: the 14.4 keV line and the 28.8 keV **sum peak** at $2\mu$. (b) Sum-peak region per $n_3$
quintile, normalised to the line: busier pixels have more. (c) Sum peak / line against the monthly activity $A$: 0.0506 % per
mCi, intercept −0.035 % (≈ 0), $\chi^2/\nu = 0.05$ ($\nu = 3$; errors generous). (d) Per $n_3$ decile, the 14 keV signal
lost, $L_a = 0.24\,\% + 22.5\,\%\times n_3$ per mCi ($\chi^2/\nu = 0.03$, assumed $2\times10^{-3}$ relative errors), and the
fall of fw − bw with $n_3$ from the step-01b fit ($\chi^2/\nu = 1.17$, $\nu = 10$). NOTE: these are the step-01b
coefficients; the v2 headline uses the monthly coefficients of prd_24.

### prd_04_geometry_122keV — geometry from the 122 keV line (step 02)
122 keV photons cross every layer almost unattenuated, so the 122 keV intensity of a pixel is pure geometry: the sum over
the points $j$ of the uniform 8 mm ($R = 4$ mm) source disc of the solid angle, times the quartz and sensor path factors,

$$I_i = A\sum_j \frac{D^3}{r_{ij}^3}\;\epsilon(\theta_{ij}),\qquad r_{ij}^2 = (x_i-x_j)^2 + (y_i-y_j)^2 + D^2,$$

with $\epsilon(\theta)$ the quartz transmission and sensor efficiency at incidence angle $\theta$. Free: source–camera distance
$D$, source centre $(x_s, y_s)$, amplitude $A$. (a–c) Data, model and residual maps (intensity / median; $1.00\times10^6$
counts per pixel). (d, e) Column and row marginals (medians over $|y|, |x| < 15$ mm) with the model; (f) residual against
the distance from the source foot, bare and Au side. $D = 28.366 \pm 0.004$ mm, source centre $(+0.282,\,-0.838)$ mm, rms
residual 0.58 %, $\chi^2/\nu = 17.6$: the counting error per pixel is ≈ 0.1 %, so the $\chi^2$ is set by a 0.5 % residual
structure, not by noise.

### prd_05_geometry_14keV — 14 keV intensity and the gold edge (step 04)
Same layout as prd_04, for the 14 keV amplitude divided by the 122 keV efficiency. The model adds the known layers on the
14 keV path, an extra slant-dependent factor, and the Au shadow,

$$t_{\mathrm{Au},i} = 1 - f_{\mathrm{Au},i}\left(1 - e^{-\mu_{\mathrm{Au}} t_{\mathrm{Au}} \sec\theta_i}\right),$$

where $f_{\mathrm{Au},i}$ is the fraction of the source disc seen through the gold from pixel $i$; the edge on the sample is at
$x_e$ with tilt $\varphi$, and the source–sample distance $d_{sa}$ sets how much the shadow is blurred. Fitted:
$x_e = -0.549 \pm 0.005$ mm on the sample ($-1.11$ mm on the camera), $\varphi = -3.38°$, $d_{sa} = 16.87 \pm 0.03$ mm, Au
absorption 8.23 % on axis (≈ 245 nm). Dashed: projected edge; shaded in (d): Au side. rms 1.26 %, $\chi^2/\nu = 44$ (per-pixel
error 0.19 %): the residual (c) has a quadrant pattern and falls below the model beyond ±16 mm (unexplained 14 keV loss at
the detector edge).

### prd_06_gold_ratio — the gold step across the edge
(a) Per pixel $R_i$ = 14 keV data / (step-4 model without Au), normalised to the bare side; dashed: projected edge.
(b) $R$ against the signed distance $u$ from the projected edge ($u > 0$ on the gold side), $|y| < 15$ mm, whole detector,
0.1 mm bins (mean ± error of the mean); red: the model's Au factor $t_{\mathrm{Au}}$ averaged in the same bins. The step from
the bare to the gold side is −8.2 %, as in the model; its width (≈ 5 mm) is the shadow of the 8 mm source scaled by
$d_{sd}/d_{sa}$. $\chi^2/\nu = 39$ ($\nu = 120$): near the edge the data sit ≈ 0.5 % above the model, and the bump at
$u = +1.5$ mm is at the vertical detector seam (grey).

---

## PRD — velocity calibration and model fits

### prd_10_tile_fits_grid — fine scan with the measurement model, nine tiles
The fine big scan (127 amplitudes, fw at $+V$, bw at $-V$) of nine $8\times8$-pixel tiles at $x, y \approx -12/+1/+12$ mm,
as rate / off-resonance level against the drive velocity, with the measurement model. A tile is the exact sum of its pixels;
its model is the count-weighted sum of the pixel models $r_i(V)$ (fig2) with the step-03c shared parameters held; per tile
only the amplitude $s$ (linear) and the Fe thickness are fitted ($k = 1$), $\nu = 250$. Residuals in % of the off-resonance
level. Each tile sees a fraction $g = 0.68$–1.09 of the drive (top to bottom, prd_17), which is why the satellites move
outward toward the bottom. Fitted Fe 539–584 nm, dip depth 16–19 %, $\chi^2/\nu = 1.01$–1.61 (top row 1.15–1.61, bottom
row ≈ 1.02).

### prd_11_grouping — the same place at four groupings
Centre $(-5.9,\,-4.8)$ mm ($g = 1.05$): one pixel, and nested $4\times4$, $8\times8$, $16\times16$ tiles, each fitted as in
prd_10, on the velocity each sees ($gV$). Error per point 2.1 % → 0.52 % → 0.26 % → 0.13 %; $\chi^2/\nu$ = 0.93, 1.06,
1.34, 2.21. The model holds to about 0.1 % of the level; at $16\times16$ a residual structure appears beyond ±3.5 mm/s and
near ±2 mm/s, i.e. the model is good to the precision of an $8\times8$ tile, not beyond.

### prd_12_pixel_examples — six single-pixel fits (step 03c)
(a) Six pixels with low / median / high $g$ on the bare and Au sides ($g$ = 0.61/0.94/1.09 and 0.57/0.91/1.09; Fe
480–608 nm), with the saved 03c parameters; $\chi^2/\nu = 0.79$–1.16 ($\nu = 249$); the whole joint fit has
$\chi^2/\nu = 0.984$. (b) The six models on the drive axis: the satellites sit at different drive velocities. (c) The same
on the axis each pixel sees, $g_iV$: the satellites line up. This is the calibration: each pixel's velocity is the drive
velocity times its $g_i$.

### prd_13_pixel_maps — per-pixel results of step 03c
Maps over 120,992 pixels (right half = Au): (a) amplitude $s_i$, median $3.82\times10^{-4}$ counts/(pixel mCi ms), error
0.3 %; (b) Fe thickness $605\,\mathrm{nm}\times\tau_i$, median 562 nm, error 24 nm per pixel; (c) $\chi^2/\nu$ per pixel,
median 0.981, 5–95 %: 0.84–1.13, no structure; (d) $g_i = (D + f_x x_i + f_y y_i)/r_i$, 0.54–1.10, set by the tilted effective
drive axis (prd_17).

### prd_14_nightly_depth — nightly scan and the v2 spatial response
(a) The nightly 12-step scan (0.001–13.5 V, every night 00:05–01:00, Apr–Aug), whole detector, fw at $+v$ and bw at $-v$,
against the step-05 model (per-pixel 03c amplitudes; one overall scale and background fitted). Residuals ≤ 0.25 %; with the
huge whole-detector statistics $\chi^2/\nu = 13180$ ($\nu = 16$). Steps 9–11 (11–13.5 V) read 1.3–2.0 % low because of a
known frame-count deficit of the nightly file; they are drawn open and not fitted (v2 does not use them). (b) The v2 spatial
response, per $8\times8$ tile,

$$r_{\mathrm{tile}} = \frac{\big[\bar r(6.1\text{–}9.8\,\mathrm V) - r(0.001\,\mathrm V)\big]_{\mathrm{measured}}}{\big[\bar r(6.1\text{–}9.8\,\mathrm V) - r(0.001\,\mathrm V)\big]_{\mathrm{model}}},$$

the measured over modelled dip depth, ±3 %. It replaces v1's pixel chord in $R_i$ (prd_22) because the main data follow the
depth, not the chord. (c) Tile pulls: tile error 0.14 %, real structure 0.81 %.

### prd_15_velocity_axis — drive velocity
(a) Peak source velocity from the lock-in amplitude $A$ of the drive,
$v = \dfrac{\sqrt2\,A}{V_{DC}\,c_{SG}}\;2\pi f$, against Vpp, for the main period (13 settings) and the fine scan (127
settings, smooth curve): 87 → 128 µm/s per V up to 37.8 V (the piezo stiffens); at the 1.8 V operating point
$v_1 = 158.4$ µm/s. (b) Each day's lock-in velocity at 1.8 V, 136 analysed days: 157.7–159.4 µm/s, −0.82 % from April to
August. In v2 each day's response is scaled by $(v_d/v_{\mathrm{table}})^{E}$ (prd_22).

### prd_16_model_ingredients — the measurement model
(a) Intrinsic transmission $T_0(v)$ for Fe thickness 400 / 605 / 800 nm: the overlap of the α-Fe emission sextet (source)
with the absorption sextet (absorber) at relative velocity $v$, base width $b = 0.022$ mm/s; deeper and wider for thicker
Fe. (b) The 200 Hz drive with the 1.6 ms exposures: the velocity runs from $v_0$ down to $0.54\,v_0$ inside the window.
(c) Transmission against drive amplitude $V$: at constant velocity, $T_0(V)$; exposure-averaged,
$\langle T_0(V\cos\omega t)\rangle_{|t| < 0.8\,\mathrm{ms}}$; and with the velocity smear. Averaging widens the central dip by
×1.2 (half width 0.148 → 0.177 mm/s) and washes out the outer satellites.

### prd_17_drive_tilt — why pixels see different velocities
(a) The source moves along the beam axis (piezo) and, in phase, laterally (vibration of the mount); the sum is an effective
velocity $\mathbf u = v_z\,(f_x,\,f_y,\,1)$, tilted 24.5° toward the top of the map ($f_y = -0.457$) and 3.2° toward the
bare side ($f_x = -0.055$) (step-03 satellite fit). A pixel at $(x, y)$, at distance $D = 28.37$ mm, sees the projection on
its line of sight $\hat{\mathbf n}$:

$$g = \frac{\mathbf u\cdot\hat{\mathbf n}}{v_z} = \frac{D + f_x x + f_y y}{r},\qquad r = \sqrt{x^2 + y^2 + D^2}.$$

On the axis at ±14 mm: $g = 1.10$ (top), 0.69 (bottom). (b) $g$ of every pixel from the 03c fit, with contours of the
formula. (c) Schematic: a pixel with smaller $g$ sees a dip that is $1/g$ wider on the drive axis, so its slope at the
operating point (dashed) differs — this is why $R_i$ must be known per pixel. (c) uses a Lorentzian for illustration only.

---

## PRD — δ and its stability

### prd_20_maps_averaging — δ at four averaging scales
$\delta/\bar\delta - 1$ at $1\times1$, $4\times4$, $8\times8$ and $16\times16$ pixels (inverse-variance means), with column
and row profiles. Noise and real variation ($\sqrt{\mathrm{rms}^2 - \mathrm{noise}^2}$): 12.0 / 2.56 %, 3.06 / 1.59 %,
1.54 / 1.54 %, 0.75 / 1.44 %. The noise falls as $1/N$ while a structure of ≈ 1.4 % (≈ $9\times10^{-13}$ eV) remains:
$\delta$ is not uniform at the 1 % level.

### prd_21_map_marginals — δ map with marginals
$\delta$ in $8\times8$ blocks (0.8 mm, ±5 %) with column and row profiles (8-line bins, counting error ≈ 0.21 %) and the gold
edge. The profiles are not flat: $\chi^2/\nu$ against a constant 3.8 (columns) and 9.7 (rows). 1 % of $\delta$ =
$6.5\times10^{-13}$ eV.

### prd_22_correction_sequence — how the v2 normalisation is built
Every day $d$ is normalised with its own night. The v2 headline response and $\delta$ of pixel $i$ are

$$R_{d,i} = s_i\,\frac{\partial T_i}{\partial\Delta}\;\tilde c\;r_{\mathrm{tile}}\;g_d\left(\frac{v_d}{v_{\mathrm{table}}}\right)^{E_i},$$

$$\delta_{d,i} = -\frac{\mathrm{fw}-\mathrm{bw}}{R_{d,i}\,W}\;\big[1 + s_a\,\Delta n_{3,i}\,(A_N - A_d)\big]\;\big[1 + (c_0 + c_1\,\Delta n_{3,i})(18.54\,\mathrm{mCi} - A_d)\big],$$

with $s_i\,\partial T_i/\partial\Delta$ the model response, $\tilde c$ the median pixel chord, $r_{\mathrm{tile}}$ the depth ratio
(prd_14), $g_d$ the night factor (that night's measured / model response over the whole detector), $v_d$ the day's lock-in
velocity (prd_15), and the two pile-up factors: (a) the depth's pile-up pattern moved from the scan activity $A_N$ to the
day's activity $A_d$, (b) the rate dependence of $\delta$ brought to 18.54 mCi ($\Delta n_{3,i}$ = the pixel's $n_3$ minus the
mean). The figure shows the daily whole-detector $\delta$ after each stage. Its slope against activity goes
−0.70 → −0.26 → −0.21 → −0.19 → $-0.003 \pm 0.015$ % per mCi; $\chi^2/\nu$ about the mean 22.7 → 4.1 → 3.1 → 2.9 → 1.26;
the mean $4.540 \to 4.633 \to 4.670\times10^{-3}$ ($6.34 \to 6.53\times10^{-11}$ eV).

### prd_23_daily_allan — δ day by day and its Allan deviation
(a) Whole-detector $\delta_d$ for each of the 136 days (17 outlier days removed, prd_25), inverse-variance mean
$\bar\delta = (4.6702 \pm 0.0016)\times10^{-3} = 6.527\times10^{-11}$ eV; $\chi^2/\nu = 1.26$ against a constant
($\nu = 135$). (b) Allan deviation of the daily series,

$$\sigma(\tau) = \sqrt{\tfrac12\,\big\langle\big(\bar\delta_{k+1}(\tau) - \bar\delta_k(\tau)\big)^2\big\rangle},$$

with $\bar\delta_k(\tau)$ the mean over the $k$-th block of $\tau$ days, against the counting-noise expectation (dashed, from
simulations). It follows the noise down to a minimum of $0.42\times10^{-5}$ ($5.9\times10^{-14}$ eV) at $\tau = 16$ d
(noise $0.50\times10^{-5}$); errors ≈ $\sigma/\sqrt{N_{\mathrm{pairs}}}$.

### prd_24_activity_pileup — δ against source activity and the pile-up correction
(a) Daily $\delta$ against the source activity $A_d$: before pile-up correction (b) the slope is $-0.19 \pm 0.01$ % per
mCi; after bringing every day to 18.54 mCi it is $-0.00 \pm 0.01$ % per mCi ($\chi^2/\nu = 1.27$ for both lines).
(b) The coefficients by month: $\mathrm d\ln/\mathrm dn_3$ of the main-data fw − bw, $-0.378 \pm 0.036$ per mCi
($\chi^2/\nu = 3.74$), and of the nightly depth, $s_a = -0.228 \pm 0.005$ per mCi ($\chi^2/\nu = 0.95$); their difference
$c_1 = -0.150 \pm 0.036$ per $n_3$ per mCi enters $\delta$ (prd_22). Extrapolated to 0 mCi, $\delta = 4.834\times10^{-3}$.

### prd_25_outlier_days — which days are dropped
For 153 candidate days, 12 day-by-day quantities (night-scan flagged pixels, main-data frames, night factor, …) are turned
into a score = deviation from the 15-day running median, in units of the error scaled to the typical scatter (metrics with
an error) or of $1.4826\times\mathrm{MAD}$ of those deviations (metrics without); a day is dropped if any $|\mathrm{score}| > 4$.
This flags 17 days (mostly a bad night scan or a short main-data day), leaving 136. (b) Main-data frames and flagged night
pixels, dropped days open. The selection file is the v1 one (`complete_analysis_v1_R4_fwbw_kfit/daily_outliers_v1.pkl`);
v2 uses the same 17 days.

### prd_26_slow_piezo — the slow-piezo polarity test
A slow piezo, driven by a ±19 nA current whose sign alternates, adds a small static offset to the source position.
$D = \delta^{(+)} - \delta^{(-)}$ is $\delta$ from the frames with positive current minus that with negative current, same
normalisation. (a) $D$ map in $16\times16$ blocks: $\chi^2/\nu$ against zero 0.95 (blocks), 0.97 (column profile), 1.43 (row
profile). (b) Daily $D$: $\bar D = (-0.78 \pm 0.31)\times10^{-5} = (-1.10 \pm 0.43)\times10^{-13}$ eV, $\chi^2/\nu = 1.18$.
(c) Allan deviation, minimum $0.69\times10^{-5}$ at 48 d (noise $0.59\times10^{-5}$).
In energy and velocity: $\Delta E = (-1.10 \pm 0.44)\times10^{-13}$ eV, $\Delta v = \bar D\,W = (-2.29 \pm 0.91)$ nm/s; since a static source velocity $v_s$ adds equally to fw and bw, $\Delta v = v_s^{(+)} - v_s^{(-)} = 2v_s$, i.e. $v_s = (-1.14 \pm 0.45)$ nm/s per polarity. **Strain gauge** (1 Hz slow control, 3 days May/Jun/Aug, operating minutes): with $I = \pm19$ nA the gauge ramps linearly, $\mathrm d V_{sg}/\mathrm dt = \mp0.4705 \pm 0.0005$ µV/s (stable to 0.2 % over the run; 131 µV peak-to-peak per ≈ 300 s half-cycle), the sign of the slope opposite to the current. With the gauge calibration $x = V_{sg}/(0.2\times2)$, i.e. $\kappa_{sg} = 2.5$ nm/µV (`temp_lorenzo/talk_pics_and_gifs.ipynb`), $|v_s^{sg}| = 2.5\times0.4705 = 1.18$ nm/s and $|\Delta v^{sg}| = 2.35$ nm/s, against the Mössbauer $2.29 \pm 0.91$ nm/s (ratio $0.97 \pm 0.39$); with the fast-drive tilt projection $\langle g\rangle = 0.89$ the prediction is 2.09 nm/s. The sign relation (which current sign moves the source toward the absorber) is not documented.

### prd_27_radial_profiles — δ against distance from the source
$\delta$ in 1 mm rings around the source foot, bare and Au side separately, leaving out pixels within the 2.72 mm blur radius
of the gold edge. Top axis: radius on the sample plane ($\times\,d_{sa}/d_{sd} = 0.595$). Au − bare = $-0.03 \pm 0.07$ %
($-2\times10^{-14}$ eV) on average, $\chi^2/\nu = 4.3$ against a constant (radial structure). Beyond 18 mm the rings are only
partly on the detector.

### prd_28_sample_plane — δ back on the sample
Each pixel sees the sample through the 8 mm source disc, so the camera map is the sample map blurred. Ridge inversion:

$$\hat\delta_{\mathrm{sample}} = \arg\min\;\Big[\sum_i \frac{\big(P\,\delta_{\mathrm{sample}} - \delta_{\mathrm{camera}}\big)_i^2}{\sigma_i^2} + \lambda\,\big|\nabla\delta_{\mathrm{sample}}\big|^2\Big],$$

with $P$ the source-disc projection and $\lambda = 7.15$ chosen so that $\chi^2/N = 1.000$; point response FWHM 1.0 mm, cell
noise 1.6 %. Shown ±6 %, with the gold edge and marginals; the marginal bands treat cells as independent (approximation).

### prd_29_uncertainty_budget — error of the half differences (30 mm square)
The only error is a block bootstrap of the map: the square is cut into blocks, the blocks are drawn with replacement, and
each half difference $D = \bar\delta_A - \bar\delta_B$ is recomputed; its standard deviation over the draws is the error.
It contains the counting noise and the spatial structure of the map. Pixels closer than the point-spread disc of one
sample point on the detector,

$$d_{psf} = 2R_{src}\,\frac{d_{sd}-d_{sa}}{d_{sa}} = 2\cdot4\,\frac{28.37-16.87}{16.87} = 5.45\ \mathrm{mm},$$

share the same sample points and are not independent, so the block is set to $d_{psf}$. (a) The bootstrap error against
the block size: from the counting error (dotted) at 0.4 mm it rises while the blocks are smaller than $d_{psf}$ and levels
off beyond it (bare − Au 1.31 at 5.45 mm, 1.31 at 6.4, 1.38–1.42 at 8–9.6 mm); the halves of the detector run out of blocks
($\ge 8$ per half shown). The error of the error is about $1/\sqrt{2N_{blocks}}$, ±12 % with 36 blocks. (b) The values with the
counting error and the bootstrap error, in $10^{-5}$ of $\delta$ ($1\times10^{-5} = 1.41\times10^{-13}$ eV): bare − Au
$-0.16 \pm 1.31$ ($-0.2 \pm 1.8\times10^{-13}$ eV), top − bottom $-0.42 \pm 1.37$, bare − Au in the top half $+1.56 \pm 1.79$,
in the bottom half $-1.57 \pm 1.92$ (counting alone 0.34 / 0.34 / 0.51 / 0.46). No calibration, pile-up or estimator term is
added: the alternative calibrations of step 5 lack the v2 day loop and measure its effect rather than an uncertainty.
From `processed_data/complete_analysis_v2/psf_block_map_v1.pkl` (`tools/psf_block_map.py`).

---

## PRD — temperature and hardware

### prd_30_temperature_stability — temperatures over the run
Daily means minus the period mean (line) and the daily spread (band) of the chamber temperature, room temperature, camera
temperature $T_{\mathrm{cam}}$ and sample temperature from the RTD bridge, $\Delta T = 4\,\Delta V/(\alpha V_{\mathrm{exc}})$
($\alpha = 0.00385$/K, $V_{\mathrm{exc}} = 2$ V, i.e. 1.925 mV/K), only minutes at the operating point, Apr 3 – Sep 8 (shaded:
Apr 24–28 not used). Day-to-day rms: 130 mK (chamber), 119 mK (room), 0.70 mK ($T_{\mathrm{cam}}$; its daily spread of 16 mK
is the ≈ 17 min chiller cycle), 36 mK (sample, which follows the chamber with 0.28 K/K). Scale: a sample temperature change
$\Delta T$ shifts the line by the second-order Doppler shift, $7.30\times10^{-4}$ mm/s per K, so
$\Delta\delta = 7.30\times10^{-4}\,\Delta T/W$ and $1\times10^{-5}$ of $\delta$ ≈ 4.0 mK.

### prd_31_drive_heating — heating of the sample by the piezo drive
The piezo dissipates power that grows with the drive amplitude and warms the sample. The sample temperature (RTD, minute data)
is fitted with a one-time-constant thermal model,

$$T_{\mathrm{RTD}}(t) = c_0 + c_1 t + b\,T_{\mathrm{ch,lag}}(t) + k\int_{-\infty}^{t} V_{pp}(t')^{\,p}\;\frac{e^{-(t-t')/\tau}}{\tau}\,\mathrm dt',$$

where $c_0 + c_1t$ is an offset and slow drift, $T_{\mathrm{ch,lag}}$ the chamber temperature through a fixed 130 min
first-order lag (the sample follows its surroundings slowly), and the last term the drive heating: heat input
$\propto V_{pp}^{\,p}$, filtered by a single thermal mass with time constant $\tau$. The steady-state excess is
$\Delta T_\infty = k\,V_{pp}^{\,p}$. A pure dielectric loss would give $p = 2$ ($P \propto fCV^2$); $p > 2$ means the loss per
cycle grows with amplitude (hysteresis of the piezo ceramic) — an empirical exponent. Fit window Aug 20 – Sep 15, which
contains the September scans up to 37.8 V and so fixes $p$ and $\tau$: **$p = 2.77 \pm 0.28$, $\tau = 3.1$ h**, residual rms
1.1 mK. (a) 158 nightly scans stacked (quadratic baseline removed): the scan warms the sample by $+0.318 \pm 0.009$ mK,
peaking ≈ 10 min after the 13.5 V step; the nightly scan is not part of the main data. (b) September scans, measured excess
and model; an unexplained +20 mK spike on Sep 13 with the drive parked. (c) $\Delta T_\infty$ against $V_{pp}$: 0.025 mK at the
1.8 V operating point (far below the 4 mK of $1\times10^{-5}$ of $\delta$; an extrapolation of the power law below the fitted
10–38 V range), 6.7 mK at 13.5 V, 117 mK at 37.8 V; the fine scan (effective 23.5 V) measured +30 mK against 31 mK
predicted. Limits: one time constant, chamber lag held fixed. The earlier `piezo_drive_heating.ipynb` converted with the
chamber-T slope (527 µV/K) and its mK values are 3.65× larger.

### prd_32_rtd_bridge — the RTD Wheatstone bridges (drawn)
(a) Absolute bridge: one platinum RTD ($R_{\mathrm{RTD}}$) against three reference resistors $R_{\mathrm{ref}}$, excited with
$\pm V_{\mathrm{exc}} = 2$ V. For a quarter bridge with $R_{\mathrm{RTD}} = R_{\mathrm{ref}}(1 + \alpha\Delta T)$ the output is
$\Delta V \approx \tfrac14\,\alpha\,V_{\mathrm{exc}}\,\Delta T = 1.925$ mV/K. (b) Differential bridge: two RTDs in adjacent
arms, so $\Delta V \propto T_1 - T_2$ and the common temperature cancels. (c) The excitation polarity is reversed every
≈ 21 s; each $(+,-)$ pair is demodulated, $V = (V_+ - V_-)/2$, which removes thermo-electric offsets; the results are
`rtd_abs` and `rtd_diff` of the slow control. The topology is inferred from the formula in `thermal.ipynb`; no schematic or
resistor values were found, and which RTDs go to which bridge is not documented — to be checked against the hardware.

### prd_33_technical_scheme — the whole apparatus (drawn)
Inside the Cu enclosure: ⁵⁷Co on the fast + slow piezo stage, ⁵⁷Fe absorber with its Au half and RTDs, HOPG window, ePix10k.
Instruments: fast drive (200 Hz, 1.8 Vpp = 0.158 mm/s, lock-in amplitude $A$ and phase $\varphi$), slow-piezo current source
(±19 nA, sign alternating), RTD bridges, camera chiller ($T_{\mathrm{cam}} = 22.000$ °C), environment sensors; all logged at
1 Hz in the MySQL table `slowcontrol.science_run1`. Data path: frames (1.6 ms exposures, fw/bw alternating every 2.5 ms,
zero-suppressed at 50 ADU in L1, raw kept 1/100, L0 at 1/s) to the DAQ host (.4) and its local 10-disk RAID5 `/data`; the
analysis host (.2) reads it over NFS and holds `/data2` and the NAS stores `/data3`, `/data4`. Inferred, to be confirmed:
slow piezo on the source stage, its 300 s sign period, lock-in reading the strain gauge, the database as a separate box.

### prd_40_environment — environmental and drive monitors (appendix)
Daily means (line) and 5–95 % range (band) of the slow control, operating minutes only ($V_{pp} = 1.8$ V, slow-piezo current
on), local time (slow-control TIME − 7 h): room $T$ 24.28 °C (day-to-day rms 0.12 K), chamber $T$ 22.97 °C (0.13 K), room and
chamber humidity 44 / 56 % (rms 6 / 5 %), pressure 1011 hPa (rms 2.5 hPa), slow-piezo $|I| = 19$ nA (constant), drive lock-in
amplitude $A$ relative to its median (−1 % from April to September, the slow fall of the drive response). Shaded: Apr 24–28.

### prd_41_fluorescence_maps_report, prd_42_ag_window_model_report — fluorescence lines (appendix)
Copies of the v2 report figures (not restyled; the product they are built from was not located). Per pixel, line area / 122 keV
counts of Ag Kα, Ag Kβ, W Kα and Au Kα from a fit of cubic background + tabulated doublets with shapes fixed from the detector
sum, with one fitted pixel each; Ag from the silver paste of the HOPG window (strongest at the corners), W from outside the field
(edge rows), Au from the attractor. prd_42: Ag Kα against a model of silver along the window edge.

### Not made
prd_34 (RTD polarity null test): its input reads the slow-control time 7 h off, so the RTD polarity labels are wrong.
