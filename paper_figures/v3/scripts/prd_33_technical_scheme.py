"""PRD Fig. 33: technical scheme of the apparatus, drive, thermometry, camera and data flow. Drawn, no data.
Facts used (CLAUDE.md, thermal.ipynb, mossbauer_analysis/sql.py, prl_fig1.py): 57Co source on a piezo stage, fast drive 200 Hz
(operating Vpp 1.8 V, 0.158 mm/s) read back by a lock-in (amplitude A, phase phi; velocity from the strain-gauge constant C_SG);
slow piezo driven by a current source at +/-19 nA (sign alternating, 600 s cycle); 57Fe absorber with Au half; HOPG window; Cu
enclosure; ePix10k camera, 1.6 ms exposures, fw / bw frames alternating every 2.5 ms, L1 zero-suppressed at 50 ADU, raw 1/100
and L0 1/s kept; camera held at 22.000 C by a chiller; 3 RTDs on the sample read by the absolute and differential bridges with
+/-2 V excitation reversed every ~21 s; chamber / room T, humidity, pressure; MySQL slowcontrol.science_run1 at 192.168.2.2;
DAQ host .4 (local /data = 10-disk RAID5 md127); analysis host .2 (/data2 local disk, NFS-exported; /data3 .10 NAS, /data4 NAS
192.168.2.18; two 2.5 GbE NICs).
"""
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch, Circle
from style import setup, C, COL2, save
setup()
OUT = '/home/analysis/mossbauer_analysis/paper_figures/v3/prd/prd_33_technical_scheme'
fig = plt.figure(figsize=(COL2, 3.45)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 48); ax.set_aspect('equal')

def box(x, y, w, h, title, lines=(), ec=C['ink'], fc='white', fs=6.3, tfs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.9', fc=fc, ec=ec, lw=0.7))
    ax.text(x + 0.9, y + h - 0.8, title, fontsize=tfs, va='top', ha='left', color=ec if ec != C['ink'] else C['ink'], fontweight='bold')
    for i, s in enumerate(lines):
        ax.text(x + 0.9, y + h - 3.2 - 2.15 * i, s, fontsize=fs, va='top', ha='left', color=C['ink'])
def arrow(p, q, col=C['grey'], txt=None, tpos=0.5, toff=(0, 0.8), both=False, ls='-', ha='center', fs=5.8, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='<|-|>' if both else '-|>', mutation_scale=5, lw=0.6, color=col, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
    if txt:
        m = np.array(p) + tpos * (np.array(q) - np.array(p)) + np.array(toff)
        ax.text(*m, txt, fontsize=fs, ha=ha, va='center', color=C['ink'])

# ---------------- apparatus (top left) ----------------
ax.add_patch(Rectangle((1.5, 19.5), 38.5, 27, fc='#fbf4ef', ec=C['cu'], lw=0.9, joinstyle='miter'))
ax.text(2.6, 45.6, 'Cu enclosure', color=C['cu'], fontsize=7, va='top')
YC = 33.0; XS, XA, XH, XD = 10.5, 25.0, 28.0, 34.5
ax.add_patch(Polygon([[XS, YC + 1.2], [XD, YC + 9.5], [XD, YC - 9.5], [XS, YC - 1.2]], fc='#dde6f2', ec='none', alpha=0.8))
ax.add_patch(Rectangle((4.0, YC - 2.2), 3.0, 4.4, fc='#e9ecef', ec=C['ink'], lw=0.6))      # fast piezo
ax.add_patch(Rectangle((7.2, YC - 1.6), 2.6, 3.2, fc='#f4f1e8', ec=C['ink'], lw=0.6))      # slow piezo
ax.add_patch(Rectangle((9.8, YC - 1.8), 0.7, 3.6, fc=C['source'], ec='none'))
ax.text(5.5, YC + 3.0, 'fast', fontsize=6, ha='center'); ax.text(8.5, YC + 2.4, 'slow', fontsize=6, ha='center')
ax.text(7.0, YC + 5.6, 'piezo stage', fontsize=6, ha='center')
ax.text(11.0, YC + 2.0, r'$^{57}$Co', fontsize=6.5, ha='left', va='bottom', color=C['source'])
ax.add_patch(Rectangle((XA - 0.4, YC - 7.5), 0.4, 15, fc=C['fe'], ec='none'))
ax.add_patch(Rectangle((XA, YC - 7.5), 0.35, 7.5, fc=C['au'], ec='none'))
ax.text(XA - 0.2, YC + 10.5, r'$^{57}$Fe absorber' + '\n(Au half)', fontsize=6, ha='center', va='bottom', color='#5c677d', linespacing=0.95)
for yy in (YC + 6.0, YC + 3.6, YC - 5.0):                                                   # RTDs on the sample
    ax.add_patch(Rectangle((XA - 1.4, yy - 0.35), 0.9, 0.7, fc='white', ec=C['source'], lw=0.6))
ax.text(XA - 1.9, YC + 4.8, 'RTDs', fontsize=5.8, ha='right', va='center', color=C['source'])
ax.add_patch(Rectangle((XH - 0.25, YC - 9.5), 0.5, 19, fc=C['hopg'], ec='none', alpha=0.9))
ax.text(XH + 0.3, YC - 10.2, 'HOPG\nwindow', fontsize=6, ha='center', va='top', color=C['hopg'], linespacing=0.95)
ax.add_patch(Rectangle((XD, YC - 9.5), 0.9, 19, fc=C['det'], ec='none'))
ax.text(XD + 0.4, YC + 10.3, 'ePix10k', fontsize=6.5, ha='center', color=C['det'])

# ---------------- instruments (bottom row) and slow-control bus ----------------
BY, BH = 3.2, 12.3
inst = [(1.5, 12.6, 'fast drive', [r'200 Hz, 1.8 V$_\mathrm{pp}$', '= 0.158 mm/s peak', r'lock-in: $A$, $\varphi$'], C['ink'], 'white'),
        (15.3, 12.4, 'slow piezo', ['current source,', r'$\pm$19 nA; sign', 'flips every 300 s'], C['ink'], 'white'),
        (28.1, 11.6, 'RTD bridges', ['abs. + diff.', r'$\pm$2 V, reversed', 'every ~21 s'], C['source'], '#fbeef0'),
        (40.9, 10.0, 'chiller', [r'$T_\mathrm{cam}$', '= 22.000 °C'], C['det'], '#eef3fa'),
        (52.1, 12.6, 'environment', ['chamber, room T,', 'humidity,', 'pressure'], C['hopg'], '#eef6f0')]
for x, w, t, L, ec, fc in inst:
    box(x, BY, w, BH, t, L, ec=ec, fc=fc)
    ax.plot([x + w / 2, x + w / 2], [BY, 1.3], color=C['grey'], lw=0.6)
ax.add_patch(FancyArrowPatch((8.0, 1.3), (70.0, 1.3), arrowstyle='-|>', mutation_scale=5, lw=0.6, color=C['grey'], shrinkA=0, shrinkB=0))
ax.text(66.0, 2.1, '1 Hz', fontsize=5.8, ha='center', color=C['grey'])
arrow((5.5, BY + BH), (5.5, YC - 2.2), C['ink'], both=True)
arrow((21.5, BY + BH), (8.5, YC - 1.6), C['ink'], rad=-0.2)
arrow((33.9, BY + BH), (XA - 1.4, YC - 5.0), C['source'], both=True, rad=0.2)
arrow((45.9, BY + BH), (XD + 0.9, YC - 8.0), C['det'], both=True, rad=-0.15)

# ---------------- data side (right) ----------------
box(46.0, 33.0, 21.0, 13.5, 'DAQ host (.4)', ['exposures 1.6 ms; fw / bw', 'alternate every 2.5 ms', 'L1: zero-suppressed, 50 ADU', 'raw 1/100, L0 1/s'], ec=C['det'], fc='#eef3fa')
arrow((35.4, 37.0), (46.0, 40.0), C['det'], txt='frames', tpos=0.5, toff=(0, 1.3))
box(46.0, 19.5, 21.0, 9.5, '/data (local)', ['10-disk RAID5', 'raw / L0 / L1 files'], ec=C['det'])
arrow((56.5, 33.0), (56.5, 29.0), C['det'])
box(71.0, 19.5, 27.5, 27.0, 'analysis host (.2)', ['two 2.5 GbE links', '/data2: local disk, NFS-exported', '/data3, /data4: NAS stores', 'histograms, blocks, fits,', 'this analysis'], ec=C['ink'])
arrow((67.0, 24.0), (71.0, 24.0), C['det'], both=True, txt='NFS', toff=(0, 1.1))
box(71.0, -0.2, 27.5, 15.7, 'slow control (MySQL)', ['slowcontrol.science_run1', r'$V_\mathrm{pp}$, $A$, $\varphi$, $I_\mathrm{sp}$, RTD polarity,', r'rtd_abs, rtd_diff, $T$, $T_\mathrm{cam}$, ...', '1 record / s'], ec=C['ink'], fc=C['light'])
arrow((84.75, 15.5), (84.75, 19.5), C['grey'], txt='SELECT', toff=(4.2, 0))
save(fig, OUT)
