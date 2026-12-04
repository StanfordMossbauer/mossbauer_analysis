"""Shared look of the v2 paper figures (PRL / PRD): light, sans-serif, thin lines, APS column widths."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
COL1, COL2 = 3.375, 7.0          # APS single / double column width (inches)
C = dict(source='#d1495b', fe='#8d99ae', au='#e0a526', hopg='#5fa777', det='#3d7bbf', cu='#c97b4a', ink='#2b2d42',
         grey='#9aa0a6', light='#eef1f5', fw='#d1495b', bw='#3d7bbf', fit='#d1495b', data='#2b2d42', band1='#3d7bbf', band2='#a9c6e8')
def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'axes.edgecolor': C['ink'], 'axes.labelcolor': C['ink'], 'xtick.color': C['ink'], 'ytick.color': C['ink'], 'text.color': C['ink'],
        'lines.linewidth': 1.0, 'legend.frameon': False, 'savefig.dpi': 400, 'pdf.fonttype': 42, 'figure.dpi': 150})
def label(ax, s, x=-0.02, y=1.0, **kw):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='top', ha='right', **kw)
def save(fig, path):
    fig.savefig(str(path) + '.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(str(path) + '.png', bbox_inches='tight', pad_inches=0.02, dpi=300)
    print('saved', path)

def piezo(ax, x0, y0, length, height, angle_deg=0.0, n=6, ec=None, fc='#f4f5f7', lw=0.6, zorder=3):
    """Piezo stack drawn as a thin box with a spring (zigzag) inside; (x0, y0) = centre of the face that carries the source,
    the box extends backwards by `length` along the direction angle_deg (0 = along +x)."""
    import numpy as np
    from matplotlib.patches import Polygon
    ec = ec or C['ink']; a = np.radians(angle_deg); u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]]); p0 = np.array([x0, y0])
    corners = [p0 + s * height / 2 * v - t * length * u for s, t in ((1, 0), (1, 1), (-1, 1), (-1, 0))]
    ax.add_patch(Polygon(corners, closed=True, fc=fc, ec=ec, lw=lw, zorder=zorder))
    t = np.linspace(0.08, 0.92, 2 * n + 1); s = np.r_[0, np.tile([0.32, -0.32], n)[:2 * n - 1], 0]
    pts = np.array([p0 - ti * length * u + si * height * v for ti, si in zip(t, s)])
    ax.plot(pts[:, 0], pts[:, 1], color=ec, lw=lw, zorder=zorder + 0.1, solid_joinstyle='miter')
