"""Kit for the v2 paper figures (2026-11-23).

Three steps, kept apart:
  1. export scripts (scripts/export_<fig>.py) read the chain products and `dump()` ONLY the plotted data to
     figure_data/<fig>/<panel>.pkl (a dict of arrays / numbers / strings);
  2. the notebook make_figures.ipynb: one cell per panel, `load()` the pkl, plot one panel at its printed size with the
     panel style (font 6 pt, ticks and legend 5 pt) and `save_panel()` -> panels/<fig>/<panel>.png, 300 dpi, and the same
     panel as panels/<fig>/<panel>.pdf: text and lines as vectors, images (imshow maps) resampled at 300 dpi;
  3. `assemble()` places the panels of a figure at native size (1 png pixel = 1/300 inch, so fonts stay 6 pt), adds the
     panel letters (8 pt bold) and writes illustrator/<fig>.ai (PDF-compatible, opens in Illustrator) + .pdf + a preview png.
     The .pdf / .ai carry the panel pdfs, so labels stay vectors (user 2026-12-29: raster labels looked pixelated); this
     needs pypdf (pip install --user pypdf), without it the panels go in as the 300 dpi pngs, as before. The previews and
     png_dpi pngs are always the raster assembly.
     Drawn sketches are not pngs: they are passed as `vector={key: draw(ax)}` and drawn as vectors in the assembled file.
"""
from pathlib import Path
from io import BytesIO
import pickle
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent        # paper_figures/v3, wherever the folder is checked out
DATA, PANELS, ILLU = ROOT / 'figure_data', ROOT / 'panels', ROOT / 'illustrator'
DPI = 300
MM = 1 / 25.4
FS, FS_SMALL, FS_LETTER = 6, 5, 8
# PRL letter (user 2026-12-10): 8.6 cm wide, every font 6-8 pt -- panel letters 8 pt bold (FS_LETTER), axes (labels and
# ticks) and text labels 7 pt, legends and in-plot notes 6 pt. Pass sizes=PRL to panel(), style(**PRL), fs=FS_PRL to cbar().
# The PRD keeps FS / FS_SMALL.
FS_PRL, FS_PRL_NOTE = 7, 6
PRL = dict(fs=FS_PRL, fs_tick=FS_PRL, fs_legend=FS_PRL_NOTE)
PRL_CBAR = dict(fs=FS_PRL, title_pad=4.5)          # cbar(..., **PRL_CBAR): at 7 pt the title needs room above a tick at the bar's top
COL1_MM, COL2_MM = 86.0, 178.0            # APS single / double column
C = dict(source='#d1495b', fe='#8d99ae', au='#e0a526', au_text='#b07d0a', hopg='#5fa777', det='#3d7bbf', cu='#c97b4a',
         ink='#2b2d42', grey='#9aa0a6', light='#eef1f5', fw='#d1495b', bw='#3d7bbf', fit='#d1495b', data='#2b2d42',
         band1='#3d7bbf', band2='#a9c6e8')


def style(fs=FS, fs_tick=FS_SMALL, fs_legend=FS_SMALL):
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
        'font.size': fs, 'axes.labelsize': fs, 'axes.titlesize': fs, 'xtick.labelsize': fs_tick, 'ytick.labelsize': fs_tick,
        'legend.fontsize': fs_legend, 'legend.title_fontsize': fs_legend, 'legend.frameon': False,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.minor.size': 1.2, 'ytick.minor.size': 1.2,
        'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5, 'axes.labelpad': 1.5,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'axes.edgecolor': C['ink'], 'axes.labelcolor': C['ink'], 'xtick.color': C['ink'], 'ytick.color': C['ink'], 'text.color': C['ink'],
        'lines.linewidth': 0.8, 'lines.markersize': 2.0, 'errorbar.capsize': 0, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': DPI, 'figure.dpi': 100})


style()


# ---------------------------------------------------------------- data
def dump(fig, panel, **data):
    p = DATA / fig; p.mkdir(parents=True, exist_ok=True)
    with open(p / f'{panel}.pkl', 'wb') as f:
        pickle.dump(data, f)
    print('dumped', p / f'{panel}.pkl')


def load(fig, panel):
    with open(DATA / fig / f'{panel}.pkl', 'rb') as f:
        return pickle.load(f)


# ---------------------------------------------------------------- panels
def panel(w_mm, h_mm, sizes=None, **kw):
    """One panel at its printed size (axes box fills the figure; tick labels / axis labels go into the tight bbox).
    sizes: font sizes for style(), e.g. PRL; the PRD defaults when None."""
    style(**(sizes or {}))
    fig, ax = plt.subplots(figsize=(w_mm * MM, h_mm * MM), **kw)
    return fig, ax


PDF_META = {'CreationDate': None}     # no date in the pdfs, so an unchanged figure rewrites byte-identical files


def _pin_insets(fig):
    """fix every locator-placed axes (inset_axes: the colour bars) where the draw puts it. Otherwise a pdf saved with
    bbox_inches='tight' draws the rasterised part of a colour bar (matplotlib rasterises >= 50 colours) small and off at the
    panel's lower left, the bar itself left empty. The png comes out identical either way."""
    fig.canvas.draw()
    for ax in fig.axes:
        if ax.get_axes_locator() is not None:
            pos = ax.get_position(original=False).frozen(); ax.set_axes_locator(None); ax.set_position(pos)


def save_panel(fig, figname, key, facecolor='white'):
    p = PANELS / figname; p.mkdir(parents=True, exist_ok=True)
    _pin_insets(fig)
    kw = dict(dpi=DPI, bbox_inches='tight', pad_inches=0.01, facecolor=facecolor, bbox_extra_artists=list(fig.axes))   # inset colour bars included
    fig.savefig(p / f'{key}.png', **kw)
    fig.savefig(p / f'{key}.pdf', metadata=PDF_META, **kw)    # what assemble() places: vectors, images resampled at DPI
    plt.close(fig)
    w, h = Image.open(p / f'{key}.png').size
    print(f'{figname}/{key}.png  {w / DPI / MM:.1f} x {h / DPI / MM:.1f} mm')


def frame_mm(fig, ax):
    """(left, right) of ax's frame inside the png that save_panel writes, in mm from the png's left edge (same tight bbox
    and pad), so panels can be placed with their frames aligned. Call just before save_panel. Laid out at the save resolution:
    at the screen 100 dpi the text extents, and so the tight bbox, come out up to ~2 mm different from the saved png."""
    dpi0 = fig.dpi; fig.set_dpi(DPI); fig.canvas.draw(); r = fig.canvas.get_renderer()
    tb = fig.get_tightbbox(r, bbox_extra_artists=list(fig.axes))
    ex = ax.get_window_extent(r).transformed(fig.dpi_scale_trans.inverted())
    fig.set_dpi(dpi0)
    return (ex.x0 - tb.x0 + 0.01) / MM, (ex.x1 - tb.x0 + 0.01) / MM


def panel_size_mm(figname, key):
    w, h = Image.open(PANELS / figname / f'{key}.png').size
    return w / DPI / MM, h / DPI / MM


def cbar(fig, ax, im, title='', ticks=None, w='4%', h='70%', fs=FS_SMALL, title_pad=2):
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    cax = inset_axes(ax, width=w, height=h, loc='center left', bbox_to_anchor=(1.03, 0, 1, 1), bbox_transform=ax.transAxes, borderpad=0)
    cb = fig.colorbar(im, cax=cax, ticks=ticks); cb.outline.set_linewidth(0.4); cax.tick_params(length=1.5, labelsize=fs)
    if title:
        cax.set_title(title, fontsize=fs, pad=title_pad, loc='left')
    return cb


# ---------------------------------------------------------------- assembly
def assemble(figname, layout, width_mm, height_mm=None, vector=None, letter_dx=-1.0, letter_dy=0.5, png_dpi=None):
    """layout: list of (key, x_mm, y_mm, letter) -- top-left corner of each panel, y measured downward.
    A png panel is placed at its native size; a vector panel is given as key -> (draw(ax), w_mm, h_mm).
    Letters (8 pt bold) at the top-left corner of the panel, shifted by (letter_dx, letter_dy) mm (up = positive dy).
    png_dpi: also write the whole figure as illustrator/<fig>.png at that resolution (the preview stays at 200 dpi).
    At png_dpi = DPI (300) that png is pixel-exact (_raster_exact): the panel pngs go in unresampled at whole-pixel
    offsets, so every label and map is rendered once at 300 dpi -- the letter's figure files (user 2026-12-29).
    In the .pdf / .ai the png panels are replaced by their vector pdfs (same top-left corner), stacked above the drawn
    sketches and below the letters."""
    vector = vector or {}
    boxes = []
    for key, x, y, letter in layout:
        w, h = (vector[key][1], vector[key][2]) if key in vector else panel_size_mm(figname, key)
        boxes.append((key, x, y, w, h, letter))
    if height_mm is None:
        height_mm = max(y + h for _, _, y, _, h, _ in boxes) + 1.0
    style()
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    rasters, letters = [], []
    for key, x, y, w, h, letter in boxes:
        rect = [x / width_mm, 1 - (y + h) / height_mm, w / width_mm, h / height_mm]
        ax = fig.add_axes(rect)
        if key in vector:
            vector[key][0](ax)
        else:
            ax.imshow(np.asarray(Image.open(PANELS / figname / f'{key}.png').convert('RGB')), interpolation='none', aspect='auto')
            ax.axis('off'); rasters.append((key, x, y, ax))
        if letter:
            letters.append(fig.text((x + letter_dx) / width_mm, 1 - (y - letter_dy) / height_mm, letter, fontsize=FS_LETTER,
                                    fontweight='bold', ha='left', va='bottom', color=C['ink']))
    ILLU.mkdir(exist_ok=True)
    out = ILLU / figname
    fig.savefig(str(out) + '_preview.png', dpi=200)
    if png_dpi == DPI:
        _raster_exact(figname, boxes, vector, width_mm, height_mm, letter_dx, letter_dy, Path(str(out) + '.png'))
    elif png_dpi:
        fig.savefig(str(out) + '.png', dpi=png_dpi)       # panels resampled to png_dpi
    _write_pdf(fig, figname, rasters, letters, Path(str(out) + '.pdf'))
    (ILLU / f'{figname}.ai').write_bytes((ILLU / f'{figname}.pdf').read_bytes())     # PDF-compatible .ai: Illustrator opens it as a document
    plt.close(fig)
    print(f'assembled {figname}: {width_mm:.0f} x {height_mm:.0f} mm -> {out}.ai')


def _raster_exact(figname, boxes, vector, width_mm, height_mm, letter_dx, letter_dy, out):
    """the figure at DPI with every png panel copied in unresampled (figimage) at its top-left corner rounded to the
    pixel grid; drawn sketches and letters rendered at DPI. Placed through axes, as in assemble()'s figure, a panel
    lands at a fractional pixel offset and comes out resampled (~4% of its pixels moved: doubled or dropped columns
    in the labels)."""
    W, H = round(width_mm * MM * DPI), round(height_mm * MM * DPI)               # whole pixels
    wmm, hmm = W / DPI / MM, H / DPI / MM
    style()
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    for key, x, y, w, h, letter in boxes:
        if key in vector:
            vector[key][0](fig.add_axes([x / wmm, 1 - (y + h) / hmm, w / wmm, h / hmm], zorder=0))
        else:
            a = np.asarray(Image.open(PANELS / figname / f'{key}.png').convert('RGB'))
            fig.figimage(a, round(x * MM * DPI), H - round(y * MM * DPI) - a.shape[0], origin='upper', zorder=1)
        if letter:
            fig.text((x + letter_dx) / wmm, 1 - (y - letter_dy) / hmm, letter, fontsize=FS_LETTER, fontweight='bold',
                     ha='left', va='bottom', color=C['ink'], zorder=3)
    fig.savefig(out, dpi=DPI)
    plt.close(fig)


def _write_pdf(fig, figname, rasters, letters, out):
    """the assembled pdf with every png panel replaced by panels/<fig>/<key>.pdf: the figure without the pngs and letters
    (white page, drawn sketches), then the panel pdfs at their top-left corners, then the letters on a transparent page."""
    try:
        from pypdf import PdfReader, PdfWriter, Transformation
    except ImportError:
        PdfReader = None
    pdfs = {key: PANELS / figname / f'{key}.pdf' for key, *_ in rasters}
    if PdfReader is None or not all(p.exists() for p in pdfs.values()):
        print(f'assemble {figname}: ' + ('no pypdf' if PdfReader is None else 'a panel pdf is missing (rerun its panel cell)')
              + ', the panels go into the pdf as 300 dpi pngs')
        fig.savefig(out, dpi=DPI, metadata=PDF_META)
        return
    for *_, ax in rasters:
        ax.set_visible(False)
    for t in letters:
        t.set_visible(False)
    base = BytesIO(); fig.savefig(base, format='pdf', dpi=DPI, metadata=PDF_META)
    for ax in fig.axes:
        ax.set_visible(False)
    for t in letters:
        t.set_visible(True)
    top = BytesIO(); fig.savefig(top, format='pdf', dpi=DPI, metadata=PDF_META, transparent=True)
    w = PdfWriter(clone_from=base); page = w.pages[0]; H = float(page.mediabox.top)
    for key, x, y, _ in rasters:
        p = PdfReader(pdfs[key]).pages[0]; mb = p.mediabox
        tx, ty = x * MM * 72 - float(mb.left), H - y * MM * 72 - float(mb.height) - float(mb.bottom)   # mm from the top-left -> pt from the bottom-left
        page.merge_transformed_page(p, Transformation().translate(tx, ty))
    page.merge_page(PdfReader(top).pages[0])
    w.compress_identical_objects()
    with open(out, 'wb') as f:
        w.write(f)
