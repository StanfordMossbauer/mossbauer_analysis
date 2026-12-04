"""Build paper_figures/v3/make_figures.ipynb from the cell files scripts/nb_cells/*.py (cells separated by '# %%',
'# %% [markdown]' for text). Order: prl.py first, then prd_*.py by name. Run: python build_notebook.py [--execute]."""
import sys, re, subprocess, shutil
from pathlib import Path
import nbformat as nbf
HERE = Path(__file__).parent; ROOT = HERE.parent
files = [HERE / 'nb_cells/prl.py'] + sorted((HERE / 'nb_cells').glob('prd_*.py'))
nb = nbf.v4.new_notebook()
nb.cells.append(nbf.v4.new_markdown_cell(
    '# Paper figures (complete_analysis_v3)\n\nEvery cell loads only the plotted data from `figure_data/<fig>/<panel>.pkl` '
    '(written by `scripts/export_*.py`), plots ONE panel at its printed size (font 6 pt, ticks and legend 5 pt) and saves '
    '`panels/<fig>/<panel>.png` at 300 dpi; an `assemble(...)` cell per figure places the panels with their letters (8 pt) and '
    'writes `illustrator/<fig>.ai` (PDF-compatible) + `.pdf`. Drawn sketches are vectors in the `.ai`, not pngs. '
    'Explanations of every figure: `INDEX.md`.'))
nb.cells.append(nbf.v4.new_code_cell(
    "import sys, pathlib; sys.path.insert(0, str(pathlib.Path('scripts').resolve()))   # the notebook runs in paper_figures/v3\n"
    "import numpy as np, matplotlib.pyplot as plt\n"
    "from figkit import load, panel, save_panel, assemble, cbar, style, C, FS, FS_SMALL, MM, COL1_MM, COL2_MM\n"
    "import sketches"))
for f in files:
    for chunk in re.split(r'^# %%', f.read_text(), flags=re.M):
        if not chunk.strip():
            continue
        if chunk.startswith(' [markdown]'):
            body = chunk[len(' [markdown]'):].strip('\n')
            nb.cells.append(nbf.v4.new_markdown_cell('\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))))
        else:
            nb.cells.append(nbf.v4.new_code_cell(chunk.strip('\n')))
out = ROOT / 'make_figures.ipynb'; nbf.write(nb, out); print('wrote', out, len(nb.cells), 'cells')
if '--execute' in sys.argv:
    subprocess.run([shutil.which('jupyter-execute') or '/home/analysis/anaconda3/bin/jupyter-execute', '--inplace', str(out)], check=True, cwd=ROOT)
