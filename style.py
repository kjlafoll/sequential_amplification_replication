import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9.5})
OUT = os.environ.get('FIG_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
os.makedirs(OUT, exist_ok=True)
def clean(ax):
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, pil_kwargs={'quality': 95})
    fig.savefig(os.path.join(OUT, name.replace('.jpg', '_preview.png')), dpi=90)

def _export_data(fig, name):
    """Write the data behind every plotted line and point to output/data/<figure>.csv (machine-readable)."""
    import csv
    ddir = os.path.join(OUT, 'data'); os.makedirs(ddir, exist_ok=True)
    rows = []
    for i, ax in enumerate(fig.axes):
        title = ax.get_title(); xl = ax.get_xlabel(); yl = ax.get_ylabel()
        for j, ln in enumerate(ax.get_lines()):
            x, y = ln.get_xdata(), ln.get_ydata()
            try: pairs = list(zip([float(v) for v in x], [float(v) for v in y]))
            except (TypeError, ValueError): continue
            lab = ln.get_label(); lab = '' if lab.startswith('_') else lab
            for xv, yv in pairs: rows.append([i, title, lab or f'series {j}', xl, yl, xv, yv])
        for j, c in enumerate(ax.containers):
            for p in getattr(c, 'patches', []):
                rows.append([i, title, c.get_label() if not c.get_label().startswith('_') else f'bars {j}', xl, yl,
                             p.get_x() + p.get_width() / 2, p.get_height()])
    if rows:
        with open(os.path.join(ddir, name.replace('.jpg', '.csv')), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['panel', 'panel_title', 'series', 'x_label', 'y_label', 'x', 'y']); w.writerows(rows)

_save_image = save
def save(fig, name):
    _save_image(fig, name); _export_data(fig, name)
