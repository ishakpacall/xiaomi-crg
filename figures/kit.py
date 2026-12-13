"""Drawing kit for Figure 3 (units: mm, y downwards)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle
_TG = '/usr/share/texmf/fonts/opentype/public/tex-gyre/'
for f in ['texgyretermes-regular', 'texgyretermes-bold', 'texgyretermes-italic', 'texgyretermes-bolditalic']:
    try:
        fm.fontManager.addfont(_TG + f + '.otf')  # TeX Gyre Termes (Times-like); falls back to other serif fonts
    except (FileNotFoundError, OSError):
        pass
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Times New Roman', 'DejaVu Serif'], 'pdf.fonttype': 42, 'mathtext.fontset': 'stix'})
MM = 1 / 25.4
INK, GREY = '#222a33', '#6b7480'
PAL = {  # edge, panel fill, box fill, title
    'orange': ('#d99a5b', '#fdf6ee', '#fbe9d6', '#b5681f'),
    'navy':   ('#6d6a9c', '#f6f6fa', '#e9e8f2', '#3f3c78'),
    'grey':   ('#a5a9ae', '#f7f7f8', '#ececed', '#5d6269'),
    'blue':   ('#5d86bd', '#f2f6fb', '#e2ebf6', '#2c5d9e'),
    'green':  ('#5aa88b', '#f1f8f5', '#dff0e8', '#2b7c5e'),
    'red':    ('#c9606f', '#fcf3f4', '#f6dde1', '#a23446'),
    'purple': ('#9575b8', '#f7f3fb', '#ebe2f4', '#6a4596'),
}


def canvas(W, H):
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    return fig, ax


def panel(ax, x, y, w, h, c, title, ts=8.2, dashed=False, title2=None, left=False, tx=None):
    e, pf, _, tc = PAL[c]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=pf, ec=e,
                                lw=0.9 if not dashed else 0.8, ls=(0, (3, 2)) if dashed else '-', zorder=1))
    ax.text(tx if tx is not None else (x + 3 if left else x + w / 2), y + 3.6, title, ha='left' if left else 'center', va='center', fontsize=ts, fontweight='bold', color=tc, zorder=5,
            bbox=dict(fc=pf, ec='none', pad=0.8))
    if title2:
        ax.text(x + w / 2, y + 7.0, title2, ha='center', va='center', fontsize=ts, fontweight='bold', color=tc, zorder=5)


def box(ax, x, y, w, h, c, l1, l2=None, l3=None, stack=0, s1=7.2, s2=6.2, bold=False):
    e, _, bf, tc = PAL[c]
    for k in range(stack, 0, -1):
        ax.add_patch(FancyBboxPatch((x + 0.9 * k, y - 0.9 * k), w, h, boxstyle='round,pad=0,rounding_size=0.9',
                                    fc=bf, ec=e, lw=0.7, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.9', fc=bf, ec=e, lw=0.8, zorder=3))
    cx, cy = x + w / 2, y + h / 2
    lines = [(l1, s1, INK, 'bold' if bold else 'normal')]
    if l2: lines.append((l2, s2, GREY, 'normal'))
    if l3: lines.append((l3, s2, GREY, 'normal'))
    n = len(lines); step = 2.9
    for i, (t, s, col, fw) in enumerate(lines):
        ax.text(cx, cy + (i - (n - 1) / 2) * step, t, ha='center', va='center', fontsize=s, color=col,
                fontweight=fw, zorder=4)
    return (x, y, w, h)


def node(ax, x, y, r, sym, c='navy', size=9):
    e = PAL[c][0]
    ax.add_patch(Circle((x, y), r, fc='white', ec=INK, lw=0.8, zorder=4))
    ax.text(x, y + 0.1, sym, ha='center', va='center', fontsize=size, color=INK, zorder=5)


def arrow(ax, pts, c=INK, dashed=False, lw=0.75, head=True):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=c, lw=lw, ls=(0, (3, 2)) if dashed else '-', solid_joinstyle='miter', zorder=2.5)
    if head:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1
        st = (x1 - (x1 - x0) / L * 1.2, y1 - (y1 - y0) / L * 1.2)
        ax.annotate('', xy=pts[-1], xytext=st, arrowprops=dict(arrowstyle='-|>,head_length=0.45,head_width=0.22',
                    color=c, lw=lw, shrinkA=0, shrinkB=0), zorder=2.5)


def lab(ax, x, y, s, size=6.2, c=GREY, ha='center', style='italic', bg=True):
    ax.text(x, y, s, ha=ha, va='center', fontsize=size, color=c, style=style, zorder=6,
            bbox=dict(fc='white', ec='none', pad=0.9) if bg else None)


def save(fig, name):
    fig.savefig(name + '.png', dpi=600, facecolor='white')
    fig.savefig(name + '.pdf', facecolor='white')


def gap(ax, x, y, vertical=True, L=1.6):
    if vertical:
        ax.plot([x, x], [y - L / 2, y + L / 2], color='white', lw=2.6, zorder=2.55, solid_capstyle='butt')
    else:
        ax.plot([x - L / 2, x + L / 2], [y, y], color='white', lw=2.6, zorder=2.55, solid_capstyle='butt')
