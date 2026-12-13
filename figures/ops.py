"""Layer-style blocks for architecture diagrams (mm units, y downwards)."""
from icons import *
from matplotlib.patches import FancyBboxPatch, Circle

K = {  # kind -> (edge, fill)
    'norm':   ('#c9a23e', '#fbf1d3'),
    'feat':   ('#6d6a9c', '#e9e8f2'),
    'frozen': ('#8f949b', '#e6e7e9'),
    'fit':    ('#4f9e80', '#dcefe6'),
    'ret':    ('#5d86bd', '#e0eaf6'),
    'gate':   ('#c9606f', '#f6dde1'),
    'io':     ('#b5681f', '#fbe9d6'),
}


SCALE = 1.0
LW = 0.75


def op(ax, cx, y, w, h, kind, text, size=5.3, stack=0, rot=0, bold=False):
    e, f = K[kind]
    x = cx - w / 2
    sg = 1 if stack >= 0 else -1
    for k in range(abs(stack), 0, -1):
        ax.add_patch(FancyBboxPatch((x + 0.8 * k, y - sg * 0.8 * k + (0 if sg > 0 else 0)), w, h, boxstyle='round,pad=0,rounding_size=0.8',
                                    fc=f, ec=e, lw=0.6, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.8', fc=f, ec=e, lw=0.7, zorder=3))
    ax.text(cx, y + h / 2, text, fontsize=size * SCALE, color=INK, ha='center', va='center', rotation=rot, zorder=4,
            linespacing=1.12, fontweight='bold' if bold else 'normal')
    return (cx, y, y + h)


def up(ax, x, y0, y1, **kw):
    arrow(ax, [(x, y0), (x, y1)], **kw)


def merge(ax, x, y, sym, r=1.9, size=6.8):
    ax.add_patch(Circle((x, y), r, fc='white', ec=INK, lw=0.7, zorder=4))
    ax.text(x, y + 0.08, sym, fontsize=size, ha='center', va='center', color=INK, zorder=5)


def frame(ax, x, y, w, h, title, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.5', fc='#fafbfc', ec='#b8bec7',
                                lw=0.7, ls=(0, (3, 2)), zorder=0.5))
    ax.text(x + w / 2, y + h + 9.6, title, fontsize=7.4, fontweight='bold', color=INK, ha='center', va='center')
    if sub:
        ax.text(x + w / 2, y + h + 6.2, sub, fontsize=5.4, color=GREY, style='italic', ha='center', va='center')


def io(ax, x, y, text, size=5.6):
    ax.text(x, y, text, fontsize=size * SCALE, color='#3b4450', style='italic', ha='center', va='center', zorder=5)


def oplegend(ax, x, y, items, gap=4.5):
    for kind, t in items:
        e, f = K[kind]
        ax.add_patch(FancyBboxPatch((x, y - 1.3), 3.4, 2.6, boxstyle='round,pad=0,rounding_size=0.5', fc=f, ec=e, lw=0.6))
        ax.text(x + 4.4, y, t, fontsize=6.2, va='center', color=INK)
        x += 4.4 + len(t) * 1.15 + gap
