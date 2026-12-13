"""Shared drawing helpers for the flow figures (Figures 2-4)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
NAVY, BLUE, ORANGE, GREEN, PURPLE = '#2c3e5a', '#0b5ed7', '#d24b0e', '#0b8a64', '#8a3fc2'
INK, GREY, RULE = '#1b2735', '#56657a', '#e3e8ee'
FILL = {NAVY: '#f0f2f4', BLUE: '#ecf3fd', ORANGE: '#fcf1ec', GREEN: '#eaf6f1', PURPLE: '#f5effb'}


def canvas(W, H):
    fig = plt.figure(figsize=(W / 90, H / 90), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, c, title=None, sub=None, fill=True, ts=18, ss=15.5, tw='bold'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=10',
                                fc=FILL[c] if fill else 'white', ec=c, lw=2.6, zorder=2))
    ax.add_patch(Rectangle((x + 1, y + 3), 7, h - 6, color=c, zorder=3))
    cx = x + w / 2 + 4
    if title and sub:
        ax.text(cx, y + h * 0.36, title, fontsize=ts, fontweight=tw, color=INK, ha='center', va='center', zorder=4)
        ax.text(cx, y + h * 0.70, sub, fontsize=ss, color=GREY, ha='center', va='center', zorder=4)
    elif title:
        ax.text(cx, y + h / 2, title, fontsize=ts, fontweight=tw, color=INK, ha='center', va='center', zorder=4)


def line(ax, pts, c, arrow=True, dashed=False, lw=3):
    xs, ys = zip(*pts)
    ls = (0, (5, 3)) if dashed else '-'
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle='round', solid_joinstyle='round', zorder=1)
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate('', xy=(x1, y1), xytext=((x0 + x1) / 2, (y0 + y1) / 2), xycoords='data',
                    arrowprops=dict(arrowstyle='-|>,head_length=0.9,head_width=0.45', color=c, lw=lw,
                                    shrinkA=0, shrinkB=0), zorder=1)


def label(ax, x, y, s, c=INK, size=19, ha='left', weight='bold'):
    ax.text(x, y, s, fontsize=size, fontweight=weight, color=c, ha=ha, va='center')


def note(ax, x, y, s, c=GREY, size=15, ha='center', style='normal'):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va='center', style=style,
            bbox=dict(fc='white', ec='none', pad=1.5), zorder=3)
