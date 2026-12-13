"""Small schematic icons for the Figure 3 alternatives (mm units, y downwards)."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
from kit import *

DOS = [('cement', 1.0), ('water', 0.55), ('fine agg.', 2.2), ('coarse agg.', 2.6),
       ('fly ash', 0.35), ('silica fume', 0.12), ('slag', 0.3), ('superplast.', 0.04)]


def card(ax, x, y, w, h, c, title, sub=None, ts=7.4, badge=None):
    e, pf, bf, tc = PAL[c]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.4', fc='white', ec=e, lw=0.9, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y), w, 6.2, boxstyle='round,pad=0,rounding_size=1.4', fc=bf, ec=e, lw=0.9, zorder=1.1))
    ax.add_patch(Rectangle((x + 0.45, y + 3.5), w - 0.9, 2.6, fc=bf, ec='none', zorder=1.2))
    ax.plot([x, x + w], [y + 6.2, y + 6.2], color=e, lw=0.9, zorder=1.3)
    tx = x + w / 2
    if badge:
        ax.add_patch(Circle((x + 3.6, y + 3.1), 2.2, fc=tc, ec='none', zorder=2))
        ax.text(x + 3.6, y + 3.2, badge, fontsize=5.6, color='white', fontweight='bold', ha='center', va='center', zorder=3)
        tx = x + (w + 6.0) / 2
    ax.text(tx, y + 3.2, title, fontsize=ts, fontweight='bold', color=tc, ha='center', va='center', zorder=3)
    if sub:
        ax.text(x + w / 2, y + h - 2.6, sub, fontsize=5.7, color=GREY, ha='center', va='center', style='italic', zorder=3)


def tag(ax, x, y, text, c, size=5.4, ha='center'):
    e, _, bf, tc = PAL[c]
    ax.text(x, y, text, fontsize=size, color=tc, ha=ha, va='center', zorder=6,
            bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.6', fc=bf, ec=e, lw=0.5))


def recipe_bars(ax, x, y, w, h, c='orange', labels=True):
    e, _, bf, tc = PAL[c]
    n = len(DOS); rh = h / n
    mx = max(v for _, v in DOS)
    for i, (nm, v) in enumerate(DOS):
        yy = y + i * rh
        lw_ = (w * 0.48) * (0.15 + 0.85 * v / mx) if labels else w * (0.12 + 0.88 * v / mx)
        x0 = x + (w * 0.52 if labels else 0)
        ax.add_patch(Rectangle((x0, yy + rh * 0.18), lw_, rh * 0.64, fc=e, ec='none', alpha=0.85, zorder=3))
        if labels:
            ax.text(x0 - 0.8, yy + rh / 2, nm, fontsize=4.8, color=INK, ha='right', va='center', zorder=3)


def ctx_table(ax, x, y, w, h, c='grey', rows=6, cols=5):
    e, _, bf, tc = PAL[c]
    rh, cw = h / rows, w / cols
    for i in range(rows):
        for j in range(cols):
            last = i == rows - 1
            fc = '#ffffff' if not last else PAL['purple'][2]
            if j == cols - 1:
                fc = PAL['green'][2] if not last else '#ffffff'
            ax.add_patch(Rectangle((x + j * cw, y + i * rh), cw, rh, fc=fc, ec=e, lw=0.35, zorder=3))
    ax.text(x + (cols - 0.5) * cw, y + (rows - 0.5) * rh, '?', fontsize=5.5, ha='center', va='center', color=PAL['purple'][3],
            fontweight='bold', zorder=4)


def axes_frame(ax, x, y, w, h, c=GREY):
    ax.plot([x, x, x + w], [y, y + h, y + h], color=c, lw=0.5, zorder=3)


def curve(ax, x, y, w, h, kind='decay', c='navy', xl=None, yl=None):
    axes_frame(ax, x, y, w, h)
    t = np.linspace(0, 1, 60)
    if kind == 'decay':
        v = 0.15 + 0.8 * np.exp(-1.8 * t)
    elif kind == 'gate':
        v = np.where(t < 0.4, 0.9, 0.9 * np.exp(-4 * (t - 0.4)))
    else:
        v = t
    ax.plot(x + t * w, y + h - v * h * 0.95, color=PAL[c][3], lw=0.9, zorder=4)
    if xl: ax.text(x + w, y + h + 1.6, xl, fontsize=4.6, color=GREY, ha='right', va='center', zorder=4)
    if yl: ax.text(x - 0.7, y, yl, fontsize=4.6, color=GREY, ha='right', va='top', rotation=90, zorder=4)


def knn(ax, x, y, w, h, c='green', seed=3, k=8):
    e, _, bf, tc = PAL[c]
    rng = np.random.default_rng(seed)
    P = rng.uniform(0.06, 0.94, (34, 2))
    q = np.array([0.52, 0.48])
    d = np.linalg.norm(P - q, axis=1); idx = np.argsort(d)[:k]
    r = d[idx].max() + 0.03
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec=e, lw=0.4, zorder=2.9))
    from matplotlib.patches import Ellipse
    ax.add_patch(Ellipse((x + q[0] * w, y + q[1] * h), 2 * r * w, 2 * r * h, fc=bf, ec=e, lw=0.5, ls=(0, (2, 1.5)), zorder=3))
    for i, p in enumerate(P):
        near = i in idx
        ax.add_patch(Circle((x + p[0] * w, y + p[1] * h), 0.55 if near else 0.45, fc=tc if near else '#b9bec5', ec='none', zorder=4))
        if near:
            ax.plot([x + q[0] * w, x + p[0] * w], [y + q[1] * h, y + p[1] * h], color=e, lw=0.35, zorder=3.5)
    star(ax, x + q[0] * w, y + q[1] * h, 1.2, PAL['purple'][3])


def star(ax, cx, cy, r, col):
    a = np.linspace(-np.pi / 2, 1.5 * np.pi, 11)[:-1]
    rr = np.where(np.arange(10) % 2 == 0, r, r * 0.45)
    ax.add_patch(Polygon(np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a)], fc=col, ec='white', lw=0.3, zorder=5))


def tree(ax, cx, y, s, c='blue'):
    e, _, bf, tc = PAL[c]
    pts = [(cx, y), (cx - s, y + s), (cx + s, y + s), (cx - 1.5 * s, y + 2 * s), (cx - 0.5 * s, y + 2 * s),
           (cx + 0.5 * s, y + 2 * s), (cx + 1.5 * s, y + 2 * s)]
    for a, b in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=e, lw=0.45, zorder=3)
    for i, p in enumerate(pts):
        ax.add_patch(Circle(p, 0.42 if i < 3 else 0.5, fc=tc if i >= 3 else 'white', ec=e, lw=0.4, zorder=4))


def vector(ax, x, y, w, h, segs, vertical=True, fs=4.9):
    """segs: list of (n, colour key, label); stacked feature vector."""
    tot = sum(n for n, _, _ in segs); pos = 0
    for n, c, lbl in segs:
        e, _, bf, tc = PAL[c]
        if vertical:
            hh = h * n / tot
            ax.add_patch(Rectangle((x, y + pos), w, hh, fc=bf, ec=e, lw=0.45, zorder=3))
            if lbl:
                ax.text(x + w + 1.0, y + pos + hh / 2, lbl, fontsize=fs, color=INK, ha='left', va='center', zorder=4)
            pos += hh
        else:
            ww = w * n / tot
            ax.add_patch(Rectangle((x + pos, y), ww, h, fc=bf, ec=e, lw=0.45, zorder=3))
            if lbl:
                ax.text(x + pos + ww / 2, y + h / 2, lbl, fontsize=fs, color=INK, ha='center', va='center', zorder=4)
            pos += ww


def folds(ax, x, y, w, h, k, hold=None, c='blue', labels=None):
    e, _, bf, tc = PAL[c]
    for i in range(k):
        fc = tc if hold == i else bf
        ax.add_patch(Rectangle((x + i * w / k, y), w / k, h, fc=fc, ec='white', lw=0.6, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fc='none', ec=e, lw=0.5, zorder=3.5))


def sub(ax, x, y, w, h, c, text, size=5.6, fc=None, bold=False):
    e, _, bf, tc = PAL[c]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.7', fc=fc or bf, ec=e, lw=0.55, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, fontsize=size, color=INK, ha='center', va='center', zorder=4,
            fontweight='bold' if bold else 'normal', linespacing=1.15)


def legend(ax, x, y, items, gap=5):
    for c, t in items:
        e, _, bf, tc = PAL[c]
        ax.add_patch(Rectangle((x, y - 1.3), 2.6, 2.6, fc=bf, ec=e, lw=0.6, zorder=3))
        ax.text(x + 3.6, y, t, fontsize=5.6, va='center', color=INK)
        x += 3.6 + len(t) * 1.05 + gap
