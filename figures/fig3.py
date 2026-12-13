"""Figure 3: Xiaomi-CRG architecture (top) and block internals (bottom)."""
import ops
ops.SCALE = 1.12
from ops import *
W, H = 183, 147
fig, ax = canvas(W, H)
LWM = 1.05


def big(x, y, w, h, kind, title, sub=None, stack=0, ts=7.2, ss=6.0):
    e, f = K[kind]
    for k in range(stack, 0, -1):
        ax.add_patch(FancyBboxPatch((x + 0.9 * k, y - 0.9 * k), w, h, boxstyle='round,pad=0,rounding_size=1.0',
                                    fc=f, ec=e, lw=0.8, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0', fc=f, ec=e, lw=1.0, zorder=3))
    cy = y + h / 2
    if sub:
        ax.text(x + w / 2, cy - 2.0, title, fontsize=ts, fontweight='bold', color=INK, ha='center', va='center', zorder=4)
        ax.text(x + w / 2, cy + 2.4, sub, fontsize=ss, color='#3b4450', ha='center', va='center', zorder=4)
    else:
        ax.text(x + w / 2, cy, title, fontsize=ts, fontweight='bold', color=INK, ha='center', va='center', zorder=4)


def A(pts):
    arrow(ax, pts, lw=LWM)


def dim(x, y, t, size=6.4):
    ax.text(x, y, t, fontsize=size, color='#3b4450', style='italic', ha='center', va='center', zorder=6)


yA, hA = 5, 16; cA = yA + hA / 2
big(4, yA, 20, hA, 'io', 'Mixture', 'recipe')
big(30, yA, 20, hA, 'feat', 'Feature', 'map')
big(56, yA, 46, hA, 'frozen', 'Frozen base predictor', 'Xiaomi-TabLDM + empirical prior', stack=2)
merge(ax, 166, cA, '+', r=2.6, size=9)
big(171, yA, 10.5, hA, 'io', 'Output', 'MPa', ts=6.6)
A([(24, cA), (30, cA)]); dim(27, cA - 2.4, '8')
A([(50, cA), (56, cA)]); dim(53, cA - 2.4, '17')
A([(102, cA), (163.4, cA)]); dim(140, cA - 2.4, 'base prediction')
A([(168.6, cA), (171, cA)])
yB, hB = 35, 15; cB = yB + hB / 2
ax.add_patch(FancyBboxPatch((52, 29), 112.5, 30.5, boxstyle='round,pad=0,rounding_size=1.6', fc='#fafbfc', ec='#aab1bb',
                            lw=0.8, ls=(0, (3, 2)), zorder=0.5))
ax.text(54.5, 31.8, 'External residual adapter', fontsize=6.4, color='#3b4450', style='italic', va='center')
for x, k, t, s_ in [(56, 'feat', 'B1', 'Composition'), (84, 'ret', 'B2', 'Memory'), (112, 'fit', 'B3', 'Correction'),
                    (140, 'gate', 'B4', 'Gate')]:
    big(x, yB, 22, hB, k, t, s_, ts=7.4, ss=6.4)
A([(40, yA + hA), (40, cB), (56, cB)]); dim(47, cB - 2.4, '17')
A([(78, cB), (84, cB)]); dim(81, cB - 2.4, '28')
A([(106, cB), (112, cB)]); dim(109, cB - 2.4, '28+6')
A([(134, cB), (140, cB)]); dim(137, cB - 2.4, 'raw')
ax.plot([123], [cA], 'o', ms=2.4, color=INK, zorder=4)
A([(123, cA), (123, yB)]); dim(125, 27, '1')
A([(162, cB), (166, cB), (166, cA + 2.6)]); dim(169.5, 34, 'gated', 6.0)
A([(95, yB + hB), (95, 55.5), (151, 55.5), (151, yB + hB)])
ax.text(123, 55.5, 'nearest distance', fontsize=6.2, color='#3b4450', style='italic', ha='center', va='center', zorder=6,
        bbox=dict(fc='#fafbfc', ec='none', pad=0.8))

AX0 = ax
DY = 8
ax = fig.add_axes([0, 0, 1, 1], label='b'); ax.set_xlim(0, W); ax.set_ylim(H - DY, -DY); ax.axis('off')
# ---------------- (b) block internals, data flow from bottom to top
Y0, Y1 = 58, 122          # frame top / bottom
IN, OUT = 118.5, 61.5      # input label y, output label y
cols = [(3, 32), (39, 32), (75, 34), (113, 31), (148, 33)]
titles = [('Frozen base', None), ('B1  Composition encoder', None), ('B2  Residual memory', None),
          ('B3  Correction head', None), ('B4  Gate', None)]
for (x, w), (t, s) in zip(cols, titles):
    frame(ax, x, 62, w, 54, t, s)
# frame bottom at Y1-6 = 116 ; titles below
# --- base
io(ax, 19, 121, '17 features')
ax.plot([19, 19], [118.3, 113], color=INK, lw=0.8)
ax.plot([9, 26], [113, 113], color=INK, lw=0.8)
up(ax, 26, 113, 108)
op(ax, 26, 103, 15, 5, 'norm', 'Scaler')
up(ax, 26, 103, 98.5)
op(ax, 26, 80, 15, 18.5, 'frozen', 'Xiaomi-\nTabLDM\nfrozen\n1–8 members', stack=2, size=5.0)
up(ax, 26, 80, 76)
op(ax, 26, 71, 15, 5, 'norm', 'Rescale')
up(ax, 9, 113, 98.5)
op(ax, 9, 80, 9, 18.5, 'fit', 'Empirical prior', rot=90, size=5.2)
arrow(ax, [(9, 80), (9, 66), (16.9, 66)])
arrow(ax, [(26, 71), (26, 66), (21.1, 66)])
merge(ax, 19, 66, '+')
up(ax, 19, 64.1, 60.2)
io(ax, 19, 58.6, 'base prediction')
# --- B1
c = 55
io(ax, c, 121, '17 features')
ax.plot([c, c], [118.3, 112], color=INK, lw=0.8)
xs = [47.5, 54.5, 61.5, 68.5]
ax.plot([41.5, 68.5], [112, 112], color=INK, lw=0.8)
labels = ['log binder,\nlog w/b · 2', 'log SCM\nfractions · 3', 'SCM × w/b · 3', 'presence\nflags · 3']
for x, t in zip(xs, labels):
    up(ax, x, 112, 107)
    op(ax, x, 82, 6.2, 25, 'feat', t, rot=90, size=4.7)
    ax.plot([x, x], [82, 77], color=INK, lw=0.8)
ax.plot([47.5, 68.5], [77, 77], color=INK, lw=0.8)
arrow(ax, [(58, 77), (58, 70.9)])
arrow(ax, [(41.5, 112), (41.5, 69), (56.1, 69)])
merge(ax, 58, 69, '‖', size=6.2)
up(ax, 58, 67.1, 60.2)
io(ax, 58, 58.6, '28 descriptors')
# --- B2
c = 92
io(ax, c, 121, '28 descriptors')
up(ax, c, 118.3, 112)
op(ax, c, 107, 22, 5, 'norm', 'Standardize')
up(ax, c, 107, 103)
op(ax, c, 96, 30, 7, 'ret', 'Distance to training-group\ncentres (memory)', size=5.0)
ax.plot([c, c], [96, 93.5], color=INK, lw=0.8)
bx = [81, 92, 103]
ax.plot([81, 103], [93.5, 93.5], color=INK, lw=0.8)
for x, t in zip(bx, ['8 nearest\ngroups', '32 nearest\ngroups', 'nearest\ndistance']):
    up(ax, x, 93.5, 91)
    op(ax, x, 84.5, 10, 6.5, 'ret', t, size=4.7)
for x, t, k in zip(bx, ['weighted\nmean, SD', 'weighted\nmean, SD', 'raw and\nscaled'], ['fit', 'fit', 'ret']):
    up(ax, x, 84.5, 81)
    op(ax, x, 74.5, 10, 6.5, k, t, size=4.7)
    ax.plot([x, x], [74.5, 71.5], color=INK, lw=0.8)
ax.plot([81, 103], [71.5, 71.5], color=INK, lw=0.8)
merge(ax, c, 68.3, '‖', size=6.2)
arrow(ax, [(c, 71.5), (c, 70.2)])
up(ax, c, 66.4, 60.2)
io(ax, c, 58.6, '6 summaries')
# --- B3
c = 128.5
for x, t in [(119, '28'), (128.5, '1'), (138, '6')]:
    io(ax, x, 121, t)
arrow(ax, [(119, 118.3), (119, 112), (126.6, 112)])
up(ax, 128.5, 118.3, 113.9)
arrow(ax, [(138, 118.3), (138, 112), (130.4, 112)])
merge(ax, c, 112, '‖', size=6.2)
up(ax, c, 110.1, 106.5)
op(ax, c, 101.5, 22, 5, 'norm', 'Scaler')
up(ax, c, 101.5, 97.5)
op(ax, c, 79, 22, 18.5, 'fit', '', stack=3)
for cx_ in (122.5, 128.5, 134.5):
    tree(ax, cx_, 82, 1.3, 'green')
ax.text(c, 91.5, 'gradient boosting', fontsize=5.8, ha='center', va='center', zorder=5)
ax.text(c, 94.7, '200 trees · 7 leaves', fontsize=5.3, color=GREY, ha='center', va='center', zorder=5)
up(ax, c, 79, 75)
op(ax, c, 70, 22, 5, 'norm', 'Back to MPa')
up(ax, c, 70, 60.2)
io(ax, c, 58.6, 'raw correction')
# --- B4
c = 158
io(ax, 154, 121, 'raw correction', 5.6)
up(ax, c, 118.3, 112)
op(ax, c, 105.5, 14, 6.5, 'gate', 'clip at 3\nresidual SD', size=4.8)
up(ax, c, 105.5, 98.6)
merge(ax, c, 96.7, '×', size=7)
op(ax, 173, 93.2, 11, 7, 'gate', 'distance\ndamping', size=4.7)
arrow(ax, [(167.5, 96.7), (159.9, 96.7)])
io(ax, 173, 121, 'nearest distance', 5.6)
up(ax, 173, 118.3, 100.2)
up(ax, c, 94.8, 84.6)
merge(ax, c, 82.7, '×', size=7)
op(ax, 173, 77.5, 11, 10.5, 'gate', 'shrinkage\nweight\n(private\n20% split)', size=4.5)
arrow(ax, [(167.5, 82.7), (159.9, 82.7)])
up(ax, c, 80.8, 60.2)
io(ax, c, 58.6, 'gated correction')

ax = AX0
oplegend(ax, 8, 143.5, [('norm', 'scaling'), ('feat', 'fixed transform'), ('frozen', 'frozen network'),
                         ('ret', 'retrieval'), ('fit', 'fitted on training groups'), ('gate', 'gate')])
fig.savefig('Figure3.png', dpi=600, facecolor='white')
fig.savefig('Figure3.pdf', facecolor='white')
fig.savefig('Figure3.tif', dpi=600, facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
