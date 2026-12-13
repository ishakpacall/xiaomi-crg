"""Figure 4: the four model families compared in the study."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
W, H = 1600, 1440
fig = plt.figure(figsize=(W / 90, H / 90), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')

NAVY, BLUE, ORANGE, GREEN, PURPLE = '#2c3e5a', '#0b5ed7', '#d24b0e', '#0b8a64', '#8a3fc2'
INK, GREY, RULE = '#1b2735', '#56657a', '#e3e8ee'


def box(x, y, w, h, c, fill='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=10', fc=fill, ec=c, lw=2.6, zorder=2))
    ax.add_patch(Rectangle((x + 1, y + 3), 7, h - 6, color=c, zorder=3))


def line(pts, c, arrow=True):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=c, lw=3, solid_capstyle='round', solid_joinstyle='round', zorder=1)
    if arrow:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0 + (y1 - y0) * 0.5 if x0 == x1 else y0),
                    xycoords='data', arrowprops=dict(arrowstyle='-|>,head_length=0.9,head_width=0.45', color=c, lw=3,
                                                     shrinkA=0, shrinkB=0), zorder=1)


def head(x, y, w, title, badge, c):
    ax.text(x + 25, y + 40, title, fontsize=19, fontweight='bold', color=INK, va='center')
    ax.text(x + w - 25, y + 40, badge, fontsize=13.5, fontweight='bold', color=c, va='center', ha='right')
    ax.plot([x + 25, x + w - 25], [y + 78, y + 78], color=RULE, lw=1.6, zorder=3)


# top boxes
box(500, 45, 540, 107, NAVY, '#f0f2f4')
ax.text(770, 80, 'Concrete dataset', fontsize=18, fontweight='bold', color=INK, ha='center', va='center')
ax.text(770, 121, '1,006 records · 8 inputs', fontsize=15.5, color=GREY, ha='center', va='center')
box(57, 207, 675, 107, BLUE, '#ecf3fd')
ax.text(394, 241, 'Development', fontsize=18, fontweight='bold', color=INK, ha='center', va='center')
ax.text(394, 282, '809 records · 744 groups', fontsize=15.5, color=GREY, ha='center', va='center')
box(809, 207, 675, 107, ORANGE, '#fcf1ec')
ax.text(1146, 241, 'Holdout', fontsize=18, fontweight='bold', color=INK, ha='center', va='center')
ax.text(1146, 282, '197 records · 186 groups', fontsize=15.5, color=GREY, ha='center', va='center')
ax.plot([770, 770], [152, 179], color=NAVY, lw=3, zorder=1)
line([(770, 179), (394, 179), (394, 205)], BLUE)
line([(770, 179), (1146, 179), (1146, 205)], ORANGE)

# development trunk
ax.plot([394, 394, 770, 770], [314, 353, 353, 804], color=BLUE, lw=3, zorder=1)
line([(770, 387), (401, 387), (401, 418)], BLUE)
line([(770, 387), (1153, 387), (1153, 418)], PURPLE)
line([(770, 804), (401, 804), (401, 835)], GREEN)
line([(770, 804), (1153, 804), (1153, 835)], ORANGE)

# classical ML
box(63, 421, 677, 349, BLUE); head(63, 421, 677, 'Classical ML', '10 · RESULTS', BLUE)
left = ['Ridge', 'ElasticNet', 'SVR', 'Random Forest', 'Extra Trees']
right = ['Gradient Boosting', 'HistGradientBoosting', 'XGBoost', 'CatBoost', 'LightGBM']
for i, (a, b) in enumerate(zip(left, right)):
    ax.text(93, 531 + i * 47, a, fontsize=15.5, color=INK, va='center')
    ax.text(404, 531 + i * 47, b, fontsize=15.5, color=INK, va='center')
# tabular DL
box(815, 421, 677, 349, PURPLE); head(815, 421, 677, 'Tabular DL', '5 · RESULTS', PURPLE)
for i, n in enumerate(['MLP', 'ResNet', 'FTTransformer', 'DCNv2', 'AutoInt']):
    ax.text(1153, 531 + i * 47, n, fontsize=16, color=INK, va='center', ha='center')

# SCM references
box(63, 838, 677, 349, GREEN); head(63, 838, 677, 'SCM references', '12 · RESULTS', GREEN)
for i, (k, v) in enumerate([('Priors', 'Linear · Effective · Spline'), ('Hybrids', 'FusionPRX · SplineFusion'),
                            ('', 'SplineMLP · GuidedPLE'), ('Foundation', 'TabSwift · TabICLv2 · EXAONE'),
                            ('', 'Xiaomi · Mitra-v2')]):
    ax.text(93, 948 + i * 47, k, fontsize=15, fontweight='bold', color=GREEN, va='center')
    ax.text(254, 948 + i * 47, v, fontsize=15, color=INK, va='center')
# Xiaomi variants
box(815, 838, 677, 349, ORANGE); head(815, 838, 677, 'Xiaomi variants', '12 · RESULTS', ORANGE)
lv = ['Raw8', 'Derived17', 'LinearSCM', 'SplineSCM', 'RidgeAdapter', 'B1 Composition']
rv = ['B1+B2 Retrieval', 'No B4 Gate', None, 'No B1 Composition', 'No B2 Retrieval', 'No B3 Nonlinear']
for i, (a, b) in enumerate(zip(lv, rv)):
    yy = 940 + i * 40.2
    ax.text(845, yy, a, fontsize=15, color=INK, va='center')
    if b:
        ax.text(1161, yy, b, fontsize=15, color=INK, va='center')
    else:
        ax.add_patch(FancyBboxPatch((1151, yy - 17), 306, 34, boxstyle='round,pad=0,rounding_size=4', fc=ORANGE, ec=ORANGE,
                                    zorder=3))
        ax.text(1304, yy, 'Xiaomi-CRG · Proposed', fontsize=13.5, fontweight='bold', color='white', ha='center',
                va='center', zorder=4)

# evaluation
box(319, 1248, 903, 92, NAVY, '#f0f2f4')
ax.text(770, 1277, 'Grouped evaluation', fontsize=18, fontweight='bold', color=INK, ha='center', va='center')
ax.text(770, 1313, '5 outer / 3 inner · 5 seeds · RMSE / MAE / R² / A20', fontsize=15.5, color=GREY, ha='center',
        va='center')
line([(401, 1191), (401, 1240)], GREEN)
line([(1153, 1191), (1153, 1240)], ORANGE)
line([(63, 596), (38, 596), (38, 1294), (309, 1294)], BLUE)
line([(1492, 596), (1522, 596), (1522, 1294), (1232, 1294)], PURPLE)
line([(1484, 260), (1558, 260), (1558, 1380), (770, 1380), (770, 1350)], ORANGE)
ax.text(770, 1405, 'All four families share the outer folds, grouped inner tuning folds, fitting seeds and holdout'
        '', fontsize=13.5, color=GREY, ha='center', va='center')
fig.savefig('Figure4.png', dpi=300, facecolor='white')
