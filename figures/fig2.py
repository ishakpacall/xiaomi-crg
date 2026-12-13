"""Figure 2: evaluation and calibration partitions and the four grouping designs."""
from style import *

W, H = 1600, 1590
fig, ax = canvas(W, H)
L, LW, R1, R2, RW = 80, 640, 878, 1222, 290

box(ax, 440, 30, 720, 105, NAVY, 'Dataset', 'n = 1,006  ·  g = 930')
box(ax, L, 205, LW, 105, BLUE, 'Development', 'n = 809  ·  g = 744')
box(ax, R1, 205, 634, 105, ORANGE, 'Holdout', 'n = 197  ·  g = 186')
ax.plot([800, 800], [135, 167], color=NAVY, lw=3)
line(ax, [(800, 167), (400, 167), (400, 203)], BLUE)
line(ax, [(800, 167), (1195, 167), (1195, 203)], ORANGE)

label(ax, L, 395, 'a  Point evaluation', BLUE)
label(ax, R1, 385, 'b  Uncertainty calibration', GREEN)
ax.plot([400, 400, 800, 800], [310, 355, 355, 430], color=BLUE, lw=3, zorder=1)
line(ax, [(400, 355), (400, 465)], BLUE)
line(ax, [(800, 430), (1023, 430), (1023, 465)], BLUE)
line(ax, [(800, 430), (1367, 430), (1367, 465)], BLUE)

# nested CV with fold grid
box(ax, L, 470, LW, 200, BLUE, fill=False)
for r in range(5):
    for c in range(5):
        ax.add_patch(Rectangle((135 + c * 48, 512 + r * 29), 42, 24, color=ORANGE if r == c else '#4f88e0', zorder=3))
ax.text(535, 545, 'Nested CV', fontsize=18, fontweight='bold', color=INK, ha='center', va='center')
ax.text(535, 598, '5 outer × 3 inner folds', fontsize=15.5, color=GREY, ha='center', va='center')
ax.text(535, 630, 'grouped by composition', fontsize=15.5, color=GREY, ha='center', va='center')

box(ax, R1, 470, RW, 140, GREEN, 'Proper training', '650 / 595')
box(ax, R2, 470, RW, 140, PURPLE, 'Calibration', '159 / 149')
line(ax, [(400, 672), (400, 738)], BLUE)
box(ax, L, 740, LW, 105, BLUE, 'Out-of-fold RMSE', '5 fitting seeds')
line(ax, [(1023, 612), (1023, 703)], GREEN)
line(ax, [(1367, 612), (1367, 703)], PURPLE)
box(ax, R1, 705, RW, 140, GREEN, 'Xiaomi-CRG', 'error scale · 5-model mean', ts=17, ss=14.5)
box(ax, R2, 705, RW, 140, PURPLE, 'Group quantiles', '90% · 95%')
line(ax, [(1170, 775), (1218, 775)], GREEN)
line(ax, [(400, 847), (400, 903)], BLUE)
box(ax, L, 905, LW, 105, BLUE, 'Refit on development', 'n = 809')
line(ax, [(1023, 847), (1023, 903)], GREEN)
line(ax, [(1367, 847), (1367, 903)], PURPLE)
box(ax, R1, 905, 634, 105, GREEN, 'Prediction intervals', '90% · 95%')
line(ax, [(400, 1012), (400, 1058)], BLUE)
line(ax, [(1195, 1012), (1195, 1058)], GREEN)
box(ax, L, 1060, LW, 75, ORANGE, 'RMSE · MAE · R² · A20')
box(ax, R1, 1060, 634, 75, ORANGE, 'Coverage · width')
line(ax, [(1514, 257), (1560, 257), (1560, 1097), (1516, 1097)], ORANGE, dashed=True)
line(ax, [(1560, 1097), (1560, 1162), (785, 1162), (785, 1097), (724, 1097)], ORANGE, dashed=True)

# grouping designs
ax.plot([L, 1512], [1200, 1200], color=RULE, lw=1.6)
label(ax, L, 1240, 'c  Grouping designs on all 1,006 records', NAVY)
names = [('Exact composition', 'g = 930'), ('Rounding tolerance', 'g = 837'),
         ('Batching tolerance', 'g = 825'), ('Compilation block', 'g = 166')]
cols = [BLUE, GREEN, PURPLE, ORANGE]
bw, gap = 330, 37.3
for i, ((t, s), c) in enumerate(zip(names, cols)):
    x = L + i * (bw + gap)
    box(ax, x, 1280, bw, 110, c, t, s, ts=17)
    line(ax, [(x + bw / 2, 1392), (x + bw / 2, 1440)], c)
box(ax, L, 1442, 1432, 80, NAVY, 'Nested CV · 5 outer × 3 inner folds · 5 seeds · identical folds for all models', ts=16.5)
ax.text(800, 1560, 'n / g = records / groups', fontsize=14.5, color=GREY, ha='center', va='center')
fig.savefig('Figure2.png', dpi=300, facecolor='white')
