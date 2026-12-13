"""Figures 5 and 6. Figure 5 uses the values of Tables 7, 8 and 10; Figure 6 reads the noise metrics and uses Tables 12 and 14."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
_TG = '/usr/share/texmf/fonts/opentype/public/tex-gyre/'
for f in ['texgyretermes-regular', 'texgyretermes-bold', 'texgyretermes-italic', 'texgyretermes-bolditalic']:
    try:
        fm.fontManager.addfont(_TG + f + '.otf')  # TeX Gyre Termes (Times-like); falls back to other serif fonts
    except (FileNotFoundError, OSError):
        pass
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'Times New Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 8.5,
                     'axes.linewidth': 0.7, 'axes.edgecolor': '#4a525c', 'axes.labelcolor': '#1e252d',
                     'xtick.color': '#2b333c', 'ytick.color': '#2b333c', 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'legend.frameon': False})
MM = 1 / 25.4
OURS = '#c0262d'; OURS_F = '#fbe3e4'
C = {'fm': '#2f5d9a', 'conv': '#5b8c5a', 'nn': '#8a63a8', 'prior': '#8c939c'}
GRID = '#e4e8ed'


def style(ax):
    ax.grid(axis='x', color=GRID, lw=0.6, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


# ------------------------------------------------------------------ Figure 5
rows = [('Xiaomi-CRG (proposed)', 4.795, 0.042, 4.315, 'ours'), ('Xiaomi + spline prior', 5.157, 0.010, 4.281, 'fm'),
        ('EXAONE', 5.248, 0.008, 4.334, 'fm'), ('TabICLv2', 5.474, 0.009, 4.357, 'fm'), ('Mitra-v2', 5.554, 0.0, 4.387, 'fm'),
        ('FusionPRX', 6.066, 0.038, 4.842, 'fm'), ('TabSwift', 6.102, 0.030, 4.789, 'fm'),
        ('SplineFusion', 6.236, 0.023, 4.724, 'fm'), ('XGBoost (Eng17)', 6.246, 0.051, 5.012, 'conv'),
        ('LightGBM (Eng17)', 6.404, 0.0, 5.188, 'conv'), ('CatBoost (Eng17)', 6.447, 0.027, 5.001, 'conv'),
        ('Extra trees (Eng17)', 7.020, 0.012, 4.873, 'conv'), ('GuidedPLE', 7.173, 0.213, 6.200, 'fm'),
        ('AutoInt (Eng17)', 7.346, 0.081, 5.771, 'nn'), ('SplineMLP', 8.038, 0.323, 5.974, 'fm'),
        ('Linear prior', 11.969, 0.0, 10.934, 'prior'), ('Effective-binder prior', 11.979, 0.0, 10.760, 'prior'),
        ('Spline prior', 12.272, 0.0, 10.975, 'prior')]
contr = [('LinearSCM (primary)', -0.101, -0.162, -0.042, -0.011, -0.126, 0.093), ('Raw8', -0.229, -0.406, -0.020, -0.201, -0.494, 0.068),
         ('Derived17', -0.173, -0.371, 0.071, -0.389, -0.721, -0.066), ('SplineSCM', -0.362, -0.585, -0.127, 0.034, -0.373, 0.556),
         ('RidgeAdapter', -0.172, -0.244, -0.101, -0.249, -0.402, -0.091), ('B1 Composition', -0.356, -0.536, -0.212, -0.184, -0.386, 0.025),
         ('B1 B2 Retrieval', -0.114, -0.303, 0.057, -0.039, -0.330, 0.268), ('No B4 Gate', -0.110, -0.273, 0.071, -0.290, -0.640, 0.041),
         ('No B1 Composition', -0.023, -0.073, 0.024, -0.045, -0.112, 0.019), ('No B2 Retrieval', -0.104, -0.178, -0.031, -0.026, -0.143, 0.072),
         ('No B3 Nonlinear', -0.014, -0.058, 0.028, 0.025, -0.062, 0.119)]

fig = plt.figure(figsize=(183 * MM, 118 * MM))
axL = fig.add_axes([0.185, 0.26, 0.34, 0.68]); axR = fig.add_axes([0.715, 0.26, 0.27, 0.68])
style(axL)
n = len(rows)
for i, (nm, dv, sd, ho, fam) in enumerate(rows):
    y = i
    ours = fam == 'ours'
    col = OURS if ours else C[fam]
    if ours:
        axL.axhspan(y - 0.5, y + 0.5, color=OURS_F, zorder=0.5, lw=0)
    axL.plot([ho, dv], [y, y], color=col if ours else '#c3cad3', lw=1.6 if ours else 1.0, zorder=1)
    if sd > 0:
        axL.errorbar(dv, y, xerr=sd, fmt='none', ecolor=col, elinewidth=0.8, capsize=1.6, zorder=2)
    axL.scatter(dv, y, s=70 if ours else 26, marker='*' if ours else 'o', color=col, edgecolor='white' if not ours else OURS,
                linewidth=0.5, zorder=4)
    axL.scatter(ho, y, s=40 if ours else 24, marker='D', facecolor='white', edgecolor=col, linewidth=1.3 if ours else 0.9,
                zorder=4)
    if ours:
        axL.text(dv + 0.25, y + 0.05, f'{dv:.3f}', color=OURS, fontsize=7.6, fontweight='bold', va='center')
axL.set_yticks(range(n)); axL.set_yticklabels([r[0] for r in rows], fontsize=7.8)
for t, r in zip(axL.get_yticklabels(), rows):
    if r[4] == 'ours':
        t.set_fontweight('bold'); t.set_color(OURS)
    else:
        t.set_color(C[r[4]] if r[4] != 'fm' else '#1e252d')
axL.set_ylim(n - 0.4, -0.6); axL.set_xlim(3.8, 12.8)
axL.set_xlabel('RMSE (MPa)')
axL.set_title('Development and holdout errors', fontsize=9.5, fontweight='bold', loc='left', pad=5)
h = [Line2D([], [], marker='*', ls='', color=OURS, ms=9, label='Xiaomi-CRG, development OOF'),
     Line2D([], [], marker='D', ls='', mfc='white', mec=OURS, ms=5, label='Xiaomi-CRG, holdout'),
     Line2D([], [], marker='o', ls='', color='#4a525c', ms=4.5, label='development OOF'),
     Line2D([], [], marker='D', ls='', mfc='white', mec='#4a525c', ms=4.5, label='holdout'),
     Patch(fc=C['fm'], label='foundation / SCM configurations'), Patch(fc=C['conv'], label='best conventional'),
     Patch(fc=C['nn'], label='best neural network'), Patch(fc=C['prior'], label='prior only')]
fig.legend(handles=h, loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=2, fontsize=6.9, handlelength=1.2,
           columnspacing=1.0, handletextpad=0.4)

style(axR)
m = len(contr)
axR.axvline(0, color='#30363d', lw=0.8, ls=(0, (3, 2)), zorder=1)
for i, (nm, d, dl, dh, hd, hl, hh) in enumerate(contr):
    if i == 0:
        axR.axhspan(i - 0.5, i + 0.5, color=OURS_F, zorder=0.5, lw=0)
    for off, v, lo, hi, mk in [(-0.17, d, dl, dh, 'o'), (0.17, hd, hl, hh, 'D')]:
        sig = hi < 0
        col = OURS if sig else '#8c939c'
        axR.plot([lo, hi], [i + off, i + off], color=col, lw=1.4 if sig else 1.0, solid_capstyle='butt', zorder=2)
        axR.scatter(v, i + off, s=24 if mk == 'o' else 20, marker=mk, color=col if mk == 'o' else 'white', edgecolor=col,
                    linewidth=1.0, zorder=3)
axR.set_yticks(range(m)); axR.set_yticklabels([c[0] for c in contr], fontsize=7.8)
axR.get_yticklabels()[0].set_fontweight('bold'); axR.get_yticklabels()[0].set_color(OURS)
axR.set_ylim(m - 0.4, -0.6); axR.set_xlim(-0.8, 0.62)
axR.set_xlabel('RMSE of Full minus reference (MPa)\nnegative values favour Xiaomi-CRG')
axR.set_title('Paired contrasts of Xiaomi-CRG', fontsize=9.5, fontweight='bold', loc='left', pad=5)
h2 = [Line2D([], [], marker='o', ls='-', color='#4a525c', ms=4, lw=1, label='development'),
      Line2D([], [], marker='D', ls='-', mfc='white', mec='#4a525c', color='#4a525c', ms=4, lw=1, label='holdout'),
      Line2D([], [], ls='-', color=OURS, lw=1.6, label='interval below zero')]
fig.legend(handles=h2, loc='lower left', bbox_to_anchor=(0.62, 0.0), ncol=1, fontsize=6.9, handlelength=1.6,
           columnspacing=1.0, handletextpad=0.4)
fig.savefig('Figure5.png', dpi=600, facecolor='white')

# ------------------------------------------------------------------ Figure 6
d = pd.read_csv(ROOT / 'outputs/xiaomi_crg_v1/robustness/measurement_noise_metrics.csv')
g = d.groupby(['variant', 'multiplicative_input_noise_sd'])[['rmse', 'mean_abs_prediction_shift_mpa']].agg(['mean', 'std'])
VAR = [('Raw8', 'Raw8', '#2f5d9a', 'o'), ('LinearSCM', 'LinearSCM', '#3b8b74', 's'),
       ('No_B4_Gate', 'No B4 Gate', '#8a63a8', '^'), ('Full', 'Xiaomi-CRG (Full)', OURS, '*')]
fig = plt.figure(figsize=(183 * MM, 128 * MM))
axs = [fig.add_axes(r) for r in ([0.075, 0.58, 0.40, 0.36], [0.58, 0.58, 0.40, 0.36],
                                 [0.075, 0.09, 0.40, 0.36], [0.58, 0.09, 0.40, 0.36])]
for ax in axs:
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
x = np.array([1, 3, 5])
for k, (metric, ttl, yl) in enumerate([('rmse', 'Dosage perturbations', 'RMSE (MPa)'),
                                        ('mean_abs_prediction_shift_mpa', 'Prediction sensitivity', 'Mean absolute shift (MPa)')]):
    ax = axs[k]
    for v, lbl, col, mk in VAR:
        mu = g.loc[v][(metric, 'mean')].values; sd = g.loc[v][(metric, 'std')].values
        ours = v == 'Full'
        ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.14 if ours else 0.0, lw=0, zorder=1)
        ax.plot(x, mu, color=col, lw=2.0 if ours else 1.0, marker=mk, ms=9 if ours else 4.5,
                mfc=col, mec='white' if not ours else col, mew=0.5, label=lbl, zorder=4 if ours else 3)
    ax.set_xticks(x); ax.set_xticklabels(['1', '3', '5']); ax.set_xlabel('Multiplicative noise scale (%)')
    ax.set_ylabel(yl); ax.set_title(ttl, fontsize=9.5, fontweight='bold', loc='left', pad=5)
    if k == 0:
        ax.legend(fontsize=7.2, loc='upper left', handlelength=2.0)
ax = axs[2]
reg = ['High SCM/B', 'High water/B']
vals = {'Raw8': [8.068, 11.500], 'LinearSCM': [8.523, 10.731], 'Full': [8.508, 10.776]}
cols = {'Raw8': '#2f5d9a', 'LinearSCM': '#3b8b74', 'Full': OURS}
w = 0.25
plt.rcParams['hatch.color'] = OURS
for j, (v, lbl) in enumerate([('Raw8', 'Raw8'), ('LinearSCM', 'LinearSCM'), ('Full', 'Xiaomi-CRG (Full)')]):
    xs = np.arange(2) + (j - 1) * w
    ours = v == 'Full'
    ax.bar(xs, vals[v], w * 0.92, color=cols[v] if not ours else OURS_F, edgecolor=cols[v], lw=1.2 if ours else 0.6,
           hatch='////' if ours else None, label=lbl, zorder=3)
    for xx, yy in zip(xs, vals[v]):
        ax.text(xx, yy + 0.18, f'{yy:.2f}', ha='center', va='bottom', fontsize=6.6,
                color=OURS if ours else '#2b333c', fontweight='bold' if ours else 'normal')
ax.set_xticks(range(2)); ax.set_xticklabels(reg); ax.set_ylim(0, 14.6); ax.set_ylabel('RMSE (MPa)')
ax.grid(axis='x', visible=False)
ax.set_title('Internal regime holdouts', fontsize=9.5, fontweight='bold', loc='left', pad=5)
ax.legend(fontsize=7.2, loc='upper left', ncol=3, handlelength=1.4, columnspacing=1.0)
ax = axs[3]
cov = {'All groups': ([0.909, 0.952], [0.858, 0.910], [0.946, 0.978], OURS, '*', 0.0),
       'Within domain': ([0.915, 0.955], [0.864, 0.913], [0.952, 0.980], '#3b8b74', 's', -0.35),
       'Outside domain (9 groups)': ([0.778, 0.889], [0.400, 0.518], [0.972, 0.997], '#8c939c', 'D', 0.35)}
ax.plot([88, 97], [88, 97], color='#30363d', lw=0.8, ls=(0, (3, 2)), zorder=1, label='nominal')
for lbl, (v, lo, hi, col, mk, off) in cov.items():
    xs = np.array([90, 95]) + off
    v = np.array(v) * 100; lo = np.array(lo) * 100; hi = np.array(hi) * 100
    ours = mk == '*'
    ax.errorbar(xs, v, yerr=[v - lo, hi - v], fmt='none', ecolor=col, elinewidth=1.2 if ours else 0.8, capsize=2, zorder=2)
    ax.plot(xs, v, color=col, lw=1.8 if ours else 0.9, marker=mk, ms=10 if ours else 5, mfc=col if mk != 'D' else 'white',
            mec=col, label=lbl, zorder=4 if ours else 3)
ax.set_xlim(88, 97); ax.set_ylim(38, 101); ax.set_xticks([90, 95])
ax.set_xlabel('Nominal coverage (%)'); ax.set_ylabel('Observed group coverage (%)')
ax.set_title('Group conformal coverage of Xiaomi-CRG', fontsize=9.5, fontweight='bold', loc='left', pad=5)
ax.legend(fontsize=7.2, loc='lower right', handlelength=2.0)
fig.savefig('Figure6.png', dpi=600, facecolor='white')
