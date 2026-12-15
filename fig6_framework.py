"""Figure 6: a framework for governing reviewers' criteria. Columns: aggregation rule. Rows: whether reviewers act as
screens with evidence of their own or defer to one another and share evidence. Each cell: structure, optimal response bias
for three reviewers (explained in the caption), the design implication, and related research."""
import math, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
fig = plt.figure(figsize=(7.5, 7.0)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 94); ax.axis('off')
X0, W, GAP, H = 16, 41, 1.5, 41; Y = {'top': 46, 'bot': 2}
cols = {'chain': X0, 'panel': X0 + W + GAP}
for c, t, sub in [('chain', 'Conjunctive chain', 'every reviewer must approve'), ('panel', 'Disjunctive panel', 'any one reviewer can approve')]:
    ax.text(cols[c] + W / 2, 93, t, ha='center', va='top', fontsize=10.5, weight='bold')
    ax.text(cols[c] + W / 2, 89.8, sub, ha='center', va='top', fontsize=8.5, style='italic')
ax.text(7.8, Y['top'] + H / 2 + 3, 'Screens\namong\nseveral', ha='center', va='center', fontsize=9, weight='bold')
ax.text(7.8, Y['top'] + H / 2 - 5, '(own evidence,\nset for the final\ndecision)', ha='center', va='center', fontsize=7.2, style='italic')
ax.text(7.8, Y['bot'] + H / 2 + 3, 'Reviewers\ndefer to\nothers', ha='center', va='center', fontsize=9, weight='bold')
ax.text(7.8, Y['bot'] + H / 2 - 5, '(final deciders,\nmomentum, or\nshared evidence)', ha='center', va='center', fontsize=7.2, style='italic')
def node(x, y, lab, r=2.0, fc='white', fs=6.5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec='k', lw=0.8, zorder=3)); ax.text(x, y, lab, ha='center', va='center', fontsize=fs, zorder=4)
def arr(p0, p1, r0=2.0, r1=2.0, **kw):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L
    ax.add_patch(FancyArrowPatch((p0[0] + ux * r0, p0[1] + uy * r0), (p1[0] - ux * r1, p1[1] - uy * r1), arrowstyle='-|>', mutation_scale=6.5,
                                 lw=0.8, shrinkA=0, shrinkB=0, zorder=2, **kw))
def infl(p0, p1, rad):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=6.5, lw=0.8, ls=(0, (2, 1.5)), color='0.35',
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=5, shrinkB=5, zorder=2))
def chain_icon(x, y, dep):
    xs = [x + 3, x + 10, x + 17, x + 24]; node(xs[0], y, 'Case', r=2.5, fc='0.88', fs=5.8)
    for i, xx in enumerate(xs[1:], 1): node(xx, y, f'R{i}')
    arr((xs[0], y), (xs[1], y), r0=2.5)
    for i in (1, 2): arr((xs[i], y), (xs[i + 1], y))
    arr((xs[3], y), (x + 30.5, y), r1=0); ax.text(x + 31.2, y, 'Act', va='center', fontsize=7.5, weight='bold')
    if dep: infl((xs[1], y), (xs[2], y), -0.9); infl((xs[2], y), (xs[3], y), -0.9)
def panel_icon(x, y, dep):
    node(x + 3, y, 'Case', r=2.5, fc='0.88', fs=5.8); ys = [y + 4.6, y, y - 4.6]
    for i, yy in enumerate(ys, 1): node(x + 15, yy, f'R{i}'); arr((x + 3, y), (x + 15, yy), r0=2.5); arr((x + 15, yy), (x + 27, y), r1=0)
    ax.text(x + 27.8, y, 'Act', va='center', fontsize=7.5, weight='bold')
    if dep: infl((x + 15, ys[0]), (x + 15, ys[1]), -1.2); infl((x + 15, ys[0]), (x + 15, ys[2]), -0.9)
def gauge(x, y, best, w=33):
    ax.plot([x, x + w], [y, y], color='k', lw=0.9)
    for t in (0, 0.5, 1): ax.plot([x + t * w] * 2, [y - 0.7, y + 0.7], color='k', lw=0.8)
    ax.text(x, y - 2.4, '0', ha='center', fontsize=6.5); ax.text(x + w, y - 2.4, '1', ha='center', fontsize=6.5)
    ax.text(x + 0.5 * w, y - 2.4, '.50', ha='center', fontsize=6.5)
    ax.add_patch(FancyArrowPatch((x + 0.5 * w, y + 1.6), (x + best * w, y + 1.6), arrowstyle='-|>', mutation_scale=7, lw=1.4, color='k'))
    ax.plot([x + best * w], [y], marker='o', ms=6, color='k', zorder=5)
    ax.text(x + best * w, y + 3.0, f'{best:.2f}'.lstrip('0'), ha='center', fontsize=7.5, weight='bold')
def cell(col, row, dep, best, implication, research, dashed=False):
    x, y = cols[col], Y[row]
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0,rounding_size=1.2', fc='white' if dashed else '0.965',
                                ec='k', lw=1.2 if dashed else 0.7, ls=(0, (4, 2)) if dashed else '-'))
    (chain_icon if col == 'chain' else panel_icon)(x + 3, y + H - 8, dep)
    gauge(x + 4, y + H - 21, best)
    ax.plot([x + 2, x + W - 2], [y + 14.2, y + 14.2], color='0.75', lw=0.5)
    ax.text(x + 2.2, y + 12.8, implication, fontsize=7.6, va='top', weight='bold', linespacing=1.3)
    ax.text(x + 2.2, y + 3.4, research, fontsize=7, va='top', style='italic', color='0.3', linespacing=1.25)
cell('chain', 'top', False, 0.75, 'Early stages can lean toward passing cases on.\nHold each stage to an audit-calibrated\noperating point, not an approval-rate quota.', 'Hiring pipelines, stage gates, voice')
cell('panel', 'top', False, 0.25, 'Each member should be strict. A shift\ntoward passing cases on adds mostly\nbad cases.', 'Polyarchies (criteria not yet examined)', dashed=True)
cell('chain', 'bot', True, 0.70, 'Discount accountability by later screening\nand seal earlier verdicts. Neither counters\nshared evidence.', 'Information cascades, diagnosis momentum')
cell('panel', 'bot', True, 0.43, 'Collect evaluations before discussion.\nThis curbs conformity. Only more varied\nevidence counters shared evidence.', 'Hidden profiles, groupthink')
from style import save
save(fig, 'figure6.jpg'); print('ok')
