"""Figure 2: how evaluations combine. (a) aggregation rules for three evaluators, with survival probabilities;
(b) a chain as a sequence of separate evaluations; (c) momentum: each approval raises the next evaluator's openness;
(d) momentum among members who deliberate at the same time."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
A, Z = 2.5, 0.632 * 2.5
def path(v, z0, seed, dt=0.02):
    r = np.random.default_rng(seed); x = [z0]; t = [0.0]
    while 0 < x[-1] < A:
        x.append(x[-1] + v * dt + np.sqrt(dt) * r.standard_normal()); t.append(t[-1] + dt)
    x[-1] = min(max(x[-1], 0), A); return np.array(t), np.array(x)
def find(v, z0, want_up, tmin, tmax, start=0, lo=0.0, hi=1.0):
    for sd in range(start, 50000):
        t, x = path(v, z0, sd)
        if (x[-1] >= A) == want_up and tmin < t[-1] < tmax and x[:-1].min() > lo * A and x[:-1].max() < hi * A: return t, x
fig = plt.figure(figsize=(7.5, 9.0))
W = fig.add_axes([0, 0, 1, 1]); W.set_xlim(0, 100); W.set_ylim(-8, 125); W.axis('off')
def node(x, y, lab, r=2.2, fc='white', fs=7):
    W.add_patch(Circle((x, y), r, fc=fc, ec='k', lw=0.9, zorder=3)); W.text(x, y, lab, ha='center', va='center', fontsize=fs, zorder=4)
def arr(p0, p1, r0=2.2, r1=2.2, ls='-', col='k', rad=0.0, lw=0.8):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]; L = np.hypot(dx, dy); ux, uy = dx / L, dy / L
    W.add_patch(FancyArrowPatch((p0[0] + ux * r0, p0[1] + uy * r0), (p1[0] - ux * r1, p1[1] - uy * r1), arrowstyle='-|>',
                                mutation_scale=7, lw=lw, ls=ls, color=col, shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}', zorder=2))
def fan(x, y, k_label):
    node(x, y, 'Case', r=2.8, fc='0.88', fs=6.5)
    for yy, lab in zip([y + 4.8, y, y - 4.8], ['E1', 'E2', 'E3']):
        node(x + 13, yy, lab); arr((x, y), (x + 13, yy), r0=2.8); arr((x + 13, yy), (x + 25, y), r1=0)
    W.text(x + 26, y, 'Act', va='center', fontsize=8, weight='bold')
# ---------- (a) aggregation rules
W.text(2, 122, '(a) Aggregation rules for three evaluators', fontsize=9.5)
rows = [('Disjunctive panel', 'any one can approve', '$P(\\mathrm{act}) = 1 - (1 - p)^3$'),
        ('Majority committee', 'at least two must approve', '$P(\\mathrm{act}) = p^3 + 3p^2(1 - p)$'),
        ('Conjunctive chain', 'all three must approve', '$P(\\mathrm{act}) = p^3$')]
for i, (name, sub, eq) in enumerate(rows):
    y = 110 - i * 15
    W.text(3, y + 2.5, name, fontsize=8.5, weight='bold'); W.text(3, y - 1, sub, fontsize=7.5, style='italic')
    if i < 2: fan(25, y, None)
    else:
        xs = [25, 35, 43, 51]; node(xs[0], y, 'Case', r=2.8, fc='0.88', fs=6.5)
        for x, lab in zip(xs[1:], ['E1', 'E2', 'E3']): node(x, y, lab)
        arr((xs[0], y), (xs[1], y), r0=2.8); arr((xs[1], y), (xs[2], y)); arr((xs[2], y), (xs[3], y)); arr((xs[3], y), (58, y), r1=0)
        W.text(59, y, 'Act', va='center', fontsize=8, weight='bold')
    W.text(66, y, eq, fontsize=8, va='center')
W.text(66, 118.5, '$p$ = probability that each evaluator approves\n($g$ for a good case, $b$ for a bad one)', fontsize=7, color='0.3', va='center')
# ---------- (b) chain of separate evaluations ; (c) momentum
def ddm_row(y0, title, starts, traces, note):
    W.text(2, y0 + 17, title, fontsize=9.5)
    node(4, y0 + 6, 'Case', r=2.8, fc='0.88', fs=6.5)
    boxes = [14, 40, 66]; BW, BH = 20, 12
    arr((4, y0 + 6), (boxes[0], y0 + 6), r0=2.8, r1=0)
    for i, x0 in enumerate(boxes):
        W.plot([x0, x0 + BW], [y0 + BH, y0 + BH], color='k', lw=1.0); W.plot([x0, x0 + BW], [y0, y0], color='k', lw=1.0)
        W.text(x0 + BW / 2, y0 + BH + 1.4, f'E{i + 1}', ha='center', fontsize=8, weight='bold')
        W.plot([x0], [y0 + starts[i] * BH], 'ko', ms=3.5, zorder=5)
        for (t, x), col, ls in traces[i]:
            W.plot(x0 + t / 2.7 * BW, y0 + x / A * BH, color=col, ls=ls, lw=0.85)
        if i < 2: arr((x0 + BW + 1, y0 + 6), (boxes[i + 1] - 1, y0 + 6), r0=0, r1=0)
    arr((66 + BW + 1, y0 + 6), (92, y0 + 6), r0=0, r1=0); W.text(92.5, y0 + 6, 'Act', va='center', fontsize=8, weight='bold')
    W.text(2, y0 - 3.5, note, fontsize=7.3, style='italic', color='0.25')
    return boxes
g = [find(0.75, Z, True, 1.2, 2.4, s0, lo=0.35) for s0 in (3, 120, 400)]
bad_up = find(-0.75, Z, True, 0.8, 2.5, 7); bad_dn = find(-0.75, Z, False, 1.2, 2.4, 300, hi=0.8)
ddm_row(52, '(b) A chain, in which each evaluator carries out a separate evaluation from the same starting point',
        [0.632] * 3, [[(g[0], 'k', '-'), (bad_up, '0.5', '--')], [(g[1], 'k', '-'), (bad_dn, '0.5', '--')], [(g[2], 'k', '-')]],
        'Independent evaluators. The bad case (dashed) passes E1 but is dropped by E2, whose evaluation starts afresh.')
# ---------- (c) momentum through three channels (second evaluator, after observing an approval)
W.text(2, 43, '(c) How observing an earlier approval can change the next evaluation', fontsize=9.5)
def mini(x0, y0, title, s_old, s_new, a_scale, tilt):
    BW, BH = 24, 13
    top_old, bot_old = y0 + BH, y0
    mid = y0 + BH * s_old
    if a_scale < 1:
        # narrower thresholds around the same relative starting point
        span = BH * a_scale; bot = mid - s_old * span; top = bot + span
        W.plot([x0, x0 + BW], [top_old, top_old], color='0.65', lw=0.8, ls=(0, (3, 2)))
        W.plot([x0, x0 + BW], [bot_old, bot_old], color='0.65', lw=0.8, ls=(0, (3, 2)))
    else:
        top, bot = top_old, bot_old
    W.plot([x0, x0 + BW], [top, top], color='k', lw=1.0); W.plot([x0, x0 + BW], [bot, bot], color='k', lw=1.0)
    start = bot + (top - bot) * s_new
    if s_new != s_old:
        W.plot([x0], [bot + (top - bot) * s_old], marker='o', mfc='white', mec='k', ms=4, zorder=5)
        W.annotate('', xy=(x0 - 1.0, start), xytext=(x0 - 1.0, bot + (top - bot) * s_old), arrowprops=dict(arrowstyle='->', lw=0.8))
    W.plot([x0], [start], 'ko', ms=4, zorder=5)
    # average drift lines for good (solid) and bad (dashed); tilt raises both
    L = 13
    def seg(slope, ls, col, lw=1.1):
        y1 = min(max(start + slope * L, bot), top)
        W.plot([x0, x0 + (y1 - start) / slope], [start, y1], color=col, ls=ls, lw=lw)
    if tilt:
        seg(0.55, '-', '0.7', 0.9); seg(-0.55, '--', '0.7', 0.9)
    for slope, ls, col in [(0.55 + tilt, '-', 'k'), (-0.55 + tilt, '--', '0.45')]:
        x1 = x0 + L; y1 = start + slope * L
        y1 = min(max(y1, bot), top)
        W.plot([x0, x0 + (y1 - start) / slope if slope != 0 else x1], [start, y1], color=col, ls=ls, lw=1.1)
    W.text(x0 + BW / 2, y0 + BH + 1.5, title, ha='center', va='bottom', fontsize=7.8, linespacing=1.2)
mini(6, 21, r'$\bf{Response\ bias}$' + '\nstarts closer to acting', 0.55, 0.75, 1.0, 0.0)
mini(38, 21, r'$\bf{Interpretation}$' + '\nevidence read more favorably', 0.55, 0.55, 1.0, 0.35)
mini(70, 21, r'$\bf{Reduced\ deliberation}$' + '\nless evidence either way', 0.55, 0.55, 0.55, 0.0)
W.text(2, 17.5, 'Solid line: average drift for a good case. Dashed line: for a bad case. Gray lines: evaluation without momentum.', fontsize=7.3, style='italic', color='0.25')
# ---------- (d) momentum in a panel that deliberates at the same time
W.text(2, 12.5, '(d) Momentum among members deliberating at the same time', fontsize=9.5)
x0, y0, BW, BH = 6, -5, 50, 14
W.plot([x0, x0 + BW], [y0 + BH, y0 + BH], color='k', lw=1.0); W.plot([x0, x0 + BW], [y0, y0], color='k', lw=1.0)
def path_shift(v1, v2, tswitch, z0, seed, dt=0.02):
    r = np.random.default_rng(seed); x = [z0]; t = [0.0]
    while 0 < x[-1] < A:
        v = v1 if t[-1] < tswitch else v2
        x.append(x[-1] + v * dt + np.sqrt(dt) * r.standard_normal()); t.append(t[-1] + dt)
    x[-1] = min(max(x[-1], 0), A); return np.array(t), np.array(x)
Zp = 0.5 * A
for sd in range(2000):
    t1, x1 = path(0.75, Zp, sd)
    if x1[-1] >= A and 0.8 < t1[-1] < 1.2 and x1[:-1].min() > 0.3 * A: break
ts = t1[-1]
found = []
for sd in range(20000):
    t, x = path_shift(-0.75, 1.6, ts, Zp, sd)
    pre = x[t < ts]
    if x[-1] >= A and t[-1] > ts + 0.3 and t[-1] < 2.6 and pre.min() > 0.12 * A and pre[-1] < Zp: found.append((t, x))
    if len(found) == 2: break
TM = 2.7
W.plot(x0 + t1 / TM * BW, y0 + x1 / A * BH, color='k', lw=0.9)
for (t, x), ls in zip(found, ['--', ':']):
    W.plot(x0 + t / TM * BW, y0 + x / A * BH, color='0.4', ls=ls, lw=1.0)
xs_ = x0 + ts / TM * BW
W.plot([xs_, xs_], [y0, y0 + BH], color='0.3', lw=0.7, ls=(0, (2, 2)))
W.text(xs_ + 0.5, y0 + BH + 1.0, 'E1 announces its approval', fontsize=7, color='0.3')
W.plot([x0], [y0 + 0.5 * BH], 'ko', ms=3.5)
W.text(x0 - 1, y0 + BH, 'approve', ha='right', va='center', fontsize=6.5, color='0.3'); W.text(x0 - 1, y0, 'reject', ha='right', va='center', fontsize=6.5, color='0.3')
W.text(60, y0 + 11, 'E1 (solid) reaches approval first. E2 and E3 (dashed,', fontsize=7.6, va='center')
W.text(60, y0 + 8, 'dotted) had been drifting toward rejecting a bad case.', fontsize=7.6, va='center')
W.text(60, y0 + 5, 'Because their evaluations have already begun, their', fontsize=7.6, va='center')
W.text(60, y0 + 2, 'starting points cannot move, so the announcement', fontsize=7.6, va='center')
W.text(60, y0 - 1, 'changes their drift, and both approve.', fontsize=7.6, va='center')
from style import save

save(fig, 'figure2.jpg'); print('ok')
