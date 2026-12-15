"""Figure 1: individual evaluation. (a) one evaluation as a diffusion process with its three parameters;
(b) Equation A1: probability that a good and a bad case is passed, as a function of response bias."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'], 'font.size': 9})
A, Z, V = 2.5, 0.632 * 2.5, 0.75
def path(v, z0, seed, dt=0.02):
    r = np.random.default_rng(seed); x = [z0]; t = [0.0]
    while 0 < x[-1] < A:
        x.append(x[-1] + v * dt + np.sqrt(dt) * r.standard_normal()); t.append(t[-1] + dt)
    x[-1] = min(max(x[-1], 0), A); return np.array(t), np.array(x)
def find(v, want_up, tmin, tmax, start=0, lo=0.0, hi=1.0):
    for sd in range(start, 20000):
        t, x = path(v, Z, sd)
        if (x[-1] >= A) == want_up and tmin < t[-1] < tmax and x[:-1].min() > lo * A and x[:-1].max() < hi * A: return t, x
fig = plt.figure(figsize=(7.5, 3.9))
# (a)
ax = fig.add_axes([0.0, 0.16, 0.53, 0.74])
tg, xg = find(V, True, 1.8, 2.6, 0, lo=0.40); tb, xb = find(-V, False, 2.2, 3.0, 0, hi=0.85)
ax.plot(tg, xg, color='0.0', lw=1.0, label='Good case: evidence drifts up on average')
ax.plot(tb, xb, color='0.55', lw=1.0, ls='--', label='Bad case: evidence drifts down on average')
tm = max(tg[-1], tb[-1]) * 1.04
ax.plot([0, (A - Z) / V], [Z, A], color='0.0', lw=0.8, ls=':'); ax.plot([0, Z / V], [Z, 0], color='0.55', lw=0.8, ls=':')
ax.axhline(A, color='k', lw=1.2, xmin=0.36, xmax=0.88); ax.axhline(0, color='k', lw=1.2, xmin=0.36, xmax=0.88)
ax.set_xlim(-0.95 * tm, tm * 1.32); ax.set_ylim(-0.75, A + 0.55)
ax.text(tm * 1.02, A + 0.1, 'Act or pass along', ha='right', va='bottom', fontsize=8.5)
ax.text(tm * 1.02, -0.1, 'Let the case drop', ha='right', va='top', fontsize=8.5)
ax.annotate('', xy=(tm * 1.1, A), xytext=(tm * 1.1, 0), arrowprops=dict(arrowstyle='<->', lw=0.8))
ax.text(tm * 1.15, A * 0.5, 'Caution ($a$): evidence required', ha='left', va='center', fontsize=7.5, rotation=90)
ax.plot([0], [Z], 'ko', ms=4.5, zorder=5); ax.plot([0], [0.732 * A], marker='o', mfc='white', mec='k', ms=4.5, zorder=5)
ax.annotate('Response bias ($z/a$):\nwhere the evidence\nstarts. A shift toward\nacting moves it up\n(open circle)', xy=(-0.03 * tm, Z + 0.1), xytext=(-0.92 * tm, Z + 0.2),
            fontsize=7.5, va='center', arrowprops=dict(arrowstyle='->', lw=0.6, color='0.3'))
ax.annotate('Discernment ($v_0$):\nhow strongly the\nevidence points the\nright way, on average', xy=((Z / V) * 0.55, Z - V * (Z / V) * 0.55), xytext=(-0.92 * tm, 0.35),
            fontsize=7.5, va='center', arrowprops=dict(arrowstyle='->', lw=0.6, color='0.3'))
ax.set_yticks([]); ax.set_xticks([])
for sp in ('top', 'right', 'left', 'bottom'): ax.spines[sp].set_visible(False)
ax.annotate('', xy=(tm * 0.9, -0.42), xytext=(0, -0.42), arrowprops=dict(arrowstyle='->', lw=0.7, color='0.3'))
ax.text(tm * 0.45, -0.5, 'time spent weighing the case', ha='center', va='top', fontsize=7.5, color='0.3')
ax.legend(frameon=False, fontsize=7.3, loc='upper center', bbox_to_anchor=(0.55, 0.0), ncol=1)
ax.set_title('(a) One evaluation as evidence accumulation', fontsize=9.5)
# (b)
bx = fig.add_axes([0.62, 0.20, 0.36, 0.68])
s = np.linspace(0.001, 0.999, 500)
def P(v, s): return np.expm1(-2 * v * s * A) / np.expm1(-2 * v * A)
bx.plot(s, P(V, s), color='k', lw=1.6, label='Good case ($g$)'); bx.plot(s, P(-V, s), color='0.5', lw=1.6, ls='--', label='Bad case ($b$)')
for x0 in (0.632, 0.732): bx.axvline(x0, color='0.6', lw=0.6, ls=':')
bx.axvspan(0.632, 0.732, color='0.9', lw=0, zorder=0)
g0, g1, b0, b1 = P(V, .632), P(V, .732), P(-V, .632), P(-V, .732)
bx.plot([0.632, 0.732], [g0, g0], color='k', lw=0.6); bx.plot([0.732, 0.732], [g0, g1], color='k', lw=1.4)
bx.text(0.75, g0 - 0.07, f'good cases\nadded: +{g1 - g0:.3f}'.replace('0.', '.'), fontsize=7.2, va='top')
bx.plot([0.632, 0.732], [b0, b0], color='0.4', lw=0.6); bx.plot([0.732, 0.732], [b0, b1], color='0.4', lw=1.4)
bx.text(0.75, b0 - 0.02, f'bad cases\nadded: +{b1 - b0:.3f}'.replace('0.', '.'), fontsize=7.2, va='top', color='0.3')
bx.set_xlim(0, 1); bx.set_ylim(0, 1); bx.set_xticks([0, 0.25, 0.5, 0.75, 1])
bx.set_xlabel('Response bias ($z/a$)'); bx.set_ylabel('Probability the case is passed')
bx.spines['top'].set_visible(False); bx.spines['right'].set_visible(False)
bx.legend(frameon=False, fontsize=7.5, loc='upper left')
bx.set_title('(b) What response bias does (Equation A1)', fontsize=9.5)
from style import save

save(fig, 'figure1.jpg'); print('ok')
print('ok', round(g1 - g0, 3), round(b1 - b0, 3))
