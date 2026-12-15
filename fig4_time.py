"""Figure 4: decision time. (a) expected time of an approval and of a rejection by response bias for one reviewer;
(b) time a chain of three takes to act on a case and to reach a verdict on good and bad cases, by response bias (non-decision
time 0.3); (c) extra evaluation time a chain needs to reach the value a single, more cautious reviewer reaches; (d) share of
attainable value lost when response bias is .632 instead of optimal, by a neutral reviewer's accuracy."""
import numpy as np
from scipy.optimize import brentq
from core import *
from style import *
fig, AX = plt.subplots(2, 2, figsize=(7.5, 6.4))
ax = AX[0, 0]; ss = np.linspace(0.05, 0.95, 181)
ax.plot(ss, [float(ET_up(V0, A, x)) for x in ss], 'k-', lw=1.6, label='Approval (good or bad case)')
ax.plot(ss, [float(ET_lo(V0, A, x)) for x in ss], color='0.45', ls='--', lw=1.6, label='Rejection (good or bad case)')
ax.axvspan(S0, S1, color='0.9', zorder=0)
ax.set_xlim(0, 1); ax.set_ylim(0, 2); ax.set_xlabel('Reviewer response bias'); ax.set_ylabel('Expected decision time')
ax.legend(frameon=False, fontsize=7, loc='lower center'); ax.set_title('(a) One reviewer\'s decision times', fontsize=9); clean(ax)
ax = AX[0, 1]; t0 = 0.3
def chain_times(x, h=3):
    g, b = float(P(V0, A, x)), float(P(-V0, A, x))
    up = float(ET_up(V0, A, x)) + t0; lo_g = float(ET_lo(V0, A, x)) + t0; lo_b = float(ET_lo(-V0, A, x)) + t0
    def tv(p, lo):
        T, surv = 0.0, 1.0
        for _ in range(h): T += surv * (p * up + (1 - p) * lo); surv *= p
        return T
    return h * up, tv(g, lo_g), tv(b, lo_b)
CT = [chain_times(x) for x in ss]
ax.plot(ss, [c[0] for c in CT], 'k-', lw=1.6, label='Time to act on a case')
ax.plot(ss, [c[1] for c in CT], color='0.4', ls='--', lw=1.6, label='Time to a verdict, good cases')
ax.plot(ss, [c[2] for c in CT], color='0.6', ls=':', lw=2.0, label='Time to a verdict, bad cases')
ax.axvline(0.75, color='0.5', lw=0.7, ls=(0, (2, 2))); ax.text(0.735, 0.3, 'optimum .75', fontsize=7.2, color='0.3', ha='right')
ax.set_xlim(0, 1); ax.set_ylim(0, 8); ax.set_xlabel('Response bias of every reviewer'); ax.set_ylabel('Expected time, chain of three')
ax.legend(frameon=False, fontsize=7, loc='upper right'); ax.set_title('(b) The organization\'s decision time', fontsize=9); clean(ax)
def chain_vt(h, a, t0):
    sh = h / (h + 1); g, b = float(P(V0, a, sh)), float(P(-V0, a, sh))
    ng = sum(g ** i for i in range(h)); nb = sum(b ** i for i in range(h))
    T = 0.5 * (ng * float(ET(V0, a, sh, t0)) + nb * float(ET(-V0, a, sh, t0)))
    return 100 * 0.5 * (g ** h - b ** h), T
def extra(h, t0):
    Vc, Tc = chain_vt(h, A, t0); a1 = brentq(lambda a: chain_vt(1, a, t0)[0] - Vc, 0.05, 40); return 100 * (Tc / chain_vt(1, a1, t0)[1] - 1)
ax = AX[1, 0]; hs = np.arange(1, 7)
for t, c, ls, mk in [(0.0, 'k', '-', 'o'), (0.15, '0.4', '--', 's'), (0.3, '0.25', ':', '^'), (0.6, '0.6', '-.', 'D')]:
    ax.plot(hs, [extra(h, t) for h in hs], color=c, ls=ls, marker=mk, ms=3.5, lw=1.6 if ls != ':' else 2.0, label=f'{t:g}')
ax.set_xticks(hs); ax.set_xlabel('Reviewers in the chain'); ax.set_ylabel('Extra time to reach the same value (%)')
ax.legend(title='Non-decision time', frameon=False, fontsize=7, title_fontsize=7, loc='upper left'); ax.set_title('(c) The time cost of hand-offs', fontsize=9); clean(ax)
ax = AX[1, 1]; K = np.linspace(0.5, 5, 46); acc = 1 / (1 + np.exp(-K))
for k, n, opt, lab, c, ls in [(3, 3, 0.75, 'Chain of three', 'k', '-'), (1, 3, 0.25, 'Disjunctive panel of three', '0.45', '--')]:
    y = []
    for kk in K:
        v0 = kk / A; vs = value(*structure(opt, k, n, v0=v0)); vd = value(*structure(S0, k, n, v0=v0)); y.append(100 * (vs - vd) / vs)
    ax.plot(100 * acc, y, color=c, ls=ls, lw=1.6, label=lab)
ax.set_xlabel('Neutral reviewer\'s accuracy (%)'); ax.set_ylabel('Value lost at response bias .632 (%)'); ax.set_ylim(0, 80)
ax.legend(frameon=False, fontsize=7, loc='upper right'); ax.set_title('(d) Discernment and caution', fontsize=9); clean(ax)
fig.tight_layout(h_pad=2.0); save(fig, 'figure4.jpg')
for x in (0.632, 0.732, 0.75): print('chain times', x, [round(v, 2) for v in chain_times(x)])
print('extra', {t: [round(extra(h, t)) for h in hs] for t in (0, .3)})
for kk in (0.75, 1.875, 4.0):
    v0 = kk / A
    for k, n, opt in [(3, 3, .75), (1, 3, .25)]:
        vs = value(*structure(opt, k, n, v0=v0)); vd = value(*structure(S0, k, n, v0=v0)); print('lost', kk, k, n, round(100 * (vs - vd) / vs, 1))
