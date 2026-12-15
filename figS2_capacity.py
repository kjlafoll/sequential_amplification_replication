"""Figure S2 (Online Supplement): capacity and informed reviewers. (c) change in value from shifting senders' response bias (.632 to .732) in a chain of three
whose receivers have a fixed budget of review time, by their spare time and their response to overload; (d) mean wait in a queue
before and after the shift; (a) value against expected evaluation time as caution varies; (b) extra evaluation time a chain needs
to reach the value a single, more cautious reviewer reaches."""
import numpy as np
from scipy.optimize import brentq
from core import *
from style import *
import design as D, governance as Gv
fig, AX = plt.subplots(2, 2, figsize=(7.5, 6.4))
ax = AX[1, 0]; slacks = np.linspace(0, 0.25, 26); t0 = 0.3
use = Gv.receivers_use(t0)
yc, yo, yr = [], [], []
for sl in slacks:
    bud = max(use) * (1 + sl)
    yc.append(D.chain3_budget(S1, bud, t0, 'caution')[0] - D.chain3_budget(S0, bud, t0, 'caution')[0])
    yo.append(D.chain3_budget(S1, bud, t0, 'optimal')[0] - D.chain3_budget(S0, bud, t0, 'optimal')[0])
    yr.append(Gv.ration(S1, bud, t0)[0] - Gv.ration(S0, bud, t0)[0])
ax.plot(100 * slacks, yc, 'k-', lw=1.6, label='Lower caution')
ax.plot(100 * slacks, yo, color='0.45', ls='--', lw=1.6, label='Re-optimize bias and caution')
ax.plot(100 * slacks, yr, color='0.6', ls=':', lw=2.0, label='Ration at random')
ax.axhline(D.chain3_budget(S1, None, t0, None)[0] - D.chain3_budget(S0, None, t0, None)[0], color='0.75', lw=0.8, ls='-.', label='Queue (no budget on decisions)')
ax.axhline(0, color='0.6', lw=0.7); ax.set_ylim(-4.6, 1.4)
ax.set_xlabel('Receivers\' spare review time (% of current use)'); ax.set_ylabel('Change in value (per 100 cases)')
ax.legend(frameon=False, fontsize=6.8, loc='lower right'); ax.set_title('(c) Responses to a binding budget', fontsize=9); clean(ax)
ax = AX[1, 1]; sp = np.linspace(0.02, 0.4, 200)
rows = Gv.capacity_table(t0, slacks=tuple(sp))
w0 = [r[6] for r in rows]; w1 = [r[7] if np.isfinite(r[7]) else np.nan for r in rows]
ax.plot(100 * sp, w0, 'k-', lw=1.6, label='Before the shift'); ax.plot(100 * sp, w1, color='0.45', ls='--', lw=1.6, label='After the shift')
ax.set_yscale('log'); ax.set_ylim(1, 300); ax.set_xlim(0, 40)
ax.set_xlabel('Receivers\' spare review time (% of current use)'); ax.set_ylabel('Mean wait in queue (review times)')
ax.legend(frameon=False, fontsize=7, loc='upper right'); ax.set_title('(d) Queueing', fontsize=9); clean(ax)
def chain_time(h, a, t0):
    sh = h / (h + 1); g, b = float(P(V0, a, sh)), float(P(-V0, a, sh))
    ng = sum(g ** i for i in range(h)); nb = sum(b ** i for i in range(h))
    T = 0.5 * (ng * float(ET(V0, a, sh, t0)) + nb * float(ET(-V0, a, sh, t0)))
    return 100 * 0.5 * (g ** h - b ** h), T
ax = AX[0, 0]; As = np.linspace(0.3, 9, 300)
for h, lab, c, ls in [(1, 'One reviewer', 'k', '-'), (2, 'Chain of two', '0.45', '--'), (3, 'Chain of three', '0.25', ':'), (5, 'Chain of five', '0.6', '-.')]:
    V, T = zip(*[chain_time(h, a, 0.3) for a in As]); ax.plot(T, V, color=c, ls=ls, lw=1.6 if ls != ':' else 2.0, label=lab)
    Vb, Tb = chain_time(h, A, 0.3); ax.plot([Tb], [Vb], 'o', ms=3.5, color=c)
ax.set_xlim(0, 6); ax.set_ylim(0, 52); ax.set_xlabel('Expected evaluation time per case'); ax.set_ylabel('Value (per 100 cases)')
ax.legend(frameon=False, fontsize=7, loc='lower right'); ax.set_title('(a) Value and time as caution varies', fontsize=9); clean(ax)
ax = AX[0, 1]; ks = np.linspace(0, 2, 41)
for h, col, ls in [(3, 'k', '-'), (5, '0.45', '--')]:
    ax.plot(ks, [Gv.informed_chain(h, k)[1] for k in ks], color=col, ls=ls, lw=1.6, label=f'Chain of {"three" if h == 3 else "five"}')
ax.axhline(100 * value(*structure(0.5, 1, 1)), color='0.7', lw=0.7); ax.axvline(1, color='0.75', lw=0.7, ls=':')
ax.set_xlim(0, 2); ax.set_ylim(35, 44.5); ax.set_xlabel('Perceived later screening (1 = accurate)'); ax.set_ylabel('Value (per 100 cases)')
ax.legend(frameon=False, fontsize=7, loc='lower center'); ax.set_title('(b) Reviewers informed about later screening', fontsize=9); clean(ax)
fig.tight_layout(h_pad=2.0); save(fig, 'figureS2.jpg')

