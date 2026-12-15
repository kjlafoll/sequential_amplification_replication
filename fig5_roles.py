"""Figure 5: when the contrast holds, and standards for chains.
(a) optimal response bias of one stage of a chain given the others (Equation A7);
(b) value by chain length for reviewers who act as screens among several and for final deciders;
(c) value at each rule's optimum as a shared component of evidence grows;
(d) a sender's departure from the optimum when receivers hold audit-calibrated targets, follow approval-rate quotas, or re-optimize."""
import numpy as np
from scipy.optimize import minimize
from core import *
from style import *
import design as D, governance as Gv
fig, AXg = plt.subplots(2, 2, figsize=(7.5, 6.4)); AX = AXg.ravel(); ax = AX[0]
so = np.linspace(0, 1, 201)
for h, c, ls in [(2, 'k', '-'), (3, '0.4', '--')]:
    ax.plot(so, [best_response_gate(h, (h - 1) * x) for x in so], color=c, ls=ls, lw=1.6, label=f'Chain of {"two" if h == 2 else "three"}')
    e = h / (h + 1); ax.plot([e], [e], 'o', ms=4.5, mfc='white', mec=c)
ax.plot([0, 1], [0, 1], color='0.75', lw=0.7, ls=':')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel('Response bias of the other stages'); ax.set_ylabel('Optimal response bias of one stage')
ax.legend(frameon=False, fontsize=7, loc='lower left'); ax.set_title('(a) Stages are substitutes', fontsize=9); clean(ax)
ax = AX[1]; hs = np.arange(1, 9)
team = [100 * value(*structure(zstar(h, h), h, h)) for h in hs]
filt = [D.chain_final_deciders(h, arrival=True, discount=False)[1] for h in hs]
seal = [D.chain_final_deciders(h, arrival=False, discount=False)[1] for h in hs]
ax.plot(hs, team, 'k-o', ms=3.5, lw=1.6, label='Designer\'s optimum')
ax.plot(hs, filt, color='0.35', ls='--', marker='s', ms=3.5, lw=1.5, label='Final deciders, filtered review')
ax.plot(hs, seal, color='0.55', ls=':', marker='^', ms=3.5, lw=2.0, label='Final deciders, sealed review')
ax.axhline(team[0], color='0.7', lw=0.7)
ax.set_xticks(hs); ax.set_ylim(15, 46); ax.set_xlabel('Reviewers in the chain'); ax.set_ylabel('Value (per 100 cases)')
ax.legend(frameon=False, fontsize=7, loc='lower left'); ax.set_title('(b) Reviewers who act as final deciders', fontsize=9); clean(ax)
ax = AX[2]
scs = [0, .1, .2, .3, .4, .5, .6, .75, .9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0]
corr = [verdict_corr(sc) for sc in scs]
for k, n, lab, c, ls in [(1, 1, 'One reviewer', '0.55', (0, (4, 2, 1, 2))), (3, 3, 'Chain or panel of three', 'k', '-'), (2, 3, 'Majority of three', 'k', ':'), (2, 2, 'Chain of two', '0.45', '--')]:
    ax.plot(corr, [100 * optimum(lambda s: structure_common(s, k, n, sc))[1] for sc in scs], color=c, ls=ls, lw=1.5 if ls != ':' else 2.0, label=lab)
ax.set_xlim(0, 1); ax.set_ylim(34, 47); ax.set_xlabel('Correlation of verdicts'); ax.set_ylabel('Value at the optimum (per 100 cases)')
ax.legend(frameon=False, fontsize=7, loc='upper right'); ax.set_title('(c) Shared evidence', fontsize=9); clean(ax)
ax = AX[3]; s1s = np.linspace(0.5, 0.95, 46); base = Gv.chain_val([0.75] * 3)
pg, pb = 0.5 * Gv.gb(0.75)[0], 0.5 * Gv.gb(0.75)[1]; q = []
for _ in range(2): g, b = Gv.gb(0.75); q.append((pg * g + pb * b) / (pg + pb)); pg *= g; pb *= b
yt = [Gv.chain_val([s1, .75, .75]) - base for s1 in s1s]
yq = [Gv.quota_chain(s1, q)[1] - base for s1 in s1s]
yo = [-minimize(lambda x: -Gv.chain_val([s1, x[0], x[1]]), [0.75, 0.75], bounds=[(1e-3, .999)] * 2).fun - base for s1 in s1s]
ax.plot(s1s, yo, color='0.55', ls='-', lw=1.6, label='Receivers re-optimize')
ax.plot(s1s, yt, color='k', ls='--', lw=1.6, label='Audit-calibrated targets')
ax.plot(s1s, yq, color='k', ls=':', lw=2.0, label='Approval-rate quotas')
ax.axvline(0.75, color='0.75', lw=0.7, ls=':')
ax.set_xlim(0.5, 0.95); ax.set_xlabel('Senders\' response bias'); ax.set_ylabel('Change in value (per 100 cases)')
ax.legend(frameon=False, fontsize=7, loc='lower center'); ax.set_title('(d) Standards for receivers', fontsize=9); clean(ax)
fig.tight_layout(h_pad=2.0)
save(fig, 'figure5.jpg')
print('team', np.round(team, 2)); print('filtered final', np.round(filt, 2)); print('sealed final', np.round(seal, 2))
