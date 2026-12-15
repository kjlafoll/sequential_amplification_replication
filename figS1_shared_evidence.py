"""Figure S1 (Online Supplement): shared evidence. (a) good cases added per bad case added by the illustrative shift
against the correlation of verdicts (L = 1); (b) optimal response bias when L = 4 and L = 0.25."""
import numpy as np
from core import *
from style import *
fig, AX = plt.subplots(1, 2, figsize=(7.5, 3.3))
scs = [0, .1, .2, .3, .4, .5, .6, .75, .9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0]
corr = [verdict_corr(sc) for sc in scs]
rules = [(1, 1, 'One evaluator', '0.55', (0, (4, 2, 1, 2))), (3, 3, 'Chain of three', 'k', '-'), (1, 3, 'Disjunctive panel of three', '0.3', '--'), (2, 3, 'Majority of three', 'k', ':')]
RAT = {r[2]: [ratio(lambda s: structure_common(s, k, n, sc)) for sc in scs] for r in rules for k, n in [r[:2]]}
ax = AX[0]
for k, n, lab, c, ls in rules:
    ax.plot(corr, RAT[lab], color=c, ls=ls, lw=1.6 if ls != ':' else 2.0, label=lab)
ax.axhline(1, color='0.6', lw=0.7); ax.set_yscale('log'); ax.set_xlim(0, 1)
ax.set_xlabel('Correlation of verdicts'); ax.set_ylabel('Good cases added per bad case')
ax.legend(frameon=False, fontsize=6.5, loc='lower right', bbox_to_anchor=(1.02, 0.0)); ax.set_title('(a) Effect of the illustrative shift', fontsize=9); clean(ax)
ax = AX[1]; scs_d = [0, .25, .5, .75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]; corr_d = [verdict_corr(sc) for sc in scs_d]
fine = np.linspace(0.0, 0.999, 1000)
for k, n, lab, c in [(3, 3, 'Chain of three', 'k'), (1, 1, 'One evaluator', '0.55'), (1, 3, 'Disjunctive panel of three', '0.3')]:
    for Lv, ls in [(4.0, '-'), (0.25, '--')]:
        ax.plot(corr_d, [optimum(lambda s: structure_common(s, k, n, sc), 0.5, Lv, grid=fine)[0] for sc in scs_d], color=c, ls=ls, lw=1.5, label=lab if Lv == 4.0 else None)
ax.plot([], [], color='0.5', ls='-', label='$L = 4$'); ax.plot([], [], color='0.5', ls='--', label='$L = 0.25$')
ax.set_xlim(0, 1); ax.set_ylim(0, 1.32); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.set_xlabel('Correlation of verdicts'); ax.set_ylabel('Optimal response bias')
ax.legend(frameon=False, fontsize=6.5, loc='upper center', ncol=2, columnspacing=1.0); ax.set_title('(b) Optimum when prevalence or costs are unequal', fontsize=9); clean(ax)
fig.tight_layout()
save(fig, 'figureS1.jpg')
