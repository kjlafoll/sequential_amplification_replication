"""Figure 3: (a) value by openness for three evaluators (L = 1); (b) optimal openness by number of evaluators (L = 1);
(c) optimal openness by prevalence of good cases, for two relative costs of acting on a bad case (Equation 5)."""
import numpy as np
from core import *
from style import *
fig, AX = plt.subplots(2, 2, figsize=(7.5, 6.4)); axes = AX.ravel()
s = np.linspace(0.0005, 0.9995, 2000)
ax = axes[0]; ax.axvspan(S0, S1, color='0.88', lw=0, zorder=0)
for k, n, lab, c, ls, lw in [(1, 1, 'One evaluator', '0.6', (0, (4, 2, 1, 2)), 1.3), (1, 3, 'Disjunctive panel', '0.35', '--', 1.5),
                             (2, 3, 'Majority committee', '0.0', ':', 2.0), (3, 3, 'Chain', '0.0', '-', 1.6)]:
    V = np.array([100 * value(*structure(x, k, n)) for x in s]); i = V.argmax()
    ax.plot(s, V, color=c, ls=ls, lw=lw, label=lab)
    ax.plot([s[i]], [V[i]], 'o', ms=5, mfc='white', mec='k', mew=1.0, zorder=5); ax.text(s[i], V[i] + 1.5, f'{s[i]:.2f}'.replace('0.', '.'), ha='center', fontsize=7)
ax.set_xlim(0, 1); ax.set_ylim(0, 58); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xlabel('Reviewer response bias')
ax.set_ylabel('Value (per 100 cases)'); ax.legend(frameon=False, fontsize=7, loc='upper left', ncol=2, columnspacing=0.8, handlelength=2.2)
ax.set_title('(a) Value by response bias, equal prevalence and costs', fontsize=9); clean(ax)
ax = axes[1]; ns = np.arange(1, 9); odd = ns[ns % 2 == 1]
ax.plot(ns, ns / (ns + 1), '-o', color='k', lw=1.5, ms=3.5, label='Chain ($k = n$)')
ax.plot(odd, np.full(len(odd), .5), ':o', color='k', lw=1.8, ms=3.5, mfc='white', label='Majority')
ax.plot(ns, 1 / (ns + 1), '--o', color='0.35', lw=1.4, ms=3.5, label='Disjunctive panel ($k = 1$)')
ax.set_ylim(0, 1); ax.set_xticks(ns); ax.set_xlabel('Number of evaluators ($n$)'); ax.set_ylabel('Optimal response bias')
ax.legend(frameon=False, fontsize=6.8, loc='center right', bbox_to_anchor=(1.03, 0.36)); ax.set_title('(b) Optimum by size, equal prevalence and costs', fontsize=9); clean(ax)
from matplotlib.ticker import NullFormatter
rules = [(3, 3, 'Chain of three', 'k', '-'), (1, 1, 'One evaluator', '0.55', (0, (4, 2, 1, 2))), (1, 3, 'Disjunctive panel of three', '0.3', '--')]
ax = axes[2]; pis = np.logspace(np.log10(0.02), np.log10(0.5), 200)
for (k, n, lab, col, ls) in rules: ax.plot(pis, [zstar(k, n, L_of(p, 1.0)) for p in pis], color=col, ls=ls, lw=1.5, label=lab)
ax.set_xscale('log'); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5]); ax.set_xticklabels(['.02', '.05', '.10', '.20', '.50'])
ax.set_ylim(0, 1); ax.set_xlabel('Share of cases that are good, $\\pi$ (log scale)'); ax.set_ylabel('Optimal response bias')
ax.legend(frameon=False, fontsize=7, loc='upper left'); ax.set_title('(c) Optimum by prevalence, equal costs ($c = 1$)', fontsize=9); clean(ax)
ax = axes[3]; cs = np.logspace(np.log10(0.02), np.log10(5), 200)
for (k, n, lab, col, ls) in rules: ax.plot(cs, [zstar(k, n, L_of(0.1, c)) for c in cs], color=col, ls=ls, lw=1.5, label=lab)
ax.set_xscale('log'); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xticks([0.02, 0.1, 0.5, 1, 5]); ax.set_xticklabels(['0.02', '0.1', '0.5', '1', '5'])
ax.axvline(1 / 9, color='0.6', lw=0.7, ls=':'); ax.text(1 / 9 * 1.08, 0.96, '$L = 1$', fontsize=7, color='0.35', va='top')
ax.set_ylim(0, 1); ax.set_xlabel('Cost of acting on a bad case relative to the\nbenefit of acting on a good one, $c$ (log scale)'); ax.set_ylabel('Optimal response bias')
ax.set_title('(d) Optimum by relative cost, one case in ten good', fontsize=9); clean(ax)
fig.tight_layout(rect=(0, 0, 1, 1), h_pad=2.2)
save(fig, 'figure3.jpg'); print('ok')
