"""Figure S3 (Online Supplement): momentum and voice.
(a) bad cases approved by every reviewer in a chain under momentum and under final deciders who update on arrival;
(b) voice: change in value from shifting senders' response bias, by the manager's response bias, with independent and shared evidence."""
import numpy as np
from core import *
from style import *
import influence as M, governance as Gv
fig, AXr = plt.subplots(1, 2, figsize=(7.5, 3.4)); AX = [None, AXr[0], AXr[1]]
ax = AX[1]; hs = np.arange(1, 9); D6, K6 = M.calibrate(0.06)
for chan, k, lab, c, ls, mk in [(None, 0, 'Independent', 'k', '-', 'o'), ('open', 0.06, 'Momentum on bias', '0.3', '--', 's'), ('interp', D6, 'Momentum on interpretation', '0.3', ':', '^'),
                                 ('bayes', 0, 'Final deciders', '0.55', '-', 'x')]:
    ax.plot(hs, [1000 * chain_momentum(h, S0, chan, k)[1] for h in hs], color=c, ls=ls, marker=mk, ms=3, lw=1.4 if ls != ':' else 2.0, label=lab)
ax.set_yscale('log'); ax.set_ylim(0.01, 1000); ax.set_xticks(hs); ax.set_yticks([0.01, 0.1, 1, 10, 100, 1000]); ax.set_yticklabels(['0.01', '0.1', '1', '10', '100', '1,000'])
ax.set_xlabel('Reviewers in the chain'); ax.set_ylabel('Bad cases approved by all (per 1,000)'); ax.legend(frameon=False, fontsize=6.2, loc='lower left')
ax.set_title('(a) Momentum and final deciders', fontsize=9); clean(ax)
ax = AX[2]; s2 = np.linspace(0.2, 0.95, 76)
for (a0, a1, lab, c) in [(0.35, 0.45, 'Guarded senders', 'k'), (S0, S1, 'Ready senders', '0.5')]:
    ax.plot(s2, [100 * (value(*chain_gates([a1, r])) - value(*chain_gates([a0, r]))) for r in s2], color=c, ls='-', lw=1.5, label=lab + ', independent')
    ax.plot(s2, [Gv.chain_shared([a1, r], 2.0) - Gv.chain_shared([a0, r], 2.0) for r in s2], color=c, ls='--', lw=1.5, label=lab + ', corr. .65')
ax.axhline(0, color='0.6', lw=0.7); ax.set_xlabel('Manager\'s response bias'); ax.set_ylabel('Change in value (per 100 cases)')
ax.legend(frameon=False, fontsize=6.0, loc='lower left'); ax.set_title('(b) Voice', fontsize=9); clean(ax)
fig.tight_layout(w_pad=1.2)
save(fig, 'figureS3.jpg')
