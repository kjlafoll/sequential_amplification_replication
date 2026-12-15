"""Optimal openness and value added over a single evaluator as the strength of each momentum channel rises
(chains, disjunctive panels, and majority committees of three; Appendix A and Online Supplement S2)."""

from core import *
import influence as M, numpy as np
fine=np.linspace(0.001,0.979,490)
single=optimum(lambda s: structure(s,1,1),grid=fine)[1]
for ch,ks in [('open',[0,.02,.04,.06,.1,.15,.2]),('interp',[0,.1,.2,.4,.6,1.0,1.5]),('caut',[0,.1,.2,.3,.5,.7])]:
    print(ch)
    for k in ks:
        o3,v3=optimum(lambda s: chain_momentum(3,s,ch if k else None,k),grid=fine)
        if ch!='bayes':
            op,vp=optimum(lambda s: M.group(3,1,s,ch if k else None,k),grid=fine)
            om,vm=optimum(lambda s: M.group(3,2,s,ch if k else None,k),grid=fine)
        print(f'  k={k}: chain3 opt {o3:.3f} gain {100*(v3-single):.2f} | panel3 opt {op:.3f} gain {100*(vp-single):.2f} | maj3 opt {om:.3f} gain {100*(vm-single):.2f}')
