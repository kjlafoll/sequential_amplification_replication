"""Optimal openness and value under shared evidence for L = 0.25, 0.5, 1, 2, 4, 9 and correlations 0 to .82
(main normalization; supports the shared-evidence results in the article and Online Supplement S2)."""

from core import *
import numpy as np
fine=np.linspace(0.001,0.999,999)
def opt(fn,pi,c): return optimum(fn,pi,c,grid=fine)
scs=[0,0.5,1.0,2.0,4.0]
for L in [0.25,0.5,1,2,4,9]:
    pi=0.5; c=L   # L = c(1-pi)/pi with pi=.5
    rows=[]
    for sc in scs:
        r=[]
        for k,n,lab in [(1,1,'one'),(3,3,'ch3'),(1,3,'pa3'),(2,3,'mj3')]:
            f=lambda s: structure_common(s,k,n,sc)
            o,v=opt(f,pi,c); r.append((lab,round(o,3),round(100*v,2)))
        rows.append((round(verdict_corr(sc),2),r))
    print('L',L,'Eq5 indep:',[round(zstar(k,n,L),3) for k,n in [(1,1),(3,3),(1,3),(2,3)]])
    for corr,r in rows: print('  corr',corr,r)
