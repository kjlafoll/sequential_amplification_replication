import numpy as np
from scipy.optimize import brentq
def P(v,a,s): z=s*a; return np.expm1(-2*v*z)/np.expm1(-2*v*a)
def ET(v,a,s): z=s*a; return (a*P(v,a,s)-z)/v
lg=lambda p: np.log(p/(1-p))
def single_match(G,B,v0):
    a=(lg(G)-lg(B))/(2*v0); s=brentq(lambda s: P(v0,a,s)-G,1e-9,1-1e-9); return a,s
worst=0; cnt=0
for v0 in [0.3,0.75,1.5]:
  for a in [1,2.5,4]:
    for s in np.linspace(.1,.9,9):
      g,b=P(v0,a,s),P(-v0,a,s); tg,tb=ET(v0,a,s),ET(-v0,a,s)
      for h in [2,3,5]:
        for kind in ['chain','seqpanel']:
          if kind=='chain':
            G,B=g**h,b**h; Tg=tg*sum(g**i for i in range(h)); Tb=tb*sum(b**i for i in range(h))
          else:
            G,B=1-(1-g)**h,1-(1-b)**h; Tg=tg*sum((1-g)**i for i in range(h)); Tb=tb*sum((1-b)**i for i in range(h))
          if not (1e-9<B<G<1-1e-9): continue
          A,S=single_match(G,B,v0); sg,sb=ET(v0,A,S),ET(-v0,A,S)
          r=max(sg/Tg,sb/Tb); worst=max(worst,r); cnt+=1
print(cnt,'max ratio single/structure time (should be <1):',worst)
# baseline illustration
v0,a=0.75,2.5
for h in [1,2,3,5]:
    s=h/(h+1); g,b=P(v0,a,s),P(-v0,a,s)
    G,B=g**h,b**h; T=.5*(ET(v0,a,s)*sum(g**i for i in range(h))+ET(-v0,a,s)*sum(b**i for i in range(h)))
    if h>1:
        A,S=single_match(G,B,v0); Ts=.5*(ET(v0,A,S)+ET(-v0,A,S))
    else: A,S,Ts=a,s,T
    print(h,'val %.1f'%(50*(G-B)),'chainT %.2f'%T,'single a %.2f s %.3f T %.2f'%(A,S,Ts), 'handoffs',h)
