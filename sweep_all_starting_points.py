"""Check the direction of the composition law over the whole parameter space, for finite shifts.
P(act) depends only on k = v0*a and the relative starting point s = z/a."""
import numpy as np
def P(k, s):  # good case: drift +v0 ; bad: pass -k
    return np.expm1(-2*k*s)/np.expm1(-2*k)
ks = np.linspace(0.1, 8, 80); ss = np.linspace(0.01, 0.98, 98); ds = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
H = np.arange(1, 21)
tot = chain_bad = panel_bad = 0; worst = []
for k in ks:
    for s in ss:
        for d in ds:
            s1 = s + d
            if s1 >= 0.99: continue
            g0, g1, b0, b1 = P(k, s), P(k, s1), P(-k, s), P(-k, s1)
            rc = (g1**H - g0**H)/(b1**H - b0**H)
            rp = ((1-g0)**H - (1-g1)**H)/((1-b0)**H - (1-b1)**H)
            tot += 1
            if not np.all(np.diff(np.log(rc)) > -1e-12): chain_bad += 1; worst.append(('c', k, s, d))
            if not np.all(np.diff(np.log(rp)) < 1e-12): panel_bad += 1; worst.append(('p', k, s, d))
print('cases', tot, 'chain violations', chain_bad, 'panel violations', panel_bad)
print(worst[:10])
