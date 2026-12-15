"""Direction of the composition law under momentum through each channel, across parameter values.
For each combination, compute good cases added per bad case added by a finite shift in openness, in chains
of 1..10 and panels of 1..10 with momentum. Check (i) chains: the ratio never falls below its
single-evaluator value; (ii) panels: never rises above it."""
import numpy as np
import influence as M
Ks = np.linspace(0.25, 8, 16); Ss = np.linspace(0.05, 0.9, 18); Ds = [0.05, 0.1, 0.2]
chain_strengths = {'open': [0.03, 0.06], 'interp': [0.1, 0.3], 'caut': [0.1, 0.2]}
panel_strengths = {'open': [0.1, 0.3], 'interp': [0.3, 0.9], 'caut': [0.2, 0.5]}
viol = {}; tot = {}
for K in Ks:
    v0 = K / M.A
    for s in Ss:
        for d in Ds:
            if s + d >= 0.97: continue
            for ch, ks in chain_strengths.items():
                for k in ks:
                    r = []
                    for h in range(1, 11):
                        G1, B1 = M.chain(h, s + d, ch, k, v0=v0); G0, B0 = M.chain(h, s, ch, k, v0=v0)
                        if B1 - B0 <= 1e-14 or G1 - G0 <= 0: continue
                        r.append((G1 - G0) / (B1 - B0))
                    key = ('chain', ch); tot[key] = tot.get(key, 0) + 1
                    if r and min(r) < r[0] * (1 - 1e-9): viol[key] = viol.get(key, 0) + 1
            for ch, ks in panel_strengths.items():
                for k in ks:
                    r = []
                    for n in range(1, 11):
                        G1, B1 = M.group(n, 1, s + d, ch, k, v0=v0); G0, B0 = M.group(n, 1, s, ch, k, v0=v0)
                        if B1 - B0 <= 1e-14: continue
                        r.append((G1 - G0) / (B1 - B0))
                    key = ('panel', ch); tot[key] = tot.get(key, 0) + 1
                    if r and max(r) > r[0] * (1 + 1e-9): viol[key] = viol.get(key, 0) + 1
for key in sorted(tot): print(key, 'combinations', tot[key], 'violations', viol.get(key, 0))
