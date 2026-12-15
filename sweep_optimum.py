"""Does optimal openness still rise with chain length and fall with panel size under momentum
through each channel? Checked across discernment-caution products and momentum strengths."""
import numpy as np, influence as M
grid = np.linspace(0.005, 0.97, 600)
Ks = [0.5, 1, 1.875, 3, 5, 8]
chain_strengths = {'open': [0.03, 0.06, 0.1], 'interp': [0.1, 0.3, 0.6], 'caut': [0.1, 0.2, 0.3]}
panel_strengths = {'open': [0.1, 0.2, 0.3, 0.4], 'interp': [0.3, 0.6, 0.9, 1.5], 'caut': [0.2, 0.5]}
def opt(f): v = [M.value(*f(s)) for s in grid]; return grid[int(np.argmax(v))]
res = {}
for K in Ks:
    v0 = K / M.A
    for ch, ks in chain_strengths.items():
        for k in ks:
            o = [opt(lambda s: M.chain(h, s, ch, k, v0=v0)) for h in range(1, 9)]
            indep = [opt(lambda s: M.chain(h, s, v0=v0)) for h in range(1, 9)]
            mono = all(o[i + 1] >= o[i] - 2e-3 for i in range(7)); weaker = all(o[i] <= indep[i] + 2e-3 for i in range(8))
            res.setdefault(('chain', ch), []).append((K, k, mono, weaker))
    for ch, ks in panel_strengths.items():
        for k in ks:
            o = [opt(lambda s: M.group(n, 1, s, ch, k, v0=v0)) for n in range(1, 9)]
            indep = [opt(lambda s: M.group(n, 1, s, v0=v0)) for n in range(1, 9)]
            mono = all(o[i + 1] <= o[i] + 2e-3 for i in range(7)); weaker = all(o[i] >= indep[i] - 2e-3 for i in range(8))
            res.setdefault(('panel', ch), []).append((K, k, mono, weaker))
for key, rows in res.items():
    print(key, 'cases', len(rows), 'direction kept', sum(r[2] for r in rows), 'attenuated', sum(r[3] for r in rows),
          'exceptions', [(r[0], r[1]) for r in rows if not (r[2] and r[3])][:6])
