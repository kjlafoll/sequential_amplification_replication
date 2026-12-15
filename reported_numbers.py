"""Every number reported in the text, recomputed. Run: python reported_numbers.py"""
import numpy as np
from scipy.optimize import brentq
from core import *
import influence as M
pr = lambda *a: print(*a)
g0, b0 = float(P(V0, A, S0)), float(P(-V0, A, S0)); g1, b1 = float(P(V0, A, S1)), float(P(-V0, A, S1))
pr('Baseline: neutral accuracy', round(float(P(V0, A, .5)), 3), '| at .632 g,b', round(g0, 3), round(b0, 3), '| policy adds', round(g1 - g0, 3), round(b1 - b0, 3))
pr('Eq 3: chain of three ratio', round(ratio(lambda s: structure(s, 3, 3)), 2), '| Eq 4: disjunctive panel of two ratio', round(1 / ratio(lambda s: structure(s, 1, 2)), 1), 'bad per good')
for pi_, c_ in [(0.5, 1), (0.1, 1), (0.1, 0.1), (0.5, 4), (0.5, 0.25)]:
    L = L_of(pi_, c_); row = []
    for k, n, lab in [(1, 1, 'one'), (3, 3, 'chain3'), (1, 3, 'panel3'), (2, 3, 'maj3')]:
        row.append(f'{lab} z*={zstar(k, n, L):.3f} V*={100 * optimum(lambda s: structure(s, k, n), pi_, c_)[1]:.2f}')
    pr(f'Eq 5: pi={pi_} c={c_} L={L:.2f}:', ' | '.join(row))
rat = lambda fn: ratio(fn)
dv = lambda fn: 100 * (value(*fn(S1)) - value(*fn(S0)))
for lab, fn in [('senders only', lambda s: chain_gates([s, S0, S0])), ('receivers only', lambda s: chain_gates([S0, s, s])), ('all stages', lambda s: chain_gates([s, s, s]))]:
    pr(f'Stage-specific, chain of three, {lab}: ratio {rat(fn):.2f}, value change {dv(fn):.2f}')
for kind in ('rejoin', 'bypass'):
    G0, B0 = chain_gates([S0] * 3); G1, B1 = chain_with_route(3, S0, 0.5, kind); pr(f'Route ({kind}), chain of three at .632: ratio {(G1 - G0) / (B1 - B0):.2f}')
for sc in (0.0, 0.6, 1.0, 2.0):
    v1 = optimum(lambda s: structure_common(s, 1, 1, sc))[1]; v3 = optimum(lambda s: structure_common(s, 3, 3, sc))
    pr(f'Shared evidence sc={sc}: corr {verdict_corr(sc):.2f}, chain3 optimum {v3[0]:.3f}, gain over one {100 * (v3[1] - v1):.2f}, policy ratio {ratio(lambda s: structure_common(s, 3, 3, sc)):.2f}')
pr('Voice: sender .632->.732 value change at receiver .4 and .8:', [round(100 * (value(*chain_gates([S1, r])) - value(*chain_gates([S0, r]))), 2) for r in (.4, .8)],
   '| crossing', round(brentq(lambda r: value(*chain_gates([S1, r])) - value(*chain_gates([S0, r])), .5, .9), 3))
pr('Voice: guarded senders .35->.45, min over receiver openness .2-.95:', round(min(100 * (value(*chain_gates([.45, r])) - value(*chain_gates([.35, r]))) for r in np.linspace(.2, .95, 76)), 2))
def chain_soft(h, s, phi):
    G = B = 1.0
    for i in range(h): v = V0 * phi ** i; G *= float(P(v, A, s)); B *= float(P(-v, A, s))
    return G, B
for lab, s, phi in [('no reluctance', .6, 1), ('reluctance', .5, 1), ('softening', .6, .7)]:
    G, B = chain_soft(3, s, phi); pr(f'Upward, three levels, {lab}: valid reaching top {100 * G:.1f}, mistaken per 100 reaching top {100 * B / (G + B):.2f}')
D6, K6 = M.calibrate(0.06)
for lab, ch, k in [('independent', None, 0), ('openness', 'open', .06), ('interpretation', 'interp', D6), ('caution', 'caut', K6), ('updating', 'bayes', 0)]:
    pr(f'Chain momentum ({lab}): bad per 1,000 at 4 and 8 evaluators', round(1000 * chain_momentum(4, S0, ch, k)[1], 2), round(1000 * chain_momentum(8, S0, ch, k)[1], 2),
       '| chain3 optimum', round(optimum(lambda s: chain_momentum(3, s, ch, k))[0], 3))
pr('Momentum strengths: chain lambda .06, delta', round(D6, 3), 'kappa', round(K6, 3), '| second evaluator bad approval', round(float(P(-V0, A, S0 + .06)), 3))
DP = brentq(lambda d: float(P(-V0 + d, A, .5)) - 0.6, 0, 5); LP = brentq(lambda l: float(P(-V0, A, .5 + l)) - 0.6, 0, .48)
acc = lambda G, B: 100 * (0.5 * G + 0.5 * (1 - B))
pr('Committee: delta', round(DP, 3), 'lambda', round(LP, 3), '| majority accuracy n=1..9 independent', [round(acc(*structure(.5, (n + 1) // 2, n)), 1) for n in (1, 3, 5, 7, 9)])
pr('  conformity', [round(acc(*M.group(n, (n + 1) // 2, .5, 'interp', DP)), 1) for n in (1, 3, 5, 7, 9)], '| shared (corr .40)', [round(acc(*structure_common(.5, (n + 1) // 2, n, 1.0)), 1) for n in (1, 3, 5, 7, 9)])
pr('  disjunctive panel of three optimum under conformity', round(optimum(lambda s: M.group(3, 1, s, 'interp', DP))[0], 3))
for K in (0.75, 1.875, 4):
    f = lambda s: structure(s, 1, 3, v0=K / A); best = optimum(f)[1]
    pr(f'Discernment x caution {K}: neutral accuracy {1 / (1 + np.exp(-K)):.3f}, share of value lost at .632 in disjunctive panel of three {1 - value(*f(S0)) / best:.2f}')
pr('Time: approval time .632 -> .732', round(float(ET_up(V0, A, S0)), 2), round(float(ET_up(V0, A, S1)), 2), '| rejection', round(float(ET_lo(V0, A, S0)), 2), round(float(ET_lo(V0, A, S1)), 2))
for K in (0.75, 1.875, 4):
    v0 = K / A
    vc = 100 * (value(*structure(.45, 2, 2, v0=v0)) - value(*structure(.35, 2, 2, v0=v0)))
    vp = 100 * (value(*structure(.45, 1, 2, v0=v0)) - value(*structure(.35, 1, 2, v0=v0)))
    lost = 100 * (structure(.6, 3, 3, v0=v0)[0] - structure(.5, 3, 3, v0=v0)[0]); filt = 100 * (structure(.6, 3, 3, v0=v0)[1] - structure(.5, 3, 3, v0=v0)[1])
    pr(f'Across discernment x caution {K}: voice chain of two {vc:.1f}, disjunctive panel of two {vp:.1f}; reluctance valid lost {lost:.1f}, mistaken filtered {filt:.1f}')
fine = np.linspace(0.0, 0.999, 1000)
for sc in (0.0, 1.0):
    pr(f'Shared evidence, L = 4, correlation {verdict_corr(sc):.2f}: chain3 optimum {optimum(lambda s: structure_common(s, 3, 3, sc), 0.5, 4.0, grid=fine)[0]:.3f}')
# analytic check: with L = 1 the optimum is k/(n+1) for any symmetric common component and either normalization
for sc in (1.0, 3.0):
    for k, n in ((3, 3), (1, 3), (2, 5)):
        o1 = optimum(lambda s: structure_common(s, k, n, sc), grid=fine)[0]; o2 = optimum(lambda s: structure_common_fixed(s, k, n, sc), grid=fine)[0]
        pr(f'L = 1 check, sc {sc}, k={k} n={n}: optimum {o1:.3f} (accuracy held), {o2:.3f} (discernment held), k/(n+1) = {k/(n+1):.3f}')
