"""Tables A1-A3 (Appendix A) and S1-S2 (Online Supplement): exact calculations. Prints markdown rows and writes output/data/table*.csv."""
import csv, os
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'data'), exist_ok=True)
def to_csv(name, header, rows):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'data', name), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)
import numpy as np
from core import *
import influence as M
from scipy.optimize import brentq
f = lambda x: '<0.001' if x < 0.001 else (f'{x:.3f}' if x < 0.1 else f'{x:.2f}')
def rat(fn): G0, B0 = fn(S0); G1, B1 = fn(S1); return (G1 - G0) / (B1 - B0)
D6, K6 = M.calibrate(0.06)
LP = brentq(lambda l: float(P(-V0, A, .5 + l)) - 0.6, 0, 0.48); DP = brentq(lambda d: float(P(-V0 + d, A, .5)) - 0.6, 0, 5)
ns = (1, 2, 3, 4, 6, 8)
rowsA3 = [('Chain, independent', lambda n: (lambda s: chain_momentum(n, s)))]
rowsA3 += [(f'Chain, {nm} (${sym} = {val}$)', (lambda ch, k: (lambda n: (lambda s: chain_momentum(n, s, ch, k))))(ch, k))
           for nm, sym, val, ch, k in [('momentum on response bias', '\\lambda', '.06', 'open', 0.06), ('momentum on interpretation', '\\delta', f'{D6:.3f}'.lstrip('0'), 'interp', D6), ('reduced deliberation', '\\kappa', f'{K6:.3f}'.lstrip('0'), 'caut', K6)]]
rowsA3 += [('Chain, updating as final decider', lambda n: (lambda s: chain_momentum(n, s, 'bayes')))]
rowsA3 += [('Disjunctive panel, independent', lambda n: (lambda s: structure(s, 1, n)))]
rowsA3 += [(f'Disjunctive panel, {nm} (${sym} = {val}$)', (lambda ch, k: (lambda n: (lambda s: M.group(n, 1, s, ch, k))))(ch, k))
           for nm, sym, val, ch, k in [('momentum on response bias', '\\lambda', f'{LP:.3f}'.lstrip('0'), 'open', LP), ('momentum on interpretation', '\\delta', f'{DP:.3f}'.lstrip('0'), 'interp', DP), ('reduced deliberation', '\\kappa', '.5', 'caut', 0.5)]]
print('A3')
A3rows = [[lab] + [rat(mk(n)) for n in ns] for lab, mk in rowsA3]
for r in A3rows: print('| ' + r[0] + ' | ' + ' | '.join(f(x) for x in r[1:]) + ' |')
to_csv('tableA3.csv', ['structure_and_channel'] + [f'n={n}' for n in ns], A3rows)
def rowfor(g0, b0, g1, b1, odds=1):
    r = lambda G0, B0, G1, B1: odds * (G1 - G0) / (B1 - B0)
    out = [r(g0 ** h, b0 ** h, g1 ** h, b1 ** h) for h in (1, 2, 3, 6)]
    out += [r(1 - (1 - g0) ** n, 1 - (1 - b0) ** n, 1 - (1 - g1) ** n, 1 - (1 - b1) ** n) for n in (2, 3)]
    out += [r(kofn(g0, (n + 1) // 2, n), kofn(b0, (n + 1) // 2, n), kofn(g1, (n + 1) // 2, n), kofn(b1, (n + 1) // 2, n)) for n in (3, 5)]
    return out
g = lambda s: (float(P(V0, A, s)), float(P(-V0, A, s)))
A4 = [('Closed form', (*g(S0), *g(S1)), 1), ('Evaluators differ', (*gb_hetero(S0), *gb_hetero(S1)), 1)]
for T in (3, 1.5): A4.append((f'Deadline, $T = {T}$', (p_upper_by(T, V0, A, S0), p_upper_by(T, -V0, A, S0), p_upper_by(T, V0, A, S1), p_upper_by(T, -V0, A, S1)), 1))
A4 += [('Good cases are 20%', (*g(S0), *g(S1)), 0.25), ('Good cases are 10%', (*g(S0), *g(S1)), 1 / 9)]
print('S1')
A4rows = [[lab] + rowfor(*v, odds) for lab, v, odds in A4]
for r in A4rows: print('| ' + r[0] + ' | ' + ' | '.join(f(x) for x in r[1:]) + ' |')
to_csv('tableS1.csv', ['variant', 'chain1', 'chain2', 'chain3', 'chain6', 'anyone2', 'anyone3', 'majority3', 'majority5'], A4rows)
hdr = ['evaluators', 'G_at_.732', 'B_at_.732', 'good_added_per_100', 'bad_added_per_100', 'value_change_per_100', 'ratio']
for name, fn, sizes in [('A1', lambda s, n: chain_gates([s] * n), (1, 2, 3, 4, 6)), ('A2', lambda s, n: structure(s, 1, n), (1, 2, 3, 4))]:
    print(name); rows = []
    for n in sizes:
        G0, B0 = fn(S0, n); G1, B1 = fn(S1, n)
        rows.append([n, G1, B1, 50 * (G1 - G0), 50 * (B1 - B0), 50 * (G1 - G0) - 50 * (B1 - B0), (G1 - G0) / (B1 - B0)])
        print(f'| {n} | {G1:.3f} | {B1:.3f} | {50*(G1-G0):.2f} | {50*(B1-B0):.2f} | {50*(G1-G0)-50*(B1-B0):+.2f} | {f((G1-G0)/(B1-B0))} |')
    to_csv(f'table{name}.csv', hdr, rows)

# ---- Table S2: shared evidence across L, two normalizations
print('S2')
fine = np.linspace(0.0, 0.999, 1000)
rules = [(1, 1), (3, 3), (1, 3), (2, 3)]
def block(label, Ls, scs, fn, corrfn):
    for L in Ls:
        for sc in scs:
            res = [optimum(lambda s: fn(s, k, n, sc), 0.5, L, grid=fine) for k, n in rules]
            opts = [f'{o:.2f}'.lstrip('0') for o, _ in res]; v1 = res[0][1]
            gains = [f'{100 * (v - v1):.1f}' for _, v in res[1:]]
            Ls_ = {0.25: '0.25', 1: '1', 4: '4'}[L]
            print(f'| {label} | {Ls_} | {corrfn(sc):.2f} | ' + ' | '.join(opts) + ' | ' + ' | '.join(gains) + ' |')
            A5rows.append([label, L, corrfn(sc)] + [o for o, _ in res] + [100 * (v - v1) for _, v in res[1:]])
A5rows = []
block('Accuracy held at 87%', (0.25, 1, 4), (0.0, 0.5, 1.0, 2.0, 4.0), structure_common, verdict_corr)
block('Discernment held at 0.75', (1, 4), (0.5, 1.0, 2.0), structure_common_fixed, verdict_corr_fixed)

to_csv('tableS2.csv', ['held_fixed', 'L', 'corr', 'opt_one', 'opt_chain', 'opt_anyone', 'opt_majority', 'gain_chain', 'gain_anyone', 'gain_majority'], A5rows)
