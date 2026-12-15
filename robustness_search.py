"""Search for exceptions to the numerical results on shared evidence (prop4 below), momentum (prop5), and discernment
and caution (prop6) over a wider domain than the article reports.
Prints every violation found (with tolerance) and a summary. Reported in Online Supplement S2 (Search for exceptions)."""
from core import *
import numpy as np
from math import comb
from functools import lru_cache
from scipy.optimize import brentq

SG = np.linspace(0.0005, 0.9995, 2001)              # openness grid
CZ = np.linspace(-8.5, 8.5, 3001); CW = np.exp(-CZ ** 2 / 2); CW /= CW.sum()
RULES = [(k, n) for n in range(2, 6) for k in range(1, n + 1)]
LS = [0.1, 0.25, 0.5, 1, 2, 4, 10]

def kofn_arr(p, k, n):
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))

def refine(vals):
    """Optimum location and value with parabolic refinement on the grid."""
    i = int(np.argmax(vals))
    if 0 < i < len(vals) - 1:
        y0, y1, y2 = vals[i - 1], vals[i], vals[i + 1]; den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        h = SG[1] - SG[0]; return SG[i] + off * h, y1 - 0.25 * (y0 - y2) * off
    return SG[i], vals[i]

# ---------------- Shared evidence ----------------
def mu_acc(sc, acc):
    if sc == 0: return np.log(acc / (1 - acc)) / A
    return brentq(lambda m: float((P(m + sc * CZ, A, 0.5) * CW).sum()) - acc, 1e-6, 200)

def prop4(fixed=False, tol_v=2e-5, tol_z=2e-3):
    viol = []; n_checks = 0
    for v0a in (0.75, 1.5, 1.875, 3.0, 4.5):
        acc = 1 / (1 + np.exp(-v0a)); v0 = v0a / A
        scs = [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5]
        res = {}
        for sc in scs:
            mu = v0 if fixed else mu_acc(sc, acc)
            pg = P((mu + sc * CZ)[None, :], A, SG[:, None]); pb = P((-mu + sc * CZ)[None, :], A, SG[:, None])
            corr_pb = P(-mu + sc * CZ, A, 0.5); m = (CW * corr_pb).sum(); corr = ((CW * corr_pb ** 2).sum() - m * m) / (m * (1 - m))
            GB = {(k, n): ((kofn_arr(pg, k, n) * CW).sum(1), (kofn_arr(pb, k, n) * CW).sum(1)) for (k, n) in RULES + [(1, 1)]}
            res[sc] = (corr, GB)
        for L in LS:
            for (k, n) in RULES:
                prev = None
                for sc in scs:
                    corr, GB = res[sc]
                    zs, vs_ = refine(0.5 * GB[(1, 1)][0] - 0.5 * L * GB[(1, 1)][1])
                    zr, vr = refine(0.5 * GB[(k, n)][0] - 0.5 * L * GB[(k, n)][1])
                    gain = vr - vs_
                    if prev is not None:
                        n_checks += 1
                        pz, pgain, pcorr = prev
                        if abs(gain) > abs(pgain) + tol_v:
                            viol.append(('gain', fixed, v0a, L, k, n, round(pcorr, 3), round(corr, 3), round(100 * pgain, 3), round(100 * gain, 3)))
                        if L > 1 and zr > pz + tol_z or L < 1 and zr < pz - tol_z or L == 1 and abs(zr - k / (n + 1)) > tol_z and 0.02 < k / (n + 1) < 0.98:
                            viol.append(('opt', fixed, v0a, L, k, n, round(pcorr, 3), round(corr, 3), round(pz, 3), round(zr, 3)))
                    prev = (zr, gain, corr)
    return viol, n_checks

# ---------------- Momentum ----------------
def chain_mom(h, chan, k, v0, s):
    G = np.ones_like(s); B = np.ones_like(s)
    for i in range(h):
        if chan == 'open': ss = np.minimum(s + k * i, 0.98); vg, vb = v0, -v0
        else: ss = s; vg, vb = v0 + k * i, -v0 + k * i
        G = G * P(vg, A, ss); B = B * P(vb, A, ss)
    return G, B

def group_mom(n, kreq, chan, k, v0, s):
    out = []
    for v in (v0, -v0):
        q = P(v, A, s)
        if chan == 'open':
            q1 = P(v, A, np.clip(s + k, 0.02, 0.98)); q0 = P(v, A, np.clip(s - k, 0.02, 0.98))
        else:
            q1 = P(v + k, A, s); q0 = P(v - k, A, s)
        def atleast(r, need, m): return sum(comb(m, j) * r ** j * (1 - r) ** (m - j) for j in range(max(need, 0), m + 1))
        out.append(q * atleast(q1, kreq - 1, n - 1) + (1 - q) * atleast(q0, kreq, n - 1))
    return out

def prop5(tol=2e-3):
    viol = []; n_checks = 0
    for v0a in (1.0, 1.875, 3.0):
        v0 = v0a / A
        for L in (0.25, 1, 4):
            zsingle = zstar(1, 1, L, v0a)
            for chan, ks in (('open', [0, .02, .04, .06, .1, .15, .2, .3]), ('interp', [0, .1, .2, .4, .6, 1.0, 1.5, 2.0])):
                for kind, sizes in (('chain', range(2, 6)), ('panel', range(2, 6)), ('maj', (3, 5))):
                    for n in sizes:
                        prev = None
                        for kk in ks:
                            if kind == 'chain': G, B = chain_mom(n, chan, kk, v0, SG)
                            elif kind == 'panel': G, B = group_mom(n, 1, chan, kk, v0, SG)
                            else: G, B = group_mom(n, (n + 1) // 2, chan, kk, v0, SG)
                            z, _ = refine(0.5 * G - 0.5 * L * B); dist = abs(z - zsingle)
                            if prev is not None:
                                n_checks += 1
                                if dist > prev[1] + tol:
                                    viol.append((chan, kind, n, v0a, L, prev[0], kk, round(prev[1], 3), round(dist, 3)))
                            prev = (kk, dist)
    return viol, n_checks

# ---------------- Discernment and caution ----------------
def prop6(tol=1e-6):
    viol = []; n_checks = 0
    v0as = np.linspace(0.5, 6, 23)
    for L in LS:
        for (k, n) in RULES + [(1, 1)]:
            for d in (-0.3, -0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.3, 'fixed'):
                prev = None
                for v0a in v0as:
                    v0 = v0a / A
                    G = kofn_arr(P(v0, A, SG), k, n); B = kofn_arr(P(-v0, A, SG), k, n)
                    z, vstar = refine(0.5 * G - 0.5 * L * B)
                    if vstar <= 1e-6: prev = None; continue
                    zd = 0.632 if d == 'fixed' else z + d
                    if not 0.001 < zd < 0.999: prev = None; continue
                    Gd, Bd = structure(zd, k, n, v0, A); share = (vstar - (0.5 * Gd - 0.5 * L * Bd)) / vstar
                    if prev is not None:
                        n_checks += 1
                        if share > prev + tol: viol.append((L, k, n, d, round(v0a, 2), round(prev, 4), round(share, 4)))
                    prev = share
    return viol, n_checks

if __name__ == '__main__':
    import collections
    for fixed in (False, True):
        v, nc = prop4(fixed)
        lab = 'discernment fixed' if fixed else 'accuracy fixed'
        opt = [r for r in v if r[0] == 'opt']; gain = [r for r in v if r[0] == 'gain']
        print(f'Shared evidence ({lab}): {nc} comparisons; optimum moved against L in {len(opt)}; value added rose in {len(gain)}')
        byacc = collections.defaultdict(list)
        for r in gain: byacc[r[2]].append(r)
        for v0a in sorted(byacc):
            rows = byacc[v0a]
            print(f'    v0a={v0a} (neutral accuracy {1/(1+np.exp(-v0a)):.2f}): {len(rows)} rises, L in {sorted(set(r[3] for r in rows))}, '
                  f'largest rise in |gain| {max(abs(r[9]) - abs(r[8]) for r in rows):.3f} per 100, correlations {min(r[6] for r in rows):.3f}-{max(r[7] for r in rows):.3f}')
    v, nc = prop5()
    print(f'Momentum: {nc} comparisons; distance from the single-evaluator optimum rose in {len(v)}, '
          f'by at most {max(r[8] - r[7] for r in v):.3f}' if v else f'Momentum: {nc} comparisons; no exceptions')
    v, nc = prop6()
    byL = collections.Counter(r[0] for r in v)
    print(f'Discernment and caution: {nc} comparisons; share of value lost rose with discernment in {len(v)}; by L: {dict(sorted(byL.items()))}')
