"""Roles, accountability, capacity, and joint optima (Proposition 3 and Appendix A; review-time budget in Online Supplement S4).
(1) Accountability that induces the organization's optimum in evaluators who decide as if their approval were final.
(2) A fixed review-time budget for receivers.
(3) Whether the common (symmetric) optimum of Equation 5 is also the joint optimum for k-of-n rules."""
from core import *
import numpy as np
from scipy.optimize import minimize, brentq, minimize_scalar
from itertools import product

def s_single(Leff, v0=V0, a=A):
    """Openness that maximizes g - Leff * b for one evaluator (interior solution of x^2/A = Leff), clipped."""
    return float(np.clip(0.5 - np.log(Leff) / (4 * v0 * a), 1e-4, 1 - 1e-4))

def gb(s, v0=V0, a=A): return float(P(v0, a, s)), float(P(-v0, a, s))

# ---------- (1) accountability -----------------------------------------------------------------------------
def chain_final_deciders(h, L=1.0, discount=False, arrival=True, iters=200):
    """Each stage decides as if its approval were final, with local cost ratio c_i (pi = .5 so L = c).
    arrival=True: the stage updates on the approvals that brought the case to it (filtered review).
    discount=True: c_i = c * prod_{j>i} (b_j/g_j) under filtered review, or c * prod_{j != i} (b_j/g_j) under sealed review.
    Returns openness by stage, value per 100, and the local cost ratios."""
    s = np.full(h, 0.5)
    for _ in range(iters):
        g = np.array([gb(x)[0] for x in s]); b = np.array([gb(x)[1] for x in s]); new = s.copy(); cs = []
        for i in range(h):
            odds_arr = np.prod(g[:i] / b[:i]) if arrival else 1.0
            if discount:
                later = range(i + 1, h) if arrival else [j for j in range(h) if j != i]
                ci = L * np.prod([b[j] / g[j] for j in later])
            else: ci = L
            cs.append(ci); new[i] = s_single(ci / odds_arr)
        if np.max(np.abs(new - s)) < 1e-12: break
        s = 0.5 * s + 0.5 * new
    G, B = chain_gates(s)
    return s, 100 * (0.5 * G - 0.5 * L * B), np.array(cs)

def panel_final_deciders(n, L=1.0, discount=False, iters=400):
    """Simultaneous disjunctive panel; each member decides as if final; discount=True sets
    c_i = c * prod_{j != i} (1 - b_j)/(1 - g_j)."""
    s = np.full(n, 0.5)
    for _ in range(iters):
        g = np.array([gb(x)[0] for x in s]); b = np.array([gb(x)[1] for x in s]); new = s.copy(); cs = []
        for i in range(n):
            ci = L * np.prod([(1 - b[j]) / (1 - g[j]) for j in range(n) if j != i]) if discount else L
            cs.append(ci); new[i] = s_single(ci)
        if np.max(np.abs(new - s)) < 1e-12: break
        s = 0.5 * s + 0.5 * new
    g = np.array([gb(x)[0] for x in s]); b = np.array([gb(x)[1] for x in s])
    G, B = 1 - np.prod(1 - g), 1 - np.prod(1 - b)
    return s, 100 * (0.5 * G - 0.5 * L * B), np.array(cs)

# ---------- (2) review-time budget ---------------------------------------------------------------------------
def mean_time(v0, a, s, share_good, t0):
    """Expected evaluation time of a receiver over a mix of cases (decision time plus non-decision time)."""
    return t0 + share_good * float(ET(v0, a, s)) + (1 - share_good) * float(ET(-v0, a, s))

def chain3_budget(s1, budget, t0, mode, s_rec=S0, a_rec=A, L=1.0):
    """Sender (stage 1) with openness s1; two receivers with openness s_rec and caution a_rec unless the budget binds.
    budget: evaluation time available to each receiver per potential case (None = unlimited).
    mode 'caution': a receiver whose time would exceed the budget lowers caution (openness fixed) until it fits.
    mode 'optimal': receivers choose caution and openness to maximize value subject to their budgets."""
    def run(params):
        G = B = 1.0; flow_g, flow_b = 0.5, 0.5; times = []; g1, b1 = gb(s1); flow_g *= g1; flow_b *= b1
        for (s, a) in params:
            vol = flow_g + flow_b; share = flow_g / vol
            times.append(vol * mean_time(V0, a, s, share, t0))
            g, b = float(P(V0, a, s)), float(P(-V0, a, s)); flow_g *= g; flow_b *= b
        return 100 * (flow_g - L * flow_b), times
    if budget is None: return run([(s_rec, a_rec)] * 2)[0], [a_rec, a_rec], [s_rec, s_rec]
    if mode == 'caution':
        params = []
        flow_g, flow_b = 0.5 * gb(s1)[0], 0.5 * gb(s1)[1]
        for _ in range(2):
            vol = flow_g + flow_b; share = flow_g / vol
            f = lambda a: vol * mean_time(V0, a, s_rec, share, t0) - budget
            a = a_rec if f(a_rec) <= 0 else (brentq(f, 1e-3, a_rec) if f(1e-3) < 0 else 1e-3)
            params.append((s_rec, a)); flow_g *= float(P(V0, a, s_rec)); flow_b *= float(P(-V0, a, s_rec))
        val, _ = run(params); return val, [p[1] for p in params], [p[0] for p in params]
    # optimal: maximize value subject to both budgets (penalty method with SLSQP)
    def negv(x): return -run([(x[0], x[1]), (x[2], x[3])])[0]
    cons = [{'type': 'ineq', 'fun': (lambda x, k=k: budget - run([(x[0], x[1]), (x[2], x[3])])[1][k])} for k in range(2)]
    best = None
    for x0 in ([s_rec, a_rec * 0.8, s_rec, a_rec * 0.8], [0.7, 1.5, 0.7, 1.5], [0.6, 1.0, 0.8, 1.0]):
        r = minimize(negv, x0, method='SLSQP', bounds=[(0.02, 0.98), (0.05, 6), (0.02, 0.98), (0.05, 6)], constraints=cons,
                     options={'ftol': 1e-12, 'maxiter': 500})
        if r.success and (best is None or r.fun < best.fun): best = r
    return -best.fun, [best.x[1], best.x[3]], [best.x[0], best.x[2]]

# ---------- (3) joint versus common optimum ---------------------------------------------------------------
def poisson_binom_atleast(ps, k):
    dist = np.zeros(len(ps) + 1); dist[0] = 1.0
    for p in ps: dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p; dist[0] *= (1 - p)
    return dist[k:].sum()

def kofn_val(svec, k, L, v0=V0, a=A):
    g = [float(P(v0, a, s)) for s in svec]; b = [float(P(-v0, a, s)) for s in svec]
    return 0.5 * poisson_binom_atleast(g, k) - 0.5 * L * poisson_binom_atleast(b, k)

def joint_check(rng=np.random.default_rng(11)):
    rows = []
    for n, v0a, L in product((3, 4, 5), (0.75, 1.875, 3.0), (0.25, 1.0, 4.0)):
        v0 = v0a / A
        for k in range(1, n + 1):
            sym = minimize_scalar(lambda s: -kofn_val([s] * n, k, L, v0), bounds=(1e-4, 1 - 1e-4), method='bounded',
                                  options={'xatol': 1e-10})
            best = -sym.fun; arg = [sym.x] * n
            for _ in range(12):
                r = minimize(lambda x: -kofn_val(x, k, L, v0), rng.uniform(0.02, 0.98, n), method='L-BFGS-B',
                             bounds=[(1e-4, 1 - 1e-4)] * n)
                if -r.fun > best + 1e-9: best = -r.fun; arg = list(r.x)
            rows.append((n, k, v0a, L, -sym.fun, best, np.ptp(arg)))
    return rows

if __name__ == '__main__':
    print('(1) Accountability, chain of three, L = 1 (openness by stage, value per 100, local cost ratios)')
    for lab, kw in [('team optimum (Eq. 5)', None), ('filtered, full cost', dict(arrival=True, discount=False)),
                    ('filtered, discounted', dict(arrival=True, discount=True)), ('sealed, full cost', dict(arrival=False, discount=False)),
                    ('sealed, discounted', dict(arrival=False, discount=True))]:
        if kw is None: print(f'    {lab}: openness .75 x 3, value {100 * value(*structure(0.75, 3, 3)):.2f}'); continue
        s, v, cs = chain_final_deciders(3, **kw)
        print(f'    {lab}: openness {np.round(s, 3)}, value {v:.2f}, local cost ratios {np.round(cs, 3)}')
    for L in (0.25, 4.0):
        s, v, cs = chain_final_deciders(3, L=L, arrival=True, discount=True)
        print(f'    L={L}: filtered, discounted: openness {np.round(s, 3)} (Eq. 5: {zstar(3, 3, L):.3f}), local cost {np.round(cs, 3)}')
    s, v, cs = chain_final_deciders(8, arrival=True, discount=False)
    print(f'    chain of 8, filtered, full cost: value {v:.2f}, bad cases acted on per 1,000 {1000 * chain_gates(s)[1]:.1f}')
    print(f'    single evaluator value {100 * value(*structure(0.5, 1, 1)):.2f}; chain of 8 at Eq. 5 {100 * value(*structure(zstar(8, 8), 8, 8)):.2f}')
    for d in (False, True):
        s, v, cs = panel_final_deciders(3, discount=d)
        print(f'    disjunctive panel of 3, {"discounted" if d else "full cost"}: openness {np.round(s, 3)}, value {v:.2f}, local cost {np.round(cs, 3)}')
    print('(2) Review-time budget, chain of three (sender openness .632 -> .732; receivers .632, caution 2.5)')
    for t0 in (0.0, 0.3):
        base_val, _, _ = chain3_budget(S0, None, t0, None)
        # budget = receivers' use at baseline, times (1 + slack)
        flow_g, flow_b = 0.5 * gb(S0)[0], 0.5 * gb(S0)[1]; use = []
        for _ in range(2):
            vol = flow_g + flow_b; use.append(vol * mean_time(V0, A, S0, flow_g / vol, t0)); flow_g *= gb(S0)[0]; flow_b *= gb(S0)[1]
        print(f'  t0={t0}: baseline value {base_val:.2f}; receivers use {np.round(use, 3)} per potential case; unlimited: policy adds {chain3_budget(S1, None, t0, None)[0] - base_val:.2f}')
        for slack in (0.0, 0.05, 0.10, 0.20):
            bud = max(use) * (1 + slack)
            v_c, a_c, _ = chain3_budget(S1, bud, t0, 'caution'); v0c, _, _ = chain3_budget(S0, bud, t0, 'caution')
            v_o, a_o, s_o = chain3_budget(S1, bud, t0, 'optimal'); v0o, a0o, s0o = chain3_budget(S0, bud, t0, 'optimal')
            print(f'    slack {slack:.2f}: caution-only response: policy changes value by {v_c - v0c:+.2f} (receiver caution {np.round(a_c, 2)}); '
                  f'optimal response: {v_o - v0o:+.2f} (caution {np.round(a_o, 2)}, openness {np.round(s_o, 3)})')
        vol0 = 0.5 * sum(gb(S0)); vol1 = 0.5 * sum(gb(S1))
        print(f'    concerns raised per 100 potential cases: {100 * vol0:.1f} -> {100 * vol1:.1f}')
    print('(3) Joint versus common optimum for k-of-n rules')
    rows = joint_check()
    worst = max(rows, key=lambda r: r[5] - r[4])
    print(f'    {len(rows)} cases; largest gain from unequal openness {100 * (worst[5] - worst[4]):.4f} per 100 at n={worst[0]}, k={worst[1]}, v0a={worst[2]}, L={worst[3]}')
    for r in rows:
        if r[5] - r[4] > 1e-6: print('    unequal better:', r[:4], f'{100 * (r[5] - r[4]):.4f}', 'spread', round(r[6], 3))
