"""Extensions: (1) stages that differ in discernment and caution, (2) a cost per evaluation,
(3) diagnostic predictions of each channel for choices and decision times, (4) a policy that moves
several parameters at once. Reported in the text, Appendix A, Table 2, and Online Supplement S4."""
from core import *
import numpy as np
from scipy.optimize import minimize, brentq

rng = np.random.default_rng(7)

def gb(v, a, s): return float(P(v, a, s)), float(P(-v, a, s))

# ---------- (1) chains whose stages differ ---------------------------------------------------------
def chain_val(svec, vs, As, L=1.0):
    G = np.prod([P(v, a, s) for v, a, s in zip(vs, As, svec)])
    B = np.prod([P(-v, a, s) for v, a, s in zip(vs, As, svec)])
    return G - L * B

def joint_opt_formula(vs, As, L=1.0, kind='chain'):
    """Interior first-order solution. Chain: 2 v_i z_i = (S - ln L)/(h + 1) for every stage.
    Disjunctive panel: 2 v_i z_i = s_i - W - ln L with W = (S - h ln L)/(h + 1)."""
    vs, As = np.asarray(vs), np.asarray(As); s_i = 2 * vs * As; S = s_i.sum(); h = len(vs)
    if kind == 'chain': w = np.full(h, (S - np.log(L)) / (h + 1))
    else:
        W = (S - h * np.log(L)) / (h + 1); w = s_i - W - np.log(L)
    return w / (2 * vs * As)          # openness z_i / a_i

def panel_val(svec, vs, As, L=1.0):
    G = 1 - np.prod([1 - P(v, a, s) for v, a, s in zip(vs, As, svec)])
    B = 1 - np.prod([1 - P(-v, a, s) for v, a, s in zip(vs, As, svec)])
    return G - L * B

def check_hetero(ndraw=2000):
    worst_amp, worst_opt, worst_sub, n_int = np.inf, 0.0, 0.0, 0
    for _ in range(ndraw):
        h = rng.integers(2, 6); vs = rng.uniform(0.2, 1.5, h); As = rng.uniform(1.0, 4.0, h)
        L = float(np.exp(rng.uniform(np.log(0.25), np.log(4))))
        s = rng.uniform(0.1, 0.9, h); i = rng.integers(h); d = 0.1
        # (a) a finite shift at stage i: chain ratio = prod_{j != i}(g_j/b_j) * single-stage ratio
        s1 = s.copy(); s1[i] = min(s[i] + d, 0.99)
        G0 = np.prod([P(v, a, x) for v, a, x in zip(vs, As, s)]); B0 = np.prod([P(-v, a, x) for v, a, x in zip(vs, As, s)])
        G1 = np.prod([P(v, a, x) for v, a, x in zip(vs, As, s1)]); B1 = np.prod([P(-v, a, x) for v, a, x in zip(vs, As, s1)])
        gi0, bi0 = gb(vs[i], As[i], s[i]); gi1, bi1 = gb(vs[i], As[i], s1[i])
        worst_amp = min(worst_amp, ((G1 - G0) / (B1 - B0)) / ((gi1 - gi0) / (bi1 - bi0)))
        # (b) joint optimum of a chain equals the closed form when interior
        for kind, fn in (('chain', chain_val), ('panel', panel_val)):
            zf = joint_opt_formula(vs, As, L, kind)
            if np.all((zf > 0.02) & (zf < 0.98)):
                n_int += 1
                res = minimize(lambda x: -fn(x, vs, As, L), zf + rng.uniform(-0.1, 0.1, h),
                               bounds=[(1e-4, 1 - 1e-4)] * h, method='L-BFGS-B', options={'ftol': 1e-14, 'gtol': 1e-12})
                worst_opt = max(worst_opt, float(np.max(np.abs(res.x - zf))))
                # global check on a coarse random search
                best = max(fn(rng.uniform(0.001, 0.999, h), vs, As, L) for _ in range(400))
                assert best <= fn(zf, vs, As, L) + 1e-9
        # (c) substitutes: best response of stage i falls as stage j's openness rises
        j = (i + 1) % h
        def br(sj):
            ss = s.copy(); ss[j] = sj
            return minimize(lambda x: -chain_val(np.r_[ss[:i], x, ss[i + 1:]], vs, As, L), [0.5],
                            bounds=[(1e-4, 1 - 1e-4)], method='L-BFGS-B').x[0]
        worst_sub = max(worst_sub, br(0.6) - br(0.4))
    return worst_amp, worst_opt, worst_sub, n_int

# ---------- (2) a cost per evaluation ----------------------------------------------------------------
def chain_cost_val(svec, e, L=1.0, pi=0.5):
    """pi*G - c(1-pi)B - e * expected evaluations per potential case; c = L*pi/(1-pi)."""
    c = L * pi / (1 - pi); out = 0.0
    for q, wgt in ((V0, pi), (-V0, -c * (1 - pi))):
        p = [float(P(q, A, s)) for s in svec]
        acted = np.prod(p); evals = sum(np.prod(p[:m]) for m in range(len(p)))
        out += wgt * acted
        out -= e * (pi if q > 0 else 1 - pi) * evals
    return out

def seqpanel_cost_val(svec, e, L=1.0, pi=0.5):
    """Evaluators consulted in turn until one approves (a disjunctive panel run in sequence)."""
    c = L * pi / (1 - pi); out = 0.0
    for q, wgt in ((V0, pi), (-V0, -c * (1 - pi))):
        p = [float(P(q, A, s)) for s in svec]
        rej = np.prod([1 - x for x in p]); evals = sum(np.prod([1 - x for x in p[:m]]) for m in range(len(p)))
        out += wgt * (1 - rej)
        out -= e * (pi if q > 0 else 1 - pi) * evals
    return out

def opt_stages(fn, e, h=3, L=1.0):
    best = None
    for x0 in (np.full(h, 0.5), np.full(h, 0.75), np.full(h, 0.25)):
        r = minimize(lambda x: -fn(x, e, L), x0, bounds=[(1e-4, 0.999)] * h, method='L-BFGS-B',
                     options={'ftol': 1e-14, 'gtol': 1e-12})
        if best is None or r.fun < best.fun: best = r
    return best.x, -best.fun

# ---------- (3) diagnostic predictions for a single evaluator ----------------------------------------
def diag_row(vg, vb, a, s):
    g, b = gb_pair(vg, vb, a, s)
    return dict(g=g, b=b, up_g=float(ET_up(abs(vg), a, s)), up_b=float(ET_up(abs(vb), a, s)),
                lo_g=float(ET_lo(abs(vg), a, s)), lo_b=float(ET_lo(abs(vb), a, s)))
def gb_pair(vg, vb, a, s): return float(P(vg, a, s)), float(P(vb, a, s))

def diagnostics(s=S0, target_b=None):
    b0 = float(P(-V0, A, s)); tgt = float(P(-V0, A, s + 0.06)) if target_b is None else target_b
    s_open = brentq(lambda x: float(P(-V0, A, x)) - tgt, s, 0.99)
    d = brentq(lambda d: float(P(-V0 + d, A, s)) - tgt, 0, 3)
    k = brentq(lambda k: float(P(-V0, A * (1 - k), s)) - tgt, 0, 0.99)
    rows = {'Baseline': diag_row(V0, -V0, A, s), 'Openness': diag_row(V0, -V0, A, s_open),
            'Interpretation': diag_row(V0 + d, -V0 + d, A, s), 'Caution': diag_row(V0, -V0, A * (1 - k), s)}
    return rows, dict(s_open=s_open, delta=d, kappa=k, b0=b0, tgt=tgt)

# ---------- (4) a policy that moves several parameters at once --------------------------------------
def multi_param(L=1.0):
    """Chain of three at openness .632. Policy raises senders' (stage 1) openness to .732 and may lower
    receivers' (stages 2-3) discernment by a fraction d through overload. Value per 100 potential cases."""
    def V(s1, d):
        vs = [V0, V0 * (1 - d), V0 * (1 - d)]; ss = [s1, S0, S0]
        G = np.prod([P(v, A, x) for v, x in zip(vs, ss)]); B = np.prod([P(-v, A, x) for v, x in zip(vs, ss)])
        return 100 * (0.5 * G - L * 0.5 * B)
    base = V(S0, 0); open_only = V(S1, 0) - base
    dstar = brentq(lambda d: V(S1, d) - base, 0, 0.5)
    return base, open_only, dstar, V(S0, 0.05) - base, V(S1, 0.05) - base

if __name__ == '__main__':
    wa, wo, ws, ni = check_hetero()
    print(f'(1) stages differ: min(chain ratio / stage ratio) = {wa:.4f} (>=1); '
          f'max |numerical - closed-form joint optimum| = {wo:.2e} over {ni} interior cases; '
          f'max increase of best response when another stage opens = {ws:.2e} (<=0)')
    As = [2.5, 2.5, 2.5]
    print('    example chain, v = 0.6/0.75/0.9: openness', np.round(joint_opt_formula([0.6, 0.75, 0.9], As), 4),
          '| disjunctive panel', np.round(joint_opt_formula([0.6, 0.75, 0.9], As, kind='panel'), 4))
    print('(2) cost per evaluation, L = 1 (openness by stage, value per 100)')
    for e in (0, 0.02, 0.05, 0.1):
        x, v = opt_stages(chain_cost_val, e); y, w = opt_stages(seqpanel_cost_val, e)
        print(f'    e={e}: chain3 {np.round(x, 4)} V={100*v:.2f} | sequential panel3 {np.round(y, 3)} V={100*w:.2f}')
    fine = np.linspace(0.001, 0.979, 979); one = optimum(lambda s: structure(s, 1, 1), grid=fine)[1]
    for h in (2, 3, 4, 6, 8):
        o, v = optimum(lambda s: chain_momentum(h, s, 'bayes'), grid=fine); oi, vi = optimum(lambda s: chain_momentum(h, s), grid=fine)
        print(f'(2b) updating, chain of {h}: optimum {o:.3f} (independent {oi:.3f}); share of independent gain retained {(v - one) / (vi - one):.3f}')
    rows, par = diagnostics()
    print('(3) diagnostics', {k: round(v, 3) for k, v in par.items()})
    for k, r in rows.items(): print('   ', k, {kk: round(vv, 3) for kk, vv in r.items()})
    base, oo, dstar, d5_only, both = multi_param()
    print(f'(4) chain3 base value {base:.2f}; sender openness .632->.732 adds {oo:.2f}; break-even receiver '
          f'discernment loss {100*dstar:.1f}%; 5% loss alone {d5_only:.2f}; both {both:.2f}')
