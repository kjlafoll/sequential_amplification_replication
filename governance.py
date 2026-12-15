"""Governing reviewers' criteria, capacity responses, robustness, and the voice boundary case.
(1) Reviewers informed about downstream screening (perceived screening factor k).
(2) Audit-calibrated operating-point targets versus approval-rate quotas.
(3) Four responses to a binding review-time budget: lower caution, ration at random, re-optimize, queue.
(4) Asymmetric drift rates and continuous case quality.
(5) Voice as a boundary case: sender and manager who share evidence."""
from core import *
import numpy as np
from scipy.optimize import brentq, minimize_scalar
import design as D

gb = D.gb
def chain_val(svec, L=1.0, v=None, a=A):
    v = [V0] * len(svec) if v is None else v
    G = np.prod([P(vi, a, s) for vi, s in zip(v, svec)]); B = np.prod([P(-vi, a, s) for vi, s in zip(v, svec)])
    return 100 * (0.5 * G - 0.5 * L * B)

# ---------- (1) informed reviewers ------------------------------------------------------------------------------
def informed_chain(h, k, L=1.0, iters=400):
    """Filtered review; each reviewer decides as if final, updates on arrival, and discounts the cost of a false
    approval by the perceived downstream screening (prod_{j>i} b_j/g_j)^k. k = 0: final decider; k = 1: Equation 6."""
    s = np.full(h, 0.5)
    for _ in range(iters):
        g = np.array([gb(x)[0] for x in s]); b = np.array([gb(x)[1] for x in s]); new = s.copy()
        for i in range(h):
            odds = np.prod(g[:i] / b[:i]); ci = L * np.prod(b[i + 1:] / g[i + 1:]) ** k
            new[i] = D.s_single(ci / odds)
        if np.max(np.abs(new - s)) < 1e-12: break
        s = 0.5 * s + 0.5 * new
    return s, chain_val(s, L)

# ---------- (2) standards -----------------------------------------------------------------------------------------
def quota_chain(s_first, quotas, L=1.0):
    """Stages 2..h hold their raw approval rate among arriving cases at the quota by adjusting response bias."""
    pg, pb = 0.5 * gb(s_first)[0], 0.5 * gb(s_first)[1]; s_out = [s_first]
    for q in quotas:
        f = lambda s: (pg * float(P(V0, A, s)) + pb * float(P(-V0, A, s))) / (pg + pb) - q
        s = brentq(f, 1e-6, 1 - 1e-6); s_out.append(s)
        pg *= float(P(V0, A, s)); pb *= float(P(-V0, A, s))
    return s_out, 100 * (pg - L * pb)

def standards_example(L=1.0):
    base = [S0, S0, S0]
    pg, pb = 0.5 * gb(S0)[0], 0.5 * gb(S0)[1]; quotas = []
    for _ in range(2):
        quotas.append((pg * gb(S0)[0] + pb * gb(S0)[1]) / (pg + pb)); pg *= gb(S0)[0]; pb *= gb(S0)[1]
    v0 = chain_val(base, L); v_target = chain_val([S1, S0, S0], L)
    s_q, v_q = quota_chain(S1, quotas, L)
    return v0, v_target - v0, v_q - v0, s_q, quotas

# ---------- (3) capacity responses --------------------------------------------------------------------------------
def receivers_use(t0):
    flow_g, flow_b = 0.5 * gb(S0)[0], 0.5 * gb(S0)[1]; use = []
    for _ in range(2):
        vol = flow_g + flow_b; use.append(vol * D.mean_time(V0, A, S0, flow_g / vol, t0)); flow_g *= gb(S0)[0]; flow_b *= gb(S0)[1]
    return use

def ration(s1, budget, t0, L=1.0):
    """Receivers evaluate a random fraction of arriving cases that fits the budget; the rest are dropped."""
    flow_g, flow_b = 0.5 * gb(s1)[0], 0.5 * gb(s1)[1]; fr = []
    for _ in range(2):
        vol = flow_g + flow_b; t = vol * D.mean_time(V0, A, S0, flow_g / vol, t0); f = min(1.0, budget / t); fr.append(f)
        flow_g *= f * gb(S0)[0]; flow_b *= f * gb(S0)[1]
    return 100 * (flow_g - L * flow_b), fr

def capacity_table(t0, slacks=(0.0, 0.05, 0.10, 0.15, 0.20)):
    use = receivers_use(t0); rows = []
    for sl in slacks:
        bud = max(use) * (1 + sl)
        c = D.chain3_budget(S1, bud, t0, 'caution')[0] - D.chain3_budget(S0, bud, t0, 'caution')[0]
        r = ration(S1, bud, t0)[0] - ration(S0, bud, t0)[0]
        o = D.chain3_budget(S1, bud, t0, 'optimal')[0] - D.chain3_budget(S0, bud, t0, 'optimal')[0]
        rho0 = 1 / (1 + sl)                              # utilization of the busier receiver at baseline
        flow0 = 0.5 * sum(gb(S0)); flow1 = 0.5 * sum(gb(S1))
        g0, b0 = gb(S0); g1, b1 = gb(S1)
        t_0 = D.mean_time(V0, A, S0, 0.5 * g0 / flow0, t0); t_1 = D.mean_time(V0, A, S0, 0.5 * g1 / flow1, t0)
        rho1 = rho0 * (flow1 * t_1) / (flow0 * t_0)
        wq = lambda r: r / (1 - r) if r < 1 else np.inf   # M/M/1 mean wait, in mean review times
        rows.append((sl, c, r, o, rho0, rho1, wq(rho0), wq(rho1)))
    return rows

# ---------- (4) robustness --------------------------------------------------------------------------------------
def asymmetric(vg, vb, L=1.0):
    def GB(s, k, n): return kofn(float(P(vg, A, s)), k, n), kofn(float(P(-vb, A, s)), k, n)
    opt = {}
    for lab, (k, n) in {'one': (1, 1), 'chain3': (3, 3), 'panel3': (1, 3), 'maj3': (2, 3)}.items():
        r = minimize_scalar(lambda s: -(0.5 * GB(s, k, n)[0] - 0.5 * L * GB(s, k, n)[1]), bounds=(1e-4, 1 - 1e-4), method='bounded')
        opt[lab] = r.x
    rat = {}
    for h in (1, 2, 3, 6):
        G0, B0 = GB(S0, h, h); G1, B1 = GB(S1, h, h); rat[f'chain{h}'] = (G1 - G0) / (B1 - B0)
    for n in (2, 3):
        G0, B0 = GB(S0, 1, n); G1, B1 = GB(S1, 1, n); rat[f'panel{n}'] = (G1 - G0) / (B1 - B0)
    return opt, rat

MZ = np.linspace(-6, 6, 2401); MW = np.exp(-MZ ** 2 / 2); MW /= MW.sum()
def continuous(beta=0.75 / 0.8, L=1.0):
    """Merit m ~ N(0, 1); drift beta * m; the value of acting on a case is m (benefits and costs symmetric when L = 1,
    costs scaled by L for m < 0). Good cases are those with m > 0."""
    p = lambda s: P(beta * MZ, A, s)
    w = np.where(MZ > 0, MZ, L * MZ)
    def val(s, k, n): return 100 * float((MW * w * kofn(p(s), k, n)).sum())
    opt = {lab: minimize_scalar(lambda s: -val(s, k, n), bounds=(1e-4, 1 - 1e-4), method='bounded').x
           for lab, (k, n) in {'one': (1, 1), 'chain3': (3, 3), 'panel3': (1, 3), 'maj3': (2, 3)}.items()}
    def added(k, n):
        d = kofn(p(S1), k, n) - kofn(p(S0), k, n)
        return float((MW * d * (MZ > 0)).sum()) / float((MW * d * (MZ < 0)).sum())
    rat = {'one': added(1, 1), 'chain2': added(2, 2), 'chain3': added(3, 3), 'chain6': added(6, 6), 'panel2': added(1, 2), 'panel3': added(1, 3)}
    acc = float((MW * np.where(MZ > 0, p(0.5), 1 - p(0.5))).sum())
    return opt, rat, acc

# ---------- (5) voice with shared evidence ----------------------------------------------------------------------
def chain_shared(svec, sc, L=1.0):
    """Stage-specific response biases under a common drift component (accuracy held at 87 percent)."""
    import core as C
    mu = mu_for(sc); G = np.ones_like(C._cz); B = np.ones_like(C._cz)
    for s in svec:
        G = G * P(mu + sc * C._cz, A, s); B = B * P(-mu + sc * C._cz, A, s)
    w = C._cw
    return 100 * (0.5 * float((w * G).sum()) - 0.5 * L * float((w * B).sum()))

def voice_gain_retained(sc_list):
    """Value a chain of two adds over a single reviewer (each at its optimum) by correlation."""
    out = []
    fine = np.linspace(0.001, 0.999, 999)
    for sc in sc_list:
        one = 100 * optimum(lambda s: structure_common(s, 1, 1, sc), grid=fine)[1]
        two = 100 * optimum(lambda s: structure_common(s, 2, 2, sc), grid=fine)[1]
        out.append((verdict_corr(sc), two - one))
    return out

if __name__ == '__main__':
    print('(1) Informed reviewers, filtered review, L = 1: value by perceived downstream screening factor k')
    for h in (3, 5):
        print(f'  chain of {h}:', ' '.join(f'k={k}: {informed_chain(h, k)[1]:.2f}' for k in (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)))
    print('(2) Standards, chain of three at .632; sender shift to .732')
    v0, dt, dq, s_q, q = standards_example()
    print(f'  baseline value {v0:.2f}; audit-calibrated operating-point targets: change {dt:+.2f}; approval-rate quotas {np.round(q, 3)}: change {dq:+.2f}, '
          f'receivers move to {np.round(s_q[1:], 3)}')
    print('(2b) Starting at the optimum (.75 at every stage), sender deviates; receivers hold targets, follow quotas, or re-optimize')
    from scipy.optimize import minimize
    for s1 in (0.65, 0.85):
        base = [0.75] * 3; v0 = chain_val(base)
        pg, pb = 0.5 * gb(0.75)[0], 0.5 * gb(0.75)[1]; q = []
        for _ in range(2): g, b = gb(0.75); q.append((pg * g + pb * b) / (pg + pb)); pg *= g; pb *= b
        s_q, v_q = quota_chain(s1, q)
        r = minimize(lambda x: -chain_val([s1, x[0], x[1]]), [0.75, 0.75], bounds=[(1e-3, .999)] * 2)
        print(f'  sender {s1}: targets {chain_val([s1, .75, .75]) - v0:+.2f} | quotas {v_q - v0:+.2f} (receivers {np.round(s_q[1:], 3)}) | re-optimized {-r.fun - v0:+.2f} (receivers {np.round(r.x, 3)})')
    print('(3) Capacity responses (chain of three; sender shift .632 -> .732)')
    for t0 in (0.0, 0.3):
        print(f'  non-decision time {t0}')
        for sl, c, r, o, rho0, rho1, w0, w1 in capacity_table(t0):
            print(f'    spare {sl:.2f}: lower caution {c:+.2f} | ration {r:+.2f} | re-optimize {o:+.2f} | queue: decisions {0.97:+.2f}, '
                  f'utilization {rho0:.3f}->{rho1:.3f}, mean wait {w0:.1f}->{w1:.1f} review times')
    print('(4a) Asymmetric drift rates (mean 0.75)')
    for vg, vb in ((0.9, 0.6), (0.6, 0.9)):
        opt, rat = asymmetric(vg, vb)
        print(f'  v_good {vg}, |v_bad| {vb}: optima', {k: round(v, 3) for k, v in opt.items()}, 'ratios', {k: round(v, 3) for k, v in rat.items()})
    opt, rat, acc = continuous()
    print(f'(4b) Continuous merit (neutral accuracy {acc:.3f}): optima', {k: round(v, 3) for k, v in opt.items()}, 'ratios', {k: round(v, 3) for k, v in rat.items()})
    print('(5) Value a chain of two adds over one reviewer, by correlation (accuracy 87%)')
    for corr, gain in voice_gain_retained([0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]): print(f'  corr {corr:.2f}: gain {gain:.2f}')
