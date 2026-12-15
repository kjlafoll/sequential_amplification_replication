"""Core calculations for 'Sequential Amplification'. All results are analytic or exact numerical
(closed forms, finite sums, Gauss-Hermite quadrature). No Monte Carlo is used.
Units: unit diffusion noise; drift +v0 for a good case, -v0 for a bad case; thresholds at 0 and a;
openness s = z/a."""
import numpy as np
from math import comb
V0, A = 0.75, 2.5
S0, S1 = 0.632, 0.732          # illustrative policy: openness .632 -> .732
GH_N = 60                       # Gauss-Hermite nodes (precision checked in precision.py)
_x, _w = np.polynomial.hermite_e.hermegauss(GH_N); _w = _w / _w.sum()   # standard normal nodes/weights

def P(v, a, s):
    """Probability of reaching the acting threshold (Equation A1), numerically stable for large |v|."""
    s = np.clip(s, 1e-12, 1 - 1e-12); v = np.asarray(v, float)
    small = np.abs(v) < 1e-10; vv = np.where(small, 1.0, v); z = s * a
    pos = vv > 0
    # v > 0: (1 - e^{-2vz}) / (1 - e^{-2va}); v < 0: (e^{2|v|z} - 1)/(e^{2|v|a} - 1) = e^{-2|v|(a-z)} (1 - e^{-2|v|z}) / (1 - e^{-2|v|a})
    w = np.abs(vv)
    num = -np.expm1(-2 * w * z); den = -np.expm1(-2 * w * a)
    out_pos = num / den
    out_neg = np.exp(-2 * w * (a - z)) * num / den
    out = np.where(pos, out_pos, out_neg)
    return np.where(small, s, out)

def ET(v, a, s, t0=0.0):
    """Expected decision time (Equation A9)."""
    return t0 + (a * P(v, a, s) - s * a) / v

def ET_up(v, a, s):
    z = s * a; return (a / np.tanh(v * a) - z / np.tanh(v * z)) / v

def ET_lo(v, a, s):
    z = s * a; return (a / np.tanh(v * a) - (a - z) / np.tanh(v * (a - z))) / v

def value(G, B, pi=0.5, c=1.0):
    """General objective: pi*G - c*(1-pi)*B (Equation 2)."""
    return pi * G - c * (1 - pi) * B

def L_of(pi, c): return c * (1 - pi) / pi

def zstar(k, n, L=1.0, v0a=V0 * A):
    """Optimal openness for k-of-n independent evaluators (Equation 5), clipped to [0, 1]."""
    return float(np.clip((k - np.log(L) / (2 * v0a)) / (n + 1), 0, 1))

def kofn(p, k, n):
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))

def structure(s, k, n, v0=V0, a=A):
    """(G, B) for k-of-n independent evaluators with common openness s."""
    return kofn(P(v0, a, s), k, n), kofn(P(-v0, a, s), k, n)

# ---- where a policy acts: gate-specific openness in a chain --------------------------------
def chain_gates(svec, v0=V0, a=A):
    G = np.prod([P(v0, a, s) for s in svec]); B = np.prod([P(-v0, a, s) for s in svec]); return G, B

def best_response_gate(h, s_others_sum, L=1.0, v0a=V0 * A):
    """Optimal openness of one gate in a chain of h given the summed openness of the other gates."""
    return float(np.clip((h - s_others_sum) / 2 - np.log(L) / (4 * v0a), 0, 1))

# ---- routing: second chance at gate 1 that rejoins the chain, or bypass straight to action --------
def chain_with_route(h, s, r, kind, s_alt=None, v0=V0, a=A):
    """r = probability a case rejected at gate 1 is taken to an alternative evaluator.
    kind='rejoin': alternative evaluator replaces gate 1 and the case continues through gates 2..h.
    kind='bypass': alternative evaluator decides alone and the organization acts on approval."""
    s_alt = s if s_alt is None else s_alt
    out = []
    for v in (v0, -v0):
        p = P(v, a, s); q = P(v, a, s_alt); down = p ** (h - 1)
        if kind == 'rejoin': out.append((p + (1 - p) * r * q) * down)
        else: out.append(p * down + (1 - p) * r * q)
    return tuple(out)

# ---- shared evidence: case-level common drift component -----------------------------------------
def gb_shared_conditional(eta, rho, s, v0=V0, a=A):
    """For each common-component node c, average pass probability over the idiosyncratic component.
    Drift for evaluator i on a case of quality q: q*v0 + c + e_i, c ~ N(0, rho*eta^2), e_i ~ N(0, (1-rho)*eta^2).
    Returns arrays (pg[c], pb[c]) and weights over c."""
    sc, se = np.sqrt(rho) * eta, np.sqrt(1 - rho) * eta
    out = []
    for q in (1, -1):
        v = q * v0 + sc * _x[:, None] + se * _x[None, :]
        out.append((P(v, a, s) * _w[None, :]).sum(axis=1))
    return out[0], out[1], _w

def structure_shared(s, k, n, eta, rho, v0=V0, a=A):
    pg, pb, w = gb_shared_conditional(eta, rho, s, v0, a)
    G = sum(wi * kofn(p, k, n) for wi, p in zip(w, pg)); B = sum(wi * kofn(p, k, n) for wi, p in zip(w, pb))
    return G, B

def optimum(fn, pi=0.5, c=1.0, grid=np.linspace(0.001, 0.999, 333)):
    vals = np.array([value(*fn(s), pi, c) for s in grid]); i = int(np.argmax(vals))
    # refine
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    g2 = np.linspace(lo, hi, 201); v2 = np.array([value(*fn(s), pi, c) for s in g2]); j = int(np.argmax(v2))
    return g2[j], v2[j]

def ratio(fn, s0=S0, s1=S1):
    G0, B0 = fn(s0); G1, B1 = fn(s1); return (G1 - G0) / (B1 - B0)

# ---- shared evidence, calibrated: drift q*mu + c, c ~ N(0, sc^2) common to all evaluators of a case.
# mu is recalibrated so that a neutral single evaluator's accuracy stays at its baseline value,
# which holds each evaluator's own behavior fixed while dependence rises.
from scipy.optimize import brentq
ACC0 = float(P(V0, A, 0.5))

# dense quadrature over the common component (accurate when pass probabilities are steep in c)
_cz = np.linspace(-9, 9, 6001); _cw = np.exp(-_cz ** 2 / 2); _cw = _cw / _cw.sum()

from functools import lru_cache
@lru_cache(maxsize=None)
def mu_for(sc, a=A, acc=None):
    acc = ACC0 if acc is None else acc
    if sc == 0: return np.log(acc / (1 - acc)) / a
    return brentq(lambda m: float((P(m + sc * _cz, a, 0.5) * _cw).sum()) - acc, 1e-6, 200)

def pass_nodes(sc, s, a=A):
    mu = mu_for(sc, a)
    return P(mu + sc * _cz, a, s), P(-mu + sc * _cz, a, s)

def structure_common(s, k, n, sc, a=A):
    pg, pb = pass_nodes(sc, s, a)
    return float((_cw * kofn(pg, k, n)).sum()), float((_cw * kofn(pb, k, n)).sum())

def verdict_corr(sc, s=0.5, a=A):
    """Correlation between two evaluators' verdicts on the same bad case (phi coefficient)."""
    _, pb = pass_nodes(sc, s, a); m = float((_cw * pb).sum()); m2 = float((_cw * pb ** 2).sum())
    return (m2 - m * m) / (m * (1 - m))

# ---- momentum channels (observed verdicts) --------------------------------------------------------
CAP = 0.98
def chain_momentum(h, s, chan=None, k=0.0, v0=V0, a=A):
    """Evaluator i has observed i-1 approvals. chan: 'open' (openness +k per approval, capped),
    'interp' (drift +k per approval for good and bad cases alike), 'caut' (separation *(1-k) per approval),
    'bayes' (openness rises by ln(g_j/b_j)/(4 v0 a) per observed approval, the shift that maximizes the value of the evaluator's own decision when he or she treats it as final)."""
    G = B = 1.0; prior = 0.0
    for i in range(h):
        vg, vb, aa, ss = v0, -v0, a, s
        if chan == 'open': ss = min(s + k * i, CAP)
        elif chan == 'interp': vg, vb = v0 + k * i, -v0 + k * i
        elif chan == 'caut': aa = a * (1 - k) ** i
        elif chan == 'bayes': ss = min(s + prior / (4 * v0 * a), CAP)
        g, b = float(P(vg, aa, ss)), float(P(vb, aa, ss))
        G *= g; B *= b; prior += np.log(g / b)
    return G, B

# ---- evaluators who differ: averaged pass probabilities by tensor Gauss-Hermite quadrature ------------
def gb_hetero(s, sd_v=0.30, sd_a=0.20, sd_s=0.05, nodes=40, vpts=4001, v0=V0, a=A):
    """Average pass probabilities when evaluators differ. Discernment is integrated on a dense grid
    (the bound at 0.05 creates a kink); caution and openness by Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(nodes); w = w / w.sum()
    zv = np.linspace(-8, 8, vpts); wv = np.exp(-zv ** 2 / 2); wv = wv / wv.sum()
    v = np.clip(v0 + sd_v * zv, 0.05, None)[:, None, None]
    aa = np.clip(a + sd_a * x, 0.5, None)[None, :, None]
    ss = np.clip(s + sd_s * x, 0.02, 0.98)[None, None, :]
    W = wv[:, None, None] * w[None, :, None] * w[None, None, :]
    return float((W * P(v, aa, ss)).sum()), float((W * P(-v, aa, ss)).sum())

# ---- deadlines (go/no-go): probability of reaching the acting threshold before T, exact series ----------
import math
def p_upper_by(T, v, a, s, K=400):
    """Probability of reaching the acting threshold before T: P(act) minus the tail of the
    Navarro & Fuss (2009) large-time series for the first-passage density, which converges exponentially."""
    z = s * a; vp, zp = -v, a - z
    k = np.arange(1, K + 1)
    lam = vp * vp / 2 + (k * math.pi) ** 2 / (2 * a * a)
    tail = (math.pi / (a * a)) * math.exp(-vp * zp) * (k * np.sin(k * math.pi * zp / a) * np.exp(-lam * T) / lam).sum()
    return float(P(v, a, s)) - float(tail)

# ---- shared evidence with individual discernment held fixed (alternative normalization) ---------------
def structure_common_fixed(s, k, n, sc, v0=V0, a=A):
    pg = P(v0 + sc * _cz, a, s); pb = P(-v0 + sc * _cz, a, s)
    return float((_cw * kofn(pg, k, n)).sum()), float((_cw * kofn(pb, k, n)).sum())

def verdict_corr_fixed(sc, s=0.5, v0=V0, a=A):
    pb = P(-v0 + sc * _cz, a, s); m = float((_cw * pb).sum()); m2 = float((_cw * pb ** 2).sum())
    return (m2 - m * m) / (m * (1 - m))

def neutral_accuracy_fixed(sc, v0=V0, a=A):
    return float((_cw * P(v0 + sc * _cz, a, 0.5)).sum())
