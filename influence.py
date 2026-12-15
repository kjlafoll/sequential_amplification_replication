"""Momentum (social influence) in the diffusion model through three channels.
Chains: evaluator i has observed i-1 prior approvals. Panels and majority groups: evaluators after the first
observe the first evaluator's verdict and move toward it.
Channels: 'open' shifts the starting point (openness) by lam per observed approval (toward the verdict);
'interp' shifts the drift rate by delta toward the observed verdict; 'caut' shrinks the threshold separation by
the factor (1 - kappa) per observed approval, holding openness z/a fixed."""
import numpy as np
from math import comb
A, V0 = 2.5, 0.75
CAP = 0.98
def P(v, a, s):
    """Probability of reaching the upper threshold, drift v, separation a, start s*a."""
    s = np.clip(s, 1e-9, 1 - 1e-9)
    if abs(v) < 1e-12: return s
    return np.expm1(-2 * v * s * a) / np.expm1(-2 * v * a)
def params(chan, m, s, v, a, x):
    """Parameters after observing m verdicts in direction x (+1 approve, -1 reject)."""
    if chan == 'open': return v, a, np.clip(s + x * m * x_strength['open'], 1 - CAP, CAP)
    if chan == 'interp': return v + x * m * x_strength['interp'], a, s
    if chan == 'caut': return v, a * (1 - x_strength['caut']) ** m, s
    return v, a, s
x_strength = {'open': 0.0, 'interp': 0.0, 'caut': 0.0}
def chain(h, s, chan=None, k=0.0, v0=V0, a=A):
    """Return (G, B): probability that a good / bad case is approved by all h evaluators."""
    out = []
    for v in (v0, -v0):
        p = 1.0
        for i in range(h):
            x_strength.update({chan: k} if chan else {})
            vv, aa, ss = params(chan, i, s, v, a, +1) if chan else (v, a, s)
            p *= P(vv, aa, ss)
        out.append(p)
    return tuple(out)
def group(n, kreq, s, chan=None, k=0.0, v0=V0, a=A):
    """k-of-n rule; evaluators after the first observe the first verdict. Return (G, B)."""
    out = []
    for v in (v0, -v0):
        q = P(v, a, s)
        if chan:
            x_strength.update({chan: k})
            q1 = P(*params(chan, 1, s, v, a, +1)); q0 = P(*params(chan, 1, s, v, a, -1))
        else: q1 = q0 = q
        def atleast(r, need, m): return sum(comb(m, j) * r ** j * (1 - r) ** (m - j) for j in range(max(need, 0), m + 1))
        out.append(q * atleast(q1, kreq - 1, n - 1) + (1 - q) * atleast(q0, kreq, n - 1))
    return tuple(out)
def value(G, B, pi=0.5): return pi * G - (1 - pi) * B
def optimum(fn, pi=0.5, grid=np.linspace(0.005, 0.97, 1940)):
    vals = [value(*fn(s), pi) for s in grid]; i = int(np.argmax(vals)); return grid[i], vals[i]
def calibrate(target_b2_shift=0.06, s=0.632):
    """Strengths for 'interp' and 'caut' that raise a bad case's approval probability at the second
    evaluator of a chain by the same amount as an openness shift of target_b2_shift."""
    from scipy.optimize import brentq
    tgt = P(-V0, A, s + target_b2_shift)
    d = brentq(lambda d: P(-V0 + d, A, s) - tgt, 0, 5)
    kc = brentq(lambda kk: P(-V0, A * (1 - kk), s) - tgt, 0, 0.999)
    return d, kc
if __name__ == '__main__':
    for lam in (0.03, 0.06):
        d, kc = calibrate(lam); print('lam', lam, 'delta', round(d, 3), 'kappa', round(kc, 3))
