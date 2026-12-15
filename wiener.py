"""First-passage-time densities of the diffusion model (Navarro & Fuss, 2009), with normally distributed
drift variability sv across trials (closed form; e.g., Blurton, Kesselmeier, & Gondan, 2012).
Thresholds at 0 (let the case drop) and a (act); starting point z = w*a; unit diffusion noise."""
import numpy as np

_KS = np.arange(-8, 9)            # small-time series terms
_KL = np.arange(1, 31)            # large-time series terms

def f0(u, w):
    """Density of reaching the lower threshold at standardized time u for a = 1, drift 0, start w."""
    u = np.asarray(u, float); out = np.empty_like(u)
    small = u < 1.0
    us = u[small]
    if us.size:
        k = _KS[:, None]
        out[small] = ((w + 2 * k) * np.exp(-(w + 2 * k) ** 2 / (2 * us[None, :]))).sum(0) / np.sqrt(2 * np.pi * us ** 3)
    ul = u[~small]
    if ul.size:
        k = _KL[:, None]
        out[~small] = np.pi * (k * np.exp(-k ** 2 * np.pi ** 2 * ul[None, :] / 2) * np.sin(k * np.pi * w)).sum(0)
    return np.maximum(out, 0.0)

def dens_lower(t, v, a, w, sv=0.0):
    """Density of letting the case drop at decision time t (excluding non-decision time)."""
    t = np.asarray(t, float); z = w * a
    expo = ((sv * z) ** 2 - 2 * v * z - v ** 2 * t) / (2 * (1 + sv ** 2 * t))
    return np.exp(expo) / np.sqrt(1 + sv ** 2 * t) * f0(t / a ** 2, w) / a ** 2

def dens_upper(t, v, a, w, sv=0.0):
    """Density of acting at decision time t."""
    return dens_lower(t, -v, a, 1 - w, sv)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)

def _nodes(T, a):
    """Composite Gauss-Legendre nodes on [0, T], with panels refined near zero (in units of a^2)."""
    edges = np.unique(np.clip(np.r_[0, a * a * np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4]), T], 0, T))
    xs, ws = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        xs.append(lo + 0.5 * (hi - lo) * (_GL_X + 1)); ws.append(0.5 * (hi - lo) * _GL_W)
    return np.concatenate(xs), np.concatenate(ws)

def cdf_both(T, v, a, w, sv=0.0):
    """Probability of acting and of dropping before decision time T."""
    if T <= 0: return 0.0, 0.0
    x, wt = _nodes(T, a); x = np.maximum(x, 1e-9)
    return float((wt * dens_upper(x, v, a, w, sv)).sum()), float((wt * dens_lower(x, v, a, w, sv)).sum())

if __name__ == '__main__':
    from core import P
    for v, a, w in [(0.75, 2.5, 0.632), (-0.75, 2.5, 0.632), (1.5, 1.2, 0.3)]:
        up, lo = cdf_both(60.0, v, a, w)
        print(v, a, w, 'integral up', round(up, 6), 'P(act)', round(float(P(v, a, w)), 6), 'total', round(up + lo, 6))
    # drift variability: compare with numerical integration over drift
    zz = np.linspace(-6, 6, 401); ww = np.exp(-zz ** 2 / 2); ww /= ww.sum()
    t = np.array([0.3, 0.8, 1.5, 3.0])
    num = sum(wi * dens_upper(t, 0.75 + 0.5 * zi, 2.5, 0.6) for zi, wi in zip(zz, ww))
    print('sv check', np.round(num, 6), np.round(dens_upper(t, 0.75, 2.5, 0.6, 0.5), 6))
