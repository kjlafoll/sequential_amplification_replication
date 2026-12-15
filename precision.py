"""Precision checks: doubling quadrature nodes, integration points, and series terms."""
import numpy as np
import core
from core import *
worst = 0.0
# evaluators who differ: double the grid points for discernment and the quadrature nodes for caution and openness
for s in (S0, S1):
    a = np.array(gb_hetero(s)); b = np.array(gb_hetero(s, nodes=80, vpts=8001)); worst = max(worst, np.abs(a - b).max())
print('heterogeneity default vs doubled', worst)
# shared evidence: 6,001 vs 12,001 points
w1 = 0.0
for sc in (0.5, 1.0, 2.0, 4.0, 8.0):
    for s in (0.25, 0.5, 0.75):
        r1 = np.array(structure_common(s, 3, 3, sc)); r1b = np.array(structure_common(s, 1, 3, sc))
        core._cz = np.linspace(-9, 9, 12001); core._cw = np.exp(-core._cz ** 2 / 2); core._cw /= core._cw.sum(); core.mu_for.cache_clear()
        r2 = np.array(structure_common(s, 3, 3, sc)); r2b = np.array(structure_common(s, 1, 3, sc))
        core._cz = np.linspace(-9, 9, 6001); core._cw = np.exp(-core._cz ** 2 / 2); core._cw /= core._cw.sum(); core.mu_for.cache_clear()
        w1 = max(w1, np.abs(r1 - r2).max(), np.abs(r1b - r2b).max())
print('shared evidence 6001 vs 12001 points', w1)
# deadline series: 400 vs 800 terms
w2 = max(abs(p_upper_by(T, v, A, s, K=400) - p_upper_by(T, v, A, s, K=800)) for T in (1.5, 3) for v in (V0, -V0) for s in (S0, S1))
print('deadline series 400 vs 800 terms', w2)
