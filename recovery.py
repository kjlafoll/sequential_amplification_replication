"""Parameter recovery for the decision-time diagnostics (Online Supplement, Section S3).
A within-evaluator manipulation changes one parameter: the starting point (response bias, 'Z'), the drift
criterion (interpretation, 'D'), or the threshold separation (caution, 'A'), with sizes that raise the approval
of bad cases from .234 to .299 at baseline (Table 2 and Online Supplement S3). Data are simulated (Euler, dt = .001) and each evaluator's
data are fitted by maximum likelihood with each of the three models; the model with the highest likelihood is
selected (the models have equal numbers of parameters). Group-level selection sums log-likelihoods over 20
evaluators. Scenarios:
  clean      no trial-to-trial variability, no deadline, single stage
  realistic  drift variability sv = .5 across cases, starting-point variability (uniform, width .1 of a),
             non-decision-time variability (uniform, width .2), deadline at total time 3.5 (censored)
  selected   realistic, and the evaluator is a second-stage reviewer who sees only cases a first-stage
             reviewer approved, with each case's drift deviation shared by both reviewers
Fitted models ignore starting-point and non-decision-time variability and selection (they are misspecified in
the realistic and selected scenarios) and include a 2 percent uniform contaminant process.
This is the only part of the project that uses Monte Carlo simulation."""
import numpy as np, sys, time, json, os
from multiprocessing import Pool
from scipy.optimize import minimize
from wiener import dens_upper, dens_lower, cdf_both

V0, A0, W0 = 0.75, 2.5, 0.632
SHIFT = {'Z': 0.06, 'D': 0.15445348692095834, 'A': np.log(1 - 0.20593798256127888)}
EPS, TMAX, DEADLINE = 0.02, 8.0, 3.5
MS = (25, 50, 100, 200, 400)
N_EVAL = 40
SCEN = {'clean': dict(sv=0.0, sz=0.0, st0=0.0, deadline=None, selected=False),
        'realistic': dict(sv=0.5, sz=0.1, st0=0.2, deadline=DEADLINE, selected=False),
        'selected': dict(sv=0.5, sz=0.1, st0=0.2, deadline=DEADLINE, selected=True)}

def apply(mech, s, vg, vb, a, w):
    if mech == 'Z': return vg, vb, a, w + s
    if mech == 'D': return vg + s, vb + s, a, w
    if mech == 'A': return vg, vb, a * np.exp(s), w
    return vg, vb, a, w

def euler(drift, a, w, rng, tmax, dt=0.001):
    """Simulate decisions; returns response (1 act, 0 drop, -1 undecided by tmax) and decision time."""
    n = len(drift); x = w * a; t = np.zeros(n); resp = np.full(n, -1); alive = np.ones(n, bool)
    x = np.array(x, float) * np.ones(n); sq = np.sqrt(dt); steps = int(tmax / dt)
    for _ in range(steps):
        idx = np.nonzero(alive)[0]
        if idx.size == 0: break
        x[idx] += drift[idx] * dt + sq * rng.standard_normal(idx.size); t[idx] += dt
        up = idx[x[idx] >= (a if np.isscalar(a) else a[idx])]; lo = idx[x[idx] <= 0]
        resp[up] = 1; resp[lo] = 0; alive[up] = False; alive[lo] = False
    return resp, t

def simulate_evaluator(seed, truth, scen, M):
    rng = np.random.default_rng(seed); p = SCEN[scen]
    v = float(np.clip(rng.normal(V0, 0.15), 0.3, None)); a = float(np.clip(rng.normal(A0, 0.3), 1.2, None))
    w = float(np.clip(rng.normal(W0, 0.05), 0.4, 0.85)); t0 = float(rng.uniform(0.2, 0.4))
    data = []
    for cond in (0, 1):
        need = M; got = []
        while need > 0:
            n = max(4 * need, 200)
            q = rng.integers(0, 2, n)                                    # 1 good, 0 bad
            dev = p['sv'] * rng.standard_normal(n)                        # case-level drift deviation
            if p['selected']:
                r1, _ = euler(np.where(q == 1, V0, -V0) + dev, A0, W0, rng, 20.0)
                keep = r1 == 1; q, dev = q[keep], dev[keep]
            q, dev = q[:need], dev[:need]; m = len(q)
            vg, vb, aa, ww = apply(truth if cond else None, SHIFT[truth], v, -v, a, w)
            ww_tr = np.clip(ww + p['sz'] * (rng.uniform(size=m) - 0.5), 0.02, 0.98)
            drift = np.where(q == 1, vg, vb) + dev
            tmax = (p['deadline'] - t0 + p['st0']) if p['deadline'] else 20.0
            resp, dt_ = euler(drift, aa, ww_tr, rng, tmax)
            t0_tr = t0 + p['st0'] * (rng.uniform(size=m) - 0.5)
            rt = dt_ + t0_tr
            if p['deadline']:
                cens = (resp == -1) | (rt > p['deadline']); resp = np.where(cens, -1, resp)
            got.append(np.c_[np.full(m, cond), q, resp, rt]); need -= m
        data.append(np.vstack(got)[:M])
    return np.vstack(data), dict(v=v, a=a, w=w, t0=t0)

def negll(theta, mech, data, deadline):
    v, a, w, t0, sv, s = theta
    ll = 0.0
    for cond in (0, 1):
        vg, vb, aa, ww = apply(mech if cond else None, s, v, -v, a, w)
        if not (0.01 < ww < 0.99 and aa > 0.2): return 1e10
        for q, vq in ((1, vg), (0, vb)):
            d = data[(data[:, 0] == cond) & (data[:, 1] == q)]
            if len(d) == 0: continue
            dec = d[d[:, 2] >= 0]; t = dec[:, 3] - t0
            dens = np.zeros(len(dec)); ok = t > 1e-4
            up = dec[:, 2] == 1
            dens[ok & up] = dens_upper(t[ok & up], vq, aa, ww, sv)
            dens[ok & ~up] = dens_lower(t[ok & ~up], vq, aa, ww, sv)
            ll += np.log((1 - EPS) * dens + EPS * 0.5 / TMAX).sum()
            nc = int((d[:, 2] < 0).sum())
            if nc:
                fu, fl = cdf_both(deadline - t0, vq, aa, ww, sv)
                ll += nc * np.log(max((1 - EPS) * (1 - fu - fl), 1e-12))
    return -ll

def fit(data, mech, deadline):
    mrt = float(data[data[:, 2] >= 0, 3].min())
    bounds = [(0.05, 3.0), (0.5, 6.0), (0.05, 0.95), (0.01, max(0.02, mrt - 0.005)), (0.0, 2.0),
              {'Z': (-0.4, 0.4), 'D': (-2.0, 2.0), 'A': (-1.0, 1.0)}[mech]]
    best = None
    for x0 in ([0.6, 2.0, 0.55, 0.8 * mrt, 0.3, 0.0], [0.9, 2.8, 0.65, 0.6 * mrt, 0.1, 0.0]):
        x0[3] = min(x0[3], bounds[3][1])
        r = minimize(negll, x0, args=(mech, data, deadline if deadline else 1e9), method='L-BFGS-B', bounds=bounds,
                     options={'maxiter': 400})
        if best is None or r.fun < best.fun: best = r
    return float(best.fun), [float(x) for x in best.x]

def job(args):
    truth, scen, k = args
    seed = 1000 * ['Z', 'D', 'A'].index(truth) + 100000 * list(SCEN).index(scen) + k
    full, par = simulate_evaluator(seed, truth, scen, max(MS))
    out = []
    for M in MS:
        d = np.vstack([full[full[:, 0] == c][:M] for c in (0, 1)])
        res = {m: fit(d, m, SCEN[scen]['deadline']) for m in ('Z', 'D', 'A')}
        out.append(dict(truth=truth, scen=scen, k=k, M=M, nll={m: res[m][0] for m in res}, est={m: res[m][1] for m in res},
                        censored=float((d[:, 2] < 0).mean()), good_share=float(d[:, 1].mean())))
    return out

def summarize(rows, n_group=20, n_boot=500, seed=3):
    rng = np.random.default_rng(seed); lines = []
    for scen in SCEN:
        for M in MS:
            cells = []
            for truth in ('Z', 'D', 'A'):
                rs = sorted([r for r in rows if r['truth'] == truth and r['scen'] == scen and r['M'] == M], key=lambda r: r['k'])
                nll = np.array([[r['nll'][m] for m in ('Z', 'D', 'A')] for r in rs])
                ind = float((nll.argmin(1) == ['Z', 'D', 'A'].index(truth)).mean())
                grp = np.mean([(nll[rng.choice(len(rs), n_group, replace=False)].sum(0).argmin() == ['Z', 'D', 'A'].index(truth)) for _ in range(n_boot)])
                est = np.mean([r['est'][truth][5] for r in rs])
                cells.append((truth, ind, float(grp), est))
            lines.append(dict(scen=scen, M=M, cells=cells))
    return lines

if __name__ == '__main__':
    os.makedirs('output', exist_ok=True); path = 'output/recovery_raw.json'
    if '--summarize' not in sys.argv:
        jobs = [(t, s, k) for s in SCEN for t in ('Z', 'D', 'A') for k in range(N_EVAL)]
        t1 = time.time(); rows = []
        with Pool(2) as pool:
            for i, out in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
                rows += out
                if i % 30 == 0: print(f'{i}/{len(jobs)} jobs, {time.time() - t1:.0f} s', flush=True)
        json.dump(rows, open(path, 'w'))
    rows = json.load(open(path))
    print('Share of simulated evaluators (and of groups of 20) for which the true mechanism has the highest likelihood;')
    print('mean estimated shift (true: Z .060, D .154, A -.231)')
    for L in summarize(rows):
        cs = ' | '.join(f"{t}: {ind:.2f} ({grp:.2f}) est {e:+.3f}" for t, ind, grp, e in L['cells'])
        print(f"{L['scen']:9s} M={L['M']:3d}  {cs}")
    import csv
    os.makedirs('output/data', exist_ok=True)
    with open('output/data/tableS3.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['scenario', 'decisions_per_condition'] + [f'{t}_{k}' for t in ('Z', 'D', 'A') for k in ('share_reviewers', 'share_groups', 'mean_estimate')])
        for L in summarize(rows): w.writerow([L['scen'], L['M']] + [x for _, ind, grp, e in L['cells'] for x in (ind, grp, e)])
    for scen in SCEN:
        rs = [r for r in rows if r['scen'] == scen and r['M'] == max(MS)]
        print(scen, 'censored share', round(np.mean([r['censored'] for r in rs]), 3), 'good share', round(np.mean([r['good_share'] for r in rs]), 3))
