"""(build_fresh7: adds --known for bundle6 cases.) Build meanflow_fresh_20_40.npz and reference_fresh_20_40.json for the held-out fresh CFD points.

Usage:
  python3 build_fresh.py --fresh-runs DIR --b5-runs gcp_results5/runs --final meanflow_final/meanflow_final_20_40.npz \
      --case NAME:PREFIX:DC [--case ...] --out OUTDIR
Each --case is a run folder in --fresh-runs (with post_L/summary.json and means.npz), the key prefix to write, and its duty cycle.
Baseline and training cases come from --b5-runs (bundle5). All series must share the same times on [20, 40].

reference_fresh_20_40.json:
  cases[prefix][q] = {absolute, delta, SE, n_blocks, half1, half2}   q in Cl_p, Cd_p, Cd_f, Cd_wake15, Cd_wake20, net_surface
     delta = mean over [20, 40] of (case - base); SE = std(1-unit block means of (case - base), ddof 1) / sqrt(n_blocks)
     net_surface = Cd_p + Cd_f - C_T(DC)  (C_T constant per case, C_T(DC) = gate_mean(DC) * CT_PER_GATE)
  pair_SE[q]["a|b"]: SE of the direct run-to-run difference (a - b) of quantity q over [20, 40], 1-unit blocks, for every pair of the
     all DC values (seven for bundle6, nine for bundle7); a pair with DC 0 is the case's SE vs the baseline. q = Cd_wake15 ("pair_SE") and net_surface ("pair_SE_surface").
  control_table: the all DC values (seven for bundle6, nine for bundle7) with the CFD changes of Cd_wake15 and net_surface (all from these same series).
"""
import argparse, json, math, os
import numpy as np

K = ['Cl_p', 'Cd_p', 'Cd_f', 'Cd_wake15', 'Cd_wake20']
T0, T1 = 20.0, 40.0
CT_PER_GATE = 0.0003379280183741727 / 0.04665804712935968   # diag4_terms_9_14.json: CT / gate_mean (exact)
TRAIN = {0.0: 'base_450k_a5_L', 0.02: 'act_450k_a5_F1_DC002_L', 0.05: 'act_450k_a5_F1_DC005_L',
         0.075: 'act_450k_a5_F1_DC0075_L', 0.10: 'act_450k_a5_F1_DC010_L'}

def gate_mean(dc, fplus=1.0):
    t = np.linspace(0, 1 / fplus, 400001)[:-1]; ph = 2 * math.pi * fplus * t
    a = (np.cos(ph) - math.cos(math.pi * dc)) / 0.005
    return float(((0.5 * (1 + np.tanh(a / 2))) * (1 - math.exp(-dc / 0.001))).mean()) if dc > 0 else 0.0

def series(run_dir, dc):
    s = json.load(open(os.path.join(run_dir, 'post_L', 'summary.json')))['series']
    t = np.array([x['t'] for x in s]); m = (t >= T0 - 1e-9) & (t <= T1 + 1e-9)
    out = {k: np.array([x[k] for x in s])[m] for k in K}
    out['net_surface'] = out['Cd_p'] + out['Cd_f'] - gate_mean(dc) * CT_PER_GATE
    return t[m], out

def blocks(t, v):
    e = np.arange(T0, T1 - 1 + 1e-9, 1.0)
    return np.array([v[(t >= a - 1e-9) & (t < a + 1 - 1e-9)].mean() for a in e])

def se(t, d):
    b = blocks(t, d); return float(b.std(ddof=1) / np.sqrt(len(b))), len(b)

ap = argparse.ArgumentParser()
ap.add_argument('--fresh-runs', required=True); ap.add_argument('--b5-runs', required=True); ap.add_argument('--final', required=True)
ap.add_argument('--case', action='append', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--known', action='append', default=[], help='DIR:NAME:DC extra known (non-fresh) cases, e.g. bundle6')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

S = {}; tref = None
for dc, name in TRAIN.items():
    t, v = series(os.path.join(a.b5_runs, name), dc); S[dc] = v
    if tref is None: tref = t
    assert np.allclose(t, tref, atol=1e-9) and len(t) == len(tref), name
for k in a.known:
    kd, kn, kdc = k.rsplit(':', 2); kdc = float(kdc)
    t, v = series(os.path.join(kd, kn), kdc)
    assert np.allclose(t, tref, atol=1e-9) and len(t) == len(tref), kn
    assert kdc not in S, kdc
    S[kdc] = v
fresh = []
for c in a.case:
    name, prefix, dc = c.split(':'); dc = float(dc)
    t, v = series(os.path.join(a.fresh_runs, name), dc)
    assert np.allclose(t, tref, atol=1e-9) and len(t) == len(tref), name
    assert dc not in S, f'DC {dc} already a training case'
    S[dc] = v; fresh.append((name, prefix, dc))
assert len(tref) == 401 and abs(tref[0] - T0) < 1e-9 and abs(tref[-1] - T1) < 1e-9, (len(tref), tref[0], tref[-1])

Q = K + ['net_surface']; base = S[0.0]; ref = {'window': [T0, T1], 'CT_per_gate_unit': CT_PER_GATE,
     'base': {q: float(base[q].mean()) for q in Q}, 'cases': {}, 'gate_mean': {}, 'C_T': {}}
half = (tref < 30.0 - 1e-9)
for name, prefix, dc in fresh:
    r = {}
    for q in Q:
        d = S[dc][q] - base[q]; s_, n = se(tref, d)
        r[q] = dict(absolute=float(S[dc][q].mean()), delta=float(d.mean()), SE=s_, n_blocks=n,
                    half1=float(d[half].mean()), half2=float(d[~half].mean()))
    ref['cases'][prefix] = r; ref['gate_mean'][prefix] = gate_mean(dc); ref['C_T'][prefix] = gate_mean(dc) * CT_PER_GATE

dcs = sorted(S)
for q, key in (('Cd_wake15', 'pair_SE'), ('net_surface', 'pair_SE_surface')):
    P = {}
    for i, x in enumerate(dcs):
        for y in dcs[i + 1:]:
            d = S[y][q] - S[x][q] if x != 0.0 else S[y][q] - base[q]
            P[f'{x:g}|{y:g}'] = se(tref, d)[0]
    ref[key] = P
ref['control_table'] = {f'{dc:g}': {'Cd_wake15': float((S[dc]['Cd_wake15'] - base['Cd_wake15']).mean()),
                                    'net_surface': float((S[dc]['net_surface'] - base['net_surface']).mean())} for dc in dcs}
ref['note'] = ('pair keys are "a|b" with a < b; SE of the direct run-to-run difference over [20, 40], 1-unit block means; '
               'pairs with 0 use the case vs the baseline. net_surface = Cd_p + Cd_f - C_T(DC).')
json.dump(ref, open(os.path.join(a.out, 'reference_fresh_20_40.json'), 'w'), indent=1)

F = np.load(a.final); out = {k: F[k] for k in ('x', 'z', 'area', 'zone_footprint', 'zone_bl', 'zone_wake')}
for name, prefix, dc in fresh:
    m = np.load(os.path.join(a.fresh_runs, name, 'means.npz'))
    assert np.array_equal(m['x'], F['x']) and np.array_equal(m['z'], F['z']), name
    assert abs(m['t'][0] - T0) < 1e-9 and abs(m['t'][-1] - T1) < 1e-9 and len(m['t']) == 401, (name, m['t'][0], m['t'][-1], len(m['t']))
    for q in ('Um', 'pm', 'R', 'Um_h1', 'Um_h2', 'R_h1', 'R_h2'):
        assert np.isfinite(m[q]).all(), (name, q); out[f'{prefix}_{q}'] = m[q]
    out[f'{prefix}_t0'] = m['t'][0]; out[f'{prefix}_t1'] = m['t'][-1]; out[f'{prefix}_n'] = len(m['t'])
np.savez_compressed(os.path.join(a.out, 'meanflow_fresh_20_40.npz'), **out)
print('wrote', a.out, 'cases', [p for _, p, _ in fresh], 'pairs', len(ref['pair_SE']))
