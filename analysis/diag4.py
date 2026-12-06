"""diag4: stationarity and time-averaged momentum balance (base vs DC 0.05), 450k / 5 deg, laminar.

Time-averaged x/z momentum, per unit mass, over a window [t1, t2]:
  drift + C + P - V + D - F = 0
  drift = (u_mean[t1+T/2..t2] - u_mean[t1..t1+T/2]) / (T/2)   (estimate of d(u_mean)/dt)
  C = u_mean . grad u_mean          P = grad p_mean (p kinematic)
  V = nu lap(u_mean)                D = div R, R = mean(u'u')       F = gate_mean * f_spatial
The residual of this balance on the mesh checks the machinery. The key quantity is div(dR) for act - base
against the mean force F, by zone.
"""
import os, re, sys, json, math, time
import numpy as np
_trap = getattr(np, 'trapezoid', None) or np.trapz
from scipy.spatial import cKDTree

CFD_ROOT = os.environ.get("AEOLUS_CFD_ROOT", "/home/user/cfd")   # root of the CFD workspace
RUNS = {"base": f"{CFD_ROOT}/runs/base_450k_a5", "act": f"{CFD_ROOT}/runs/act_450k_a5_F1_DC005"}
OUT = f"{CFD_ROOT}/diag4"
RE, AOA, FPLUS, DC = 450000.0, 5.0, 1.0, 0.05
NU = 1.0 / RE
T1, T2 = float(sys.argv[1]) if len(sys.argv) > 1 else 9.0, float(sys.argv[2]) if len(sys.argv) > 2 else 14.0

def body(path):
    return open(path, "rb").read().decode("latin-1")

def read_list(path, kind):
    s = body(path); s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    s = s[s.index("}", s.index("FoamFile")) + 1:]
    m = re.search(r"\n\s*(\d+)\s*\n\s*\(", s); n = int(m.group(1)); b = s[m.end():]
    if kind == "points":
        return np.array(re.findall(r"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", b)[:n], float)
    if kind == "faces":
        return [list(map(int, f.split())) for f in re.findall(r"\d+\(([\d\s]+)\)", b)[:n]]
    return np.array(b[:b.index(")")].split(), dtype=np.int64)[:n]

def read_boundary(path):
    s = re.sub(r"/\*.*?\*/", "", body(path), flags=re.S); res = {}
    s = s[s.index("}", s.index("FoamFile")) + 1:]
    for name, blk in re.findall(r"(\w+)\s*\{([^}]*)\}", s[s.index("(") + 1:]):
        res[name] = (int(re.search(r"startFace\s+(\d+)", blk).group(1)), int(re.search(r"nFaces\s+(\d+)", blk).group(1)),
                     re.search(r"type\s+(\w+)", blk).group(1))
    return res

def read_field(path, vector):
    s = body(path); i = s.index("internalField"); m = re.search(r"\n(\d+)\s*\n\(", s[i:]); n = int(m.group(1)); b = s[i + m.end():]
    b = b[:b.index("\n)")]
    if vector:
        a = np.array(re.findall(r"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", b)[:n], float)
        assert len(a) == n, path
        return a[:, :2]
    a = np.array(b.split()[:n], float); assert len(a) == n, path
    return a

# ------------------------------------------------------------------ mesh (identical for both runs; checked below)
pm = os.path.join(RUNS["base"], "constant", "polyMesh")
pts = read_list(pm + "/points", "points"); faces = read_list(pm + "/faces", "faces")
owner = read_list(pm + "/owner", "o"); neigh = read_list(pm + "/neighbour", "n"); bnd = read_boundary(pm + "/boundary")
nc = int(owner.max()) + 1; nf = len(faces); ni = len(neigh)
print("mesh:", nc, "cells,", nf, "faces,", ni, "internal; patches:", {k: (v[1], v[2]) for k, v in bnd.items()})
for name in ("points", "faces", "owner", "neighbour"):
    a = open(os.path.join(pm, name), "rb").read(); b = open(os.path.join(RUNS["act"], "constant/polyMesh", name), "rb").read()
    assert a == b, "meshes differ: " + name

# face area vectors and centres (3D), cell volumes, 2D centres
Sf = np.zeros((nf, 3)); Cf = np.zeros((nf, 3))
for f, fv in enumerate(faces):
    p = pts[fv]; c = p.mean(0); s = np.zeros(3)
    for k in range(len(p)):
        s += np.cross(p[k] - c, p[(k + 1) % len(p)] - c)
    Sf[f] = 0.5 * s; Cf[f] = c
depth = pts[:, 2].max() - pts[:, 2].min()
# 2D cell centre and area from the front face
fb0, fbn, _ = bnd["frontAndBack"]; zmin = pts[:, 2].min()
cc = np.zeros((nc, 2)); area = np.zeros(nc)
for f in range(fb0, fb0 + fbn):
    p = pts[faces[f]]
    if np.all(np.abs(p[:, 2] - zmin) < 1e-12):
        x, y = p[:, 0], p[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); cr = x * y1 - x1 * y; A = cr.sum() / 2
        cc[owner[f]] = [((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)]; area[owner[f]] = abs(A)
assert (area > 0).all()
vol = area * depth
S2 = Sf[:, :2]                                  # in-plane area vectors (front/back faces have ~0 in-plane part)
# interpolation weights for internal faces
P, N = owner[:ni], neigh
dP = np.linalg.norm(Cf[:ni, :2] - cc[P], axis=1); dN = np.linalg.norm(Cf[:ni, :2] - cc[N], axis=1); wP = dN / (dP + dN)
dPN = cc[N] - cc[P]
# boundary faces by patch
patch_of = {}
for name, (st, n, typ) in bnd.items():
    patch_of[name] = np.arange(st, st + n)
wall = [k for k, v in bnd.items() if v[2] == "wall"]
assert len(wall) == 1, bnd
WF = patch_of[wall[0]]; WO = owner[WF]
far = [k for k, v in bnd.items() if v[2] == "patch"]
FF = np.concatenate([patch_of[k] for k in far]) if far else np.zeros(0, int); FO = owner[FF]
print("wall patch:", wall[0], len(WF), "faces; far-field patches:", far)

def grad(phi, wall_val=None):
    """Green-Gauss cell gradient of a scalar field (nc,), returns (nc, 2).
    Wall: Dirichlet wall_val if given, else zero-gradient. Far field: zero-gradient."""
    phif = wP * phi[P] + (1 - wP) * phi[N]
    g = np.zeros((nc, 2))
    np.add.at(g, P, phif[:, None] * S2[:ni]); np.add.at(g, N, -phif[:, None] * S2[:ni])
    wv = phi[WO] if wall_val is None else np.full(len(WF), wall_val)
    np.add.at(g, WO, wv[:, None] * S2[WF])
    np.add.at(g, FO, phi[FO][:, None] * S2[FF])
    return g / vol[:, None]

dwall_face = np.abs(np.einsum("ij,ij->i", Cf[WF, :2] - cc[WO], S2[WF] / np.linalg.norm(S2[WF], axis=1)[:, None]))
def lap(phi, wall_val=0.0):
    """Laplacian with face-normal gradients (orthogonal part, as OpenFOAM without non-orthogonal correction)."""
    magS = np.linalg.norm(S2[:ni], axis=1); dn = np.abs(np.einsum("ij,ij->i", dPN, S2[:ni] / magS[:, None]))
    fl = (phi[N] - phi[P]) / dn * magS
    L = np.zeros(nc); np.add.at(L, P, fl); np.add.at(L, N, -fl)
    magW = np.linalg.norm(S2[WF], axis=1); np.add.at(L, WO, (wall_val - phi[WO]) / dwall_face * magW)
    return L / vol

# ------------------------------------------------------------------ geometry for zones and force
g = json.load(open(f"{CFD_ROOT}/sd7080_geom.json")); x0 = np.array(g["x0"]); zs = np.array(g["zSurf"]); sl = np.array(g["slope"])
def fspatial(X, Z, A=2.634):
    F = np.zeros((len(X), 2))
    for k in range(len(x0)):
        tm = math.sqrt(1 + sl[k] ** 2); t = np.array([1 / tm, sl[k] / tm]); s = np.where(X <= x0[k], .015, .06); dz = Z - zs[k]
        lg = np.where(dz / .001 >= 0, 1 / (1 + np.exp(-np.clip(dz / .001, 0, 700))), np.exp(np.clip(dz / .001, -700, 0)) / (1 + np.exp(np.clip(dz / .001, -700, 0))))
        F += (A * math.exp(-.15 * k) * np.exp(-(X - x0[k]) ** 2 / (2 * s ** 2)) * np.exp(-dz ** 2 / (2 * .0035 ** 2)) * lg)[:, None] * t
    return F
def gate(t):
    ph = 2 * math.pi * FPLUS * t; a = (np.cos(ph) - math.cos(math.pi * DC)) / 0.005
    return (0.5 * (1 + np.tanh(a / 2))) * (1 - math.exp(-DC / 0.001))
X, Z = cc[:, 0], cc[:, 1]
fsp = fspatial(X, Z)
tt = np.linspace(T1, T2, 200001); gmean = float(gate(tt).mean())
Fbar = gmean * fsp
print(f"gate mean over [{T1}, {T2}] = {gmean:.6f} (DC = {DC})")
CT = (Fbar[:, 0] * math.cos(math.radians(AOA)) + Fbar[:, 1] * math.sin(math.radians(AOA))) @ area * 2
print(f"time-mean thrust coefficient on the drag axis from Fbar: C_T = {CT:.6f}  (CFD reference 0.000338)")

wtree = cKDTree(Cf[WF, :2]); dw, _ = wtree.query(cc)
ta = math.tan(math.radians(AOA))
inbox = (X >= -1) & (X <= 2.5) & (Z >= -1) & (Z <= 1)
fmag = np.linalg.norm(fsp, axis=1)
zones = {
    "footprint": inbox & (fmag > 0.01 * fmag.max()),
}
zones["boundary layer"] = inbox & (dw < 0.02) & ~zones["footprint"] & (X <= 1.0)
zones["wake band"] = inbox & (X > 1.0) & (np.abs(Z - (X - 1) * ta) < 0.15)
zones["rest"] = inbox & ~zones["footprint"] & ~zones["boundary layer"] & ~zones["wake band"]
for k, m in zones.items():
    print(f"zone {k}: {m.sum()} cells, area {area[m].sum():.5f}")

# ------------------------------------------------------------------ read snapshots
def times(case):
    ts = []
    for d in os.listdir(case):
        try: ts.append((float(d), d))
        except ValueError: pass
    return sorted(ts)
def load(case):
    sel = [(t, d) for t, d in times(case) if T1 - 1e-9 <= t <= T2 + 1e-9]
    U = np.zeros((len(sel), nc, 2)); p = np.zeros((len(sel), nc))
    for i, (t, d) in enumerate(sel):
        U[i] = read_field(os.path.join(case, d, "U"), True); p[i] = read_field(os.path.join(case, d, "p"), False)
    return np.array([t for t, _ in sel]), U, p

res = {}
for key, case in RUNS.items():
    t0 = time.time(); ts, U, p = load(case)
    dt = np.diff(ts); assert np.allclose(dt, 0.05, atol=1e-6), (key, dt.min(), dt.max())
    n = len(ts); h = n // 2
    Um = U.mean(0); pm_ = p.mean(0)
    up = U - Um
    R = np.stack([(up[..., 0] ** 2).mean(0), (up[..., 0] * up[..., 1]).mean(0), (up[..., 1] ** 2).mean(0)], 1)  # uu, uw, ww
    drift = (U[h:].mean(0) - U[:h].mean(0)) / ((ts[-1] - ts[0]) / 2)
    def Rof(Us):
        m = Us.mean(0); q = Us - m
        return np.stack([(q[..., 0] ** 2).mean(0), (q[..., 0] * q[..., 1]).mean(0), (q[..., 1] ** 2).mean(0)], 1)
    res[key] = dict(ts=ts, Um=Um, pm=pm_, R=R, drift=drift, Uh1=U[:h].mean(0), Uh2=U[h:].mean(0), Rh1=Rof(U[:h]), Rh2=Rof(U[h:]))
    print(f"{key}: {n} snapshots {ts[0]}..{ts[-1]}, read in {time.time() - t0:.0f} s")
    del U, p, up

def terms(r):
    Um, pm_, R = r["Um"], r["pm"], r["R"]
    gu = grad(Um[:, 0], 0.0); gw = grad(Um[:, 1], 0.0); gp = grad(pm_)
    C = np.stack([Um[:, 0] * gu[:, 0] + Um[:, 1] * gu[:, 1], Um[:, 0] * gw[:, 0] + Um[:, 1] * gw[:, 1]], 1)
    V = NU * np.stack([lap(Um[:, 0]), lap(Um[:, 1])], 1)
    guu = grad(R[:, 0], 0.0); guw = grad(R[:, 1], 0.0); gww = grad(R[:, 2], 0.0)
    D = np.stack([guu[:, 0] + guw[:, 1], guw[:, 0] + gww[:, 1]], 1)
    div = gu[:, 0] + gw[:, 1]
    return dict(drift=r["drift"], C=C, P=gp, V=V, D=D, div=div)

T = {k: terms(res[k]) for k in res}
T["base"]["F"] = np.zeros((nc, 2)); T["act"]["F"] = Fbar
for k in T:
    t = T[k]; t["resid"] = t["drift"] + t["C"] + t["P"] - t["V"] + t["D"] - t["F"]
dT = {name: T["act"][name] - T["base"][name] for name in ("drift", "C", "P", "V", "D", "F", "resid")}

def rms(v, m):
    w = area[m]; mag2 = (v[m] ** 2).sum(1) if v.ndim == 2 else v[m] ** 2
    return float(np.sqrt((w * mag2).sum() / w.sum()))

rows = {}
for zname, m in zones.items():
    rows[zname] = {}
    for k in ("base", "act"):
        rows[zname][k] = {n: rms(T[k][n], m) for n in ("drift", "C", "P", "V", "D", "F", "resid")}
        rows[zname][k]["div"] = rms(T[k]["div"], m)
    rows[zname]["delta"] = {n: rms(dT[n], m) for n in dT}
    rows[zname]["Fbar_act"] = rms(Fbar, m)

# stationarity of the fields: half-window change of u_mean, by zone, vs actuation change of u_mean
stat = {}
for zname, m in zones.items():
    stat[zname] = {"base_half_change": rms(res["base"]["Uh2"] - res["base"]["Uh1"], m),
                   "act_half_change": rms(res["act"]["Uh2"] - res["act"]["Uh1"], m),
                   "actuation_change": rms(res["act"]["Um"] - res["base"]["Um"], m),
                   "dRnorm": rms(res["act"]["R"] - res["base"]["R"], m), "Rnorm_base": rms(res["base"]["R"], m)}

out = dict(window=[T1, T2], gate_mean=gmean, CT=CT, zones={k: int(v.sum()) for k, v in zones.items()}, terms=rows, fields=stat)
json.dump(out, open(f"{OUT}/diag4_terms_{T1:g}_{T2:g}.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/diag4_means_{T1:g}_{T2:g}.npz", x=X, z=Z, area=area, zone_footprint=zones["footprint"],
                    zone_bl=zones["boundary layer"], zone_wake=zones["wake band"], Fbar=Fbar,
                    **{f"{k}_{n}": res[k][n] for k in res for n in ("Um", "pm", "R", "drift")},
                    **{f"{k}_{n}": T[k][n] for k in T for n in ("C", "P", "V", "D", "resid")})

def fmt(x): return f"{x:.3e}"
print("\nRMS by zone (per unit mass). Columns: drift, convection, pressure grad, viscous, div R, force, RESIDUAL, div u")
for zname in zones:
    for k in ("base", "act", "delta"):
        r = rows[zname][k]
        print(f"{zname:15s} {k:6s} " + " ".join(fmt(r[n]) for n in ("drift", "C", "P", "V", "D", "F", "resid")) + (f"  {fmt(r['div'])}" if 'div' in r else ""))
print("\nField stationarity (RMS of mean-velocity change):")
for zname, s in stat.items():
    print(f"{zname:15s} half-window change base {fmt(s['base_half_change'])} act {fmt(s['act_half_change'])} | actuation change {fmt(s['actuation_change'])} | |dR| {fmt(s['dRnorm'])} vs |R_base| {fmt(s['Rnorm_base'])}")


# ------------------------------------------------------------------ signed integrals (weak form, less sensitive to pointwise error)
print("\nSigned area integrals of the ACTUATION CHANGE (act - base) of each term, x / z components; F = mean force (act only)")
integ = {}
for zname, m in zones.items():
    integ[zname] = {n: [float((dT[n][m, 0] * area[m]).sum()), float((dT[n][m, 1] * area[m]).sum())] for n in ("drift", "C", "P", "V", "D", "F", "resid")}
    print(f"{zname:15s} " + " ".join(f"{n}=({integ[zname][n][0]:+.2e},{integ[zname][n][1]:+.2e})" for n in ("C", "P", "V", "D", "F", "resid", "drift")))
# per actuator box: |x - x0k| < 0.05, within 0.03 of the wall
print("\nPer actuator (box |x-x0|<0.05, wall distance < 0.03): integral of x-component, act - base")
per = []
for k in range(len(x0)):
    m = inbox & (np.abs(X - x0[k]) < 0.05) & (dw < 0.03) & (Z > 0)
    r = {n: float((dT[n][m, 0] * area[m]).sum()) for n in ("C", "P", "V", "D", "F", "resid")}
    per.append((k, m, r))

# sampling noise of R: half-window difference vs actuation change dR
print("\nReynolds stress: actuation change vs sampling/half-window noise (RMS over zone)")
noise = {}
for zname, m in zones.items():
    nb = rms(res["base"]["Rh2"] - res["base"]["Rh1"], m) / 2; na = rms(res["act"]["Rh2"] - res["act"]["Rh1"], m) / 2
    dR = rms(res["act"]["R"] - res["base"]["R"], m)
    noise[zname] = dict(dR=dR, noise_base=nb, noise_act=na)
    print(f"{zname:15s} |dR| {dR:.3e}   half-window noise base {nb:.3e} act {na:.3e}")
# div(dR) using half-window R: noise floor of the D term
Dn = {}
for key in ("base", "act"):
    r = res[key]
    def divR(R):
        guu = grad(R[:, 0], 0.0); guw = grad(R[:, 1], 0.0); gww = grad(R[:, 2], 0.0)
        return np.stack([guu[:, 0] + guw[:, 1], guw[:, 0] + gww[:, 1]], 1)
    Dn[key] = (divR(r["Rh2"]) - divR(r["Rh1"])) / 2
print("\nNoise floor of div R (half-window difference / 2), RMS and |integral x| per zone, vs actuation change div dR:")
for zname, m in zones.items():
    print(f"{zname:15s} noise base {rms(Dn['base'], m):.3e} act {rms(Dn['act'], m):.3e} | div dR {rms(dT['D'], m):.3e} | "
          f"int_x noise base {(Dn['base'][m,0]*area[m]).sum():+.2e} | int_x div dR {integ[zname]['D'][0]:+.2e} | int_x F {integ[zname]['F'][0]:+.2e}")

# ------------------------------------------------------------------ wake lines: Reynolds-stress share of the wake-drag change
from scipy.interpolate import LinearNDInterpolator
ca, sa = math.cos(math.radians(AOA)), math.sin(math.radians(AOA))
near = (X > 1.0) & (X < 2.6) & (np.abs(Z - (X - 1) * ta) < 0.7)
print("\nWake lines: Cd contributions (2 * integral d eta), act - base")
wl = {}
for xs in (1.5, 2.0):
    eta = np.linspace(-0.5, 0.5, 401); px = xs - eta * sa; pz = (xs - 1) * ta + eta * ca
    out = {}
    for key in ("base", "act"):
        r = res[key]
        f = lambda v: LinearNDInterpolator(np.c_[X[near], Z[near]], v[near])(px, pz)
        u, w, pp = f(r["Um"][:, 0]), f(r["Um"][:, 1]), f(r["pm"])
        uu, uw, ww = f(r["R"][:, 0]), f(r["R"][:, 1]), f(r["R"][:, 2])
        us = u * ca + w * sa; usus = uu * ca * ca + 2 * uw * ca * sa + ww * sa * sa
        out[key] = dict(mean=2 * _trap(us * (1 - us) - pp, eta), rs=-2 * _trap(usus, eta))
    d_mean = out["act"]["mean"] - out["base"]["mean"]; d_rs = out["act"]["rs"] - out["base"]["rs"]
    wl[xs] = dict(base=out["base"], act=out["act"], d_meanflow=d_mean, d_reynolds=d_rs, d_total=d_mean + d_rs)
    print(f"x_s={xs}: base mean-flow {out['base']['mean']:.5f} RS {out['base']['rs']:+.5f} | act mean-flow {out['act']['mean']:.5f} RS {out['act']['rs']:+.5f} | "
          f"change: mean-flow {d_mean:+.5f}, Reynolds stress {d_rs:+.5f}, total {d_mean + d_rs:+.5f}  (C_T {CT:.6f})")

print("\nPer actuator (box |x-x0|<0.05, wall distance < 0.03, upper side): x-integral of act - base; Dnoise = half-window noise of div R (base, act)")
per_out = []
for k, m, r in per:
    nb = float((Dn['base'][m, 0] * area[m]).sum()); na = float((Dn['act'][m, 0] * area[m]).sum())
    rz = {n: float((dT[n][m, 1] * area[m]).sum()) for n in ("C", "P", "D")}
    nbz = float((Dn['base'][m, 1] * area[m]).sum())
    print(f"x0={x0[k]:.2f}: " + " ".join(f"{n}={r[n]:+.2e}" for n in r) + f" | Dnoise=({nb:+.1e},{na:+.1e}) | D/F={r['D']/r['F']:+.2f} | z: P={rz['P']:+.1e} D={rz['D']:+.1e} Dnoise_z={nbz:+.1e}")
    per_out.append(dict(x0=float(x0[k]), x=r, z=rz, Dnoise_x=[nb, na], Dnoise_z=nbz))
json.dump(dict(integrals=integ, per_actuator=per_out, R_noise=noise, wake=wl), open(f"{OUT}/diag4_integrals_{T1:g}_{T2:g}.json", "w"), indent=1)
