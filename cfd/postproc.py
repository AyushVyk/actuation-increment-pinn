"""
Post-process an Aeolus OpenFOAM case (make_case.py) without runtime function objects.

Computes, for every written time, the same quantities as the PINN analysis scripts:
  * pressure and viscous forces on the airfoil, resolved in the wind axes
    (Cd_p, Cd_f, Cl_p, Cl_f), coefficients on chord 1, U = 1, rho = 1
  * surface Cp(x) on upper and lower surfaces
  * wake-survey drag at x_s = 1.5 and 2.0 (wake_check.py definition):
        Cd_wake = 2 * integral[ u_s (1 - u_s) - p ] d eta,
    line through (x_s, z_wake(x_s)) perpendicular to the freestream, eta in [-0.5, 0.5]
  * u_s on a line 0.5c upstream of the leading edge
and time averages over [t_avg0, t_end] (default 5.5 to the last time).

Usage: python3 postproc.py CASE_DIR [--avg-start 5.5] [--out DIR]
"""
_trap = getattr(__import__('numpy'), 'trapezoid', None) or __import__('numpy').trapz
import argparse, json, math, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("case"); ap.add_argument("--avg-start", type=float, default=5.5)
ap.add_argument("--out", default=None)
a = ap.parse_args()
case = a.case.rstrip("/")
out = a.out or os.path.join(case, "post"); os.makedirs(out, exist_ok=True)
P = json.load(open(os.path.join(case, "case_params.json")))
alpha = math.radians(P["aoa"]); ca, sa = math.cos(alpha), math.sin(alpha)
nu = 1.0 / P["re"]
SPAN = 0.1; QREF = 0.5 * 1.0 * 1.0 ** 2 * (1.0 * SPAN)      # 1/2 rho U^2 * (c * span)

# ---------------------------------------------------------------- readers
def _body(path):
    s = open(path, "rb").read().decode("latin-1")
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.S)
    return s

def read_list(path, kind):
    """Read an OpenFOAM ascii list file (points / faces / owner / neighbour)."""
    s = _body(path)
    s = s[s.index("}", s.index("FoamFile")) + 1:]
    m = re.search(r"\n\s*(\d+)\s*\n\s*\(", s)
    n = int(m.group(1)); body = s[m.end():]
    if kind == "points":
        v = np.array(re.findall(r"\(([^()]+)\)", body)[:n], dtype=object)
        return np.array([list(map(float, x.split())) for x in v])
    if kind == "faces":
        faces = re.findall(r"\d+\(([\d\s]+)\)", body)[:n]
        return [list(map(int, f.split())) for f in faces]
    return np.array(body[:body.index(")")].split(), dtype=np.int64)[:n]

def read_boundary(path):
    s = _body(path); res = {}
    for name, blk in re.findall(r"(\w+)\s*\{([^}]*)\}", s[s.index("(") + 1:]):
        nf = int(re.search(r"nFaces\s+(\d+)", blk).group(1)); st = int(re.search(r"startFace\s+(\d+)", blk).group(1))
        res[name] = (st, nf)
    return res

def read_field(path, vector):
    s = open(path, "rb").read().decode("latin-1")
    i = s.index("internalField")
    head = s[i:i + 200]
    if "nonuniform" not in head:
        val = re.search(r"uniform\s+(\([^)]*\)|[-\d.eE+]+)", head).group(1)
        return ("uniform", np.array(val.strip("()").split(), float))
    m = re.search(r"\n(\d+)\s*\n\(", s[i:]); n = int(m.group(1)); body = s[i + m.end():]
    if vector:
        arr = np.array(re.findall(r"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", body[:body.index("\n)")])[:n], float)
    else:
        arr = np.array(body[:body.index("\n)")].split()[:n], float)
    return arr

# ---------------------------------------------------------------- mesh
pm = os.path.join(case, "constant", "polyMesh")
pts = read_list(os.path.join(pm, "points"), "points")
faces = read_list(os.path.join(pm, "faces"), "faces")
owner = read_list(os.path.join(pm, "owner"), "owner")
neigh = read_list(os.path.join(pm, "neighbour"), "neighbour")
bnd = read_boundary(os.path.join(pm, "boundary"))
ncell = int(owner.max()) + 1
zmin = pts[:, 2].min()

# 2D cell centroids from each cell's front face (all points at z = zmin)
cc = np.zeros((ncell, 2)); found = np.zeros(ncell, bool)
fb0, fbn = bnd["frontAndBack"]
for f in range(fb0, fb0 + fbn):
    p = pts[faces[f]]
    if np.all(np.abs(p[:, 2] - zmin) < 1e-9):
        x, y = p[:, 0], p[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y; A = cr.sum() / 2
        cc[owner[f]] = [((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)]
        found[owner[f]] = True
assert found.all(), "some cells have no front face"

# airfoil wall faces: centre, outward (into-body) area vector, owner cell
af0, afn = bnd["airfoil"]
fc = np.zeros((afn, 2)); Sf = np.zeros((afn, 2)); own = owner[af0:af0 + afn]
for k, f in enumerate(range(af0, af0 + afn)):
    p = pts[faces[f]]
    fc[k] = p[:, :2].mean(0)
    # quad face from the 2D edge extruded in z: area vector = edge x z-extent
    lo = p[np.argsort(p[:, 2])[:2]]
    e = lo[1, :2] - lo[0, :2]; L = np.hypot(*e)
    nrm = np.array([e[1], -e[0]]) / L
    if np.dot(nrm, fc[k] - cc[own[k]]) < 0: nrm = -nrm      # point out of the fluid (into the body)
    Sf[k] = nrm * L * SPAN
nhat = Sf / np.linalg.norm(Sf, axis=1, keepdims=True)
dvec = fc - cc[own]; dn = np.abs(np.sum(dvec * nhat, axis=1))
upper = (fc[:, 1] >= np.interp(fc[:, 0], [0, 1], [0, 0])) & (nhat[:, 1] < 0)   # body normal points down on the upper surface
# split robustly: upper surface faces have into-body normal with negative y-component
upper = nhat[:, 1] < 0

# wake / upstream lines
def line_pts(xs):
    zw = (xs - 1.0) * math.tan(alpha); n = np.array([-sa, ca])
    eta = np.linspace(-0.5, 0.5, 401)
    return eta, np.array([xs, zw]) + eta[:, None] * n
lines = {"wake15": line_pts(1.5), "wake20": line_pts(2.0)}
eta_up = np.linspace(-0.5, 0.5, 201); lines["upstream"] = (eta_up, np.c_[np.full_like(eta_up, -0.5), eta_up])

from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import Delaunay
box = (cc[:, 0] > -0.8) & (cc[:, 0] < 2.6) & (np.abs(cc[:, 1]) < 0.9)
tri = Delaunay(cc[box])

# ---------------------------------------------------------------- times
times = sorted([d for d in os.listdir(case) if re.fullmatch(r"[\d.eE+-]+", d) and d != "0"], key=float)
if not times: sys.exit("no written times (run reconstructPar first)")
rows = []; acc = {}; n_avg = 0
for tdir in times:
    t = float(tdir)
    try:
        U = read_field(os.path.join(case, tdir, "U"), True); p = read_field(os.path.join(case, tdir, "p"), False)
        assert len(U) == ncell and len(p) == ncell
    except Exception as e:
        print(f"skipping t={tdir}: unreadable or incomplete fields ({type(e).__name__})", flush=True); continue
    pf = p[own]                                                   # zeroGradient wall pressure
    Ut = U[own, :2] - np.sum(U[own, :2] * nhat, axis=1, keepdims=True) * nhat   # tangential part
    Fp = (pf[:, None] * Sf).sum(0)                                 # pressure force on body
    Fv = (nu * Ut / dn[:, None] * np.linalg.norm(Sf, axis=1, keepdims=True)).sum(0)   # shear on body
    drag = lambda F: (F[0] * ca + F[1] * sa) / QREF
    lift = lambda F: (-F[0] * sa + F[1] * ca) / QREF
    r = {"t": t, "Cd_p": drag(Fp), "Cd_f": drag(Fv), "Cl_p": lift(Fp), "Cl_f": lift(Fv)}
    interpU = LinearNDInterpolator(tri, U[box, :2]); interpP = LinearNDInterpolator(tri, p[box])
    for name, (eta, X) in lines.items():
        Ul = interpU(X); pl = interpP(X); us = Ul[:, 0] * ca + Ul[:, 1] * sa
        if name.startswith("wake"):
            r[f"Cd_{name}"] = float(2 * _trap(us * (1 - us) - pl, eta))
        else:
            r["us_upstream_min"] = float(np.nanmin(us)); r["us_upstream_mid"] = float(np.interp(0.0, eta, us))
        if t >= a.avg_start - 1e-9:
            acc.setdefault(name + "_us", 0); acc[name + "_us"] = acc[name + "_us"] + us
            acc.setdefault(name + "_p", 0); acc[name + "_p"] = acc[name + "_p"] + pl
    if t >= a.avg_start - 1e-9:
        acc["cp"] = acc.get("cp", 0) + 2 * pf; n_avg += 1
    rows.append(r)
    print(f"t={t:7.3f}  Cl_p={r['Cl_p']:+.4f}  Cd_p={r['Cd_p']:+.5f}  Cd_f={r['Cd_f']:+.5f}  "
          f"Cd_wake1.5={r['Cd_wake15']:+.4f}  Cd_wake2.0={r['Cd_wake20']:+.4f}  us_up_min={r['us_upstream_min']:.3f}", flush=True)

keys = [k for k in rows[0] if k != "t"]
avg = {k: float(np.mean([r[k] for r in rows if r["t"] >= a.avg_start - 1e-9])) for k in keys} if n_avg else {}
summary = {"params": P, "avg_window": [a.avg_start, rows[-1]["t"]], "n_avg": n_avg, "average": avg, "series": rows,
           "n_cells": int(ncell), "n_airfoil_faces": int(afn)}
json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)

# surface Cp (time-averaged) and wake profiles
if n_avg:
    cp = acc["cp"] / n_avg
    np.savetxt(os.path.join(out, "cp_surface.csv"), np.c_[fc[:, 0], fc[:, 1], cp, upper.astype(int)],
               delimiter=",", header="x,z,Cp,upper", comments="")
    for name in lines:
        np.savetxt(os.path.join(out, f"{name}.csv"), np.c_[lines[name][0], acc[name + "_us"] / n_avg, acc[name + "_p"] / n_avg],
                   delimiter=",", header="eta,u_s,p", comments="")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for m, lab in ((upper, "upper"), (~upper, "lower")):
        o = np.argsort(fc[m, 0]); ax[0].plot(fc[m, 0][o], -cp[m][o], label=lab)
    ax[0].set_xlabel("x/c"); ax[0].set_ylabel("-Cp"); ax[0].legend()
    ax[0].set_title(f"CFD Re={P['re']:.0f}, a={P['aoa']} deg, DC={P['dc']}\nCl_p={avg['Cl_p']:.3f}  Cd_p={avg['Cd_p']:.5f}  Cd_f={avg['Cd_f']:.5f}")
    for name in ("wake15", "wake20"):
        ax[1].plot(acc[name + "_us"] / n_avg, lines[name][0], label=f"{name}: Cd={avg['Cd_' + name]:.4f}")
    ax[1].set_xlabel("u_s (time-averaged)"); ax[1].set_ylabel("eta"); ax[1].legend()
    T = [r["t"] for r in rows]
    for k in ("Cl_p",): ax[2].plot(T, [r[k] for r in rows], label=k)
    a2 = ax[2].twinx()
    for k in ("Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20"): a2.plot(T, [r[k] for r in rows], "--", label=k)
    ax[2].set_xlabel("t"); ax[2].legend(loc="upper left"); a2.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "cfd_summary.png"), dpi=110)
    print("\nAVERAGE over", summary["avg_window"], "n =", n_avg)
    for k in ("Cl_p", "Cl_f", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20", "us_upstream_min", "us_upstream_mid"):
        print(f"  {k:16s} {avg[k]:+.5f}")
