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
RUNS = {"base": f"{CFD_ROOT}/bundle7/aeolus_cfd/meshes/coarse", "act": f"{CFD_ROOT}/bundle7/aeolus_cfd/meshes/coarse"}
OUT = f"{CFD_ROOT}/diag4"
RE, AOA, FPLUS, DC = 450000.0, 5.0, 1.0, 0.05
NU = 1.0 / RE
T1, T2 = 20.0, 40.0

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
pm = os.path.join(RUNS["base"], "polyMesh")
pts = read_list(pm + "/points", "points"); faces = read_list(pm + "/faces", "faces")
owner = read_list(pm + "/owner", "o"); neigh = read_list(pm + "/neighbour", "n"); bnd = read_boundary(pm + "/boundary")
nc = int(owner.max()) + 1; nf = len(faces); ni = len(neigh)
print("mesh:", nc, "cells,", nf, "faces,", ni, "internal; patches:", {k: (v[1], v[2]) for k, v in bnd.items()})
for name in ("points", "faces", "owner", "neighbour"):
    a = open(os.path.join(pm, name), "rb").read(); b = open(os.path.join(RUNS["act"], "polyMesh", name), "rb").read()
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

