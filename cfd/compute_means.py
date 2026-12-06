"""Mean fields and Reynolds stresses of a reconstructed case over [start, end] (all cells).

Usage: python3 compute_means.py CASE --start T0 [--end T1] --out FILE.npz
Saves: t (times used), cell centres x, z, area; Um (nc,2), pm (nc,), R (nc,3: uu, uw, ww);
the same for the two halves of the window (for the noise estimate); and 1-unit block means of Um.
Reads only U and p. Times must be equally spaced (checked).
"""
import argparse, os, re, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("case"); ap.add_argument("--start", type=float, required=True); ap.add_argument("--end", type=float, default=1e9)
ap.add_argument("--out", required=True)
a = ap.parse_args()

def body(path):
    return open(path, "rb").read().decode("latin-1")

def read_field(path, vector):
    s = body(path); i = s.index("internalField"); m = re.search(r"\n(\d+)\s*\n\(", s[i:]); n = int(m.group(1)); b = s[i + m.end():]
    b = b[:b.index("\n)")]
    if vector:
        v = np.array(re.findall(r"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", b)[:n], float)
        if len(v) != n: raise ValueError(f"{path}: {len(v)} of {n} values")
        return v[:, :2]
    v = np.array(b.split()[:n], float)
    if len(v) != n: raise ValueError(f"{path}: {len(v)} of {n} values")
    return v

def read_list(path, kind):
    s = re.sub(r"/\*.*?\*/", "", body(path), flags=re.S); s = s[s.index("}", s.index("FoamFile")) + 1:]
    m = re.search(r"\n\s*(\d+)\s*\n\s*\(", s); n = int(m.group(1)); b = s[m.end():]
    if kind == "points":
        return np.array(re.findall(r"\(([-\d.eE+]+) ([-\d.eE+]+) ([-\d.eE+]+)\)", b)[:n], float)
    if kind == "faces":
        return [list(map(int, f.split())) for f in re.findall(r"\d+\(([\d\s]+)\)", b)[:n]]
    return np.array(b[:b.index(")")].split(), dtype=np.int64)[:n]

case = a.case
ts = []
for d in os.listdir(case):
    if re.fullmatch(r"[\d.eE+-]+", d):
        t = float(d)
        if a.start - 1e-9 <= t <= a.end + 1e-9 and os.path.isfile(os.path.join(case, d, "U")) and os.path.isfile(os.path.join(case, d, "p")):
            ts.append((t, d))
ts.sort()
if len(ts) < 10:
    sys.exit(f"only {len(ts)} complete snapshots in [{a.start}, {a.end}]")
tv = np.array([t for t, _ in ts]); dt = np.diff(tv)
if not np.allclose(dt, dt[0], atol=1e-6):
    sys.exit(f"uneven spacing: dt from {dt.min()} to {dt.max()}")

pm_ = os.path.join(case, "constant", "polyMesh")
pts = read_list(pm_ + "/points", "points"); faces = read_list(pm_ + "/faces", "faces"); owner = read_list(pm_ + "/owner", "o")
nc = int(owner.max()) + 1; zmin = pts[:, 2].min()
cc = np.zeros((nc, 2)); area = np.zeros(nc)
for f, fv in enumerate(faces):
    p = pts[fv]
    if len(fv) > 2 and np.all(np.abs(p[:, 2] - zmin) < 1e-12):
        x, y = p[:, 0], p[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); cr = x * y1 - x1 * y; A = cr.sum() / 2
        if abs(A) > 0:
            cc[owner[f]] = [((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)]; area[owner[f]] = abs(A)
if not (area > 0).all():
    sys.exit("cell geometry incomplete")

n = len(ts); h = n // 2
S = {"u": np.zeros((nc, 2)), "uu": np.zeros((nc, 3)), "p": np.zeros(nc)}
halves = [dict(u=np.zeros((nc, 2)), uu=np.zeros((nc, 3)), p=np.zeros(nc), n=0) for _ in range(2)]
blocks = {}
for i, (t, d) in enumerate(ts):
    U = read_field(os.path.join(case, d, "U"), True); p = read_field(os.path.join(case, d, "p"), False)
    if not (np.isfinite(U).all() and np.isfinite(p).all()):
        sys.exit(f"non-finite values at t = {d}")
    q = np.stack([U[:, 0] ** 2, U[:, 0] * U[:, 1], U[:, 1] ** 2], 1)
    S["u"] += U; S["uu"] += q; S["p"] += p
    hh = halves[0 if i < h else 1]; hh["u"] += U; hh["uu"] += q; hh["p"] += p; hh["n"] += 1
    b = int(np.floor(t - tv[0] + 1e-9))
    if b not in blocks: blocks[b] = [np.zeros((nc, 2)), 0]
    blocks[b][0] += U; blocks[b][1] += 1

def finish(u, uu, p, k):
    um = u / k; r = uu / k - np.stack([um[:, 0] ** 2, um[:, 0] * um[:, 1], um[:, 1] ** 2], 1)
    return um, p / k, r
Um, pm, R = finish(S["u"], S["uu"], S["p"], n)
H = [finish(hh["u"], hh["uu"], hh["p"], hh["n"]) for hh in halves]
full_blocks = sorted(b for b, (_, k) in blocks.items() if k >= int(round(1.0 / dt[0])))
Ub = np.array([blocks[b][0] / blocks[b][1] for b in full_blocks])
np.savez_compressed(a.out, t=tv, x=cc[:, 0], z=cc[:, 1], area=area, Um=Um, pm=pm, R=R,
                    Um_h1=H[0][0], pm_h1=H[0][1], R_h1=H[0][2], Um_h2=H[1][0], pm_h2=H[1][1], R_h2=H[1][2],
                    block_start=tv[0] + np.array(full_blocks, float), Um_blocks=Ub)
print(f"means: {n} snapshots t = {tv[0]:g} .. {tv[-1]:g} (dt {dt[0]:g}); {len(full_blocks)} full 1-unit blocks; "
      f"max |Um| {np.abs(Um).max():.3f}, max R {R.max():.3e}, min diag R {min(R[:, 0].min(), R[:, 2].min()):.2e} -> {a.out}")
