"""2D (one-cell-thick) hybrid mesh around the smooth SD7080 for OpenFOAM.
Chord-aligned airfoil (LE at origin, TE at x = 1); the freestream angle is set by
the inlet velocity, exactly as in the PINN."""
import json, sys, gmsh
R      = 20.0        # far-field radius [c]
H_WALL = 2.0e-5      # first boundary-layer cell [c]
RATIO  = 1.12
BL_T   = 0.012       # boundary-layer mesh thickness [c]
out    = sys.argv[1] if len(sys.argv) > 1 else "sd7080.msh"
g = json.load(open('/home/user/cfd/sd7080_smooth.json'))
(xu, zu), (xl, zl) = g['upper'], g['lower']
# Blunt trailing edge: cut both surfaces at X_CUT (base height ~2e-4 c), so the
# boundary-layer mesh can wrap two convex 90-degree corners instead of a sharp TE.
import numpy as np
X_CUT = 0.997
def cut(x, z, te_first):
    x, z = np.asarray(x), np.asarray(z)
    o = np.argsort(x); zc = float(np.interp(X_CUT, x[o], z[o]))
    keep = x < X_CUT
    if te_first:  return [X_CUT] + x[keep].tolist(), [zc] + z[keep].tolist()
    return x[keep].tolist() + [X_CUT], z[keep].tolist() + [zc]
xu, zu = cut(xu, zu, te_first=True)      # upper runs TE -> LE
xl, zl = cut(xl, zl, te_first=False)     # lower runs LE -> TE

gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 1); gmsh.option.setNumber("General.Verbosity", 3)
gmsh.model.add("sd7080"); geo = gmsh.model.geo
pu = [geo.addPoint(x, z, 0) for x, z in zip(xu, zu)]                   # TE -> LE
pl = [pu[-1]] + [geo.addPoint(x, z, 0) for x, z in zip(xl[1:], zl[1:])]  # LE -> TE (lower)
c_up = geo.addSpline(pu); c_lo = geo.addSpline(pl)
c_te = geo.addLine(pl[-1], pu[0])                                        # blunt base
pte, ple, pte_lo = pu[0], pu[-1], pl[-1]
cx = geo.addPoint(0.5, 0, 0)
q = [geo.addPoint(0.5 + R, 0, 0), geo.addPoint(0.5, R, 0), geo.addPoint(0.5 - R, 0, 0), geo.addPoint(0.5, -R, 0)]
arcs = [geo.addCircleArc(q[i], cx, q[(i + 1) % 4]) for i in range(4)]
outer = geo.addCurveLoop(arcs); hole = geo.addCurveLoop([c_up, c_lo, c_te])
surf = geo.addPlaneSurface([outer, hole])
geo.synchronize()

f = gmsh.model.mesh.field
bl = f.add("BoundaryLayer")
f.setNumbers(bl, "CurvesList", [c_up, c_lo, c_te]); f.setNumber(bl, "Size", H_WALL)
f.setNumber(bl, "Ratio", RATIO); f.setNumber(bl, "Thickness", BL_T); f.setNumber(bl, "Quads", 1)
f.setNumbers(bl, "FanPointsList", [pte, pte_lo])
f.setAsBoundaryLayer(bl)

dA = f.add("Distance"); f.setNumbers(dA, "CurvesList", [c_up, c_lo, c_te]); f.setNumber(dA, "Sampling", 2000)
tA = f.add("Threshold"); f.setNumber(tA, "InField", dA)
f.setNumber(tA, "SizeMin", 0.004); f.setNumber(tA, "SizeMax", 1.5)
f.setNumber(tA, "DistMin", 0.02); f.setNumber(tA, "DistMax", 12.0)
dP = f.add("Distance"); f.setNumbers(dP, "PointsList", [ple, pte, pte_lo])
tP = f.add("Threshold"); f.setNumber(tP, "InField", dP)
f.setNumber(tP, "SizeMin", 0.0006); f.setNumber(tP, "SizeMax", 0.004)
f.setNumber(tP, "DistMin", 0.002); f.setNumber(tP, "DistMax", 0.06); f.setNumber(tP, "StopAtDistMax", 1)
wk = f.add("Box"); f.setNumber(wk, "VIn", 0.012); f.setNumber(wk, "VOut", 10.0)
for k, v in (("XMin", 0.95), ("XMax", 3.5), ("YMin", -0.35), ("YMax", 0.45)): f.setNumber(wk, k, v)
nb = f.add("Box"); f.setNumber(nb, "VIn", 0.006); f.setNumber(nb, "VOut", 10.0)
for k, v in (("XMin", -0.15), ("XMax", 1.1), ("YMin", -0.12), ("YMax", 0.2)): f.setNumber(nb, k, v)
mn = f.add("Min"); f.setNumbers(mn, "FieldsList", [tA, tP, wk, nb]); f.setAsBackgroundMesh(mn)
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
gmsh.option.setNumber("Mesh.Algorithm", 8)          # frontal-Delaunay for quads
gmsh.option.setNumber("Mesh.RecombineAll", 1)
gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)

ext = geo.extrude([(2, surf)], 0, 0, 0.1, numElements=[1], recombine=True)
geo.synchronize()
top, vol = ext[0][1], ext[1][1]
lateral = [e[1] for e in ext[2:]]                 # curve-loop order: 4 arcs, then c_up, c_lo, c_te
gmsh.model.addPhysicalGroup(2, lateral[:4], name="farfield")
gmsh.model.addPhysicalGroup(2, lateral[4:7], name="airfoil")
gmsh.model.addPhysicalGroup(2, [surf, top], name="frontAndBack")
gmsh.model.addPhysicalGroup(3, [vol], name="fluid")
gmsh.model.mesh.generate(3)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.write(out)
types, tags, _ = gmsh.model.mesh.getElements(3)
print("3D elements:", {int(t): len(x) for t, x in zip(types, tags)}, "total", sum(len(x) for x in tags))
gmsh.finalize()
