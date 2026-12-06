"""
Generate an OpenFOAM v1912 laminar pimpleFoam case that solves the same problem as
the Aeolus unsteady PINN: 2D incompressible Navier-Stokes, chord = 1, U_inf = 1,
nu = 1/Re, freestream inclined at alpha, impulsive start from uniform flow at t = 0,
and the BurstBodyForce of unsteady_pinn.py as a momentum source (plasmaBurstForce).

Usage: python3 make_case.py CASE_DIR --re 450000 --aoa 5 --fplus 1 --dc 0 \
           --and 2.634 --tend 9 [--avg-start 5.5] [--np 2]
"""
import argparse, json, math, os, shutil, textwrap

ap = argparse.ArgumentParser()
ap.add_argument("case"); ap.add_argument("--re", type=float, required=True)
ap.add_argument("--aoa", type=float, required=True)
ap.add_argument("--fplus", type=float, default=1.0); ap.add_argument("--dc", type=float, default=0.0)
ap.add_argument("--and", dest="a_nd", type=float, required=True, help="A_nd (Table 1)")
ap.add_argument("--tend", type=float, default=9.0); ap.add_argument("--avg-start", type=float, default=5.5)
ap.add_argument("--np", type=int, default=2)
ap.add_argument("--maxco", type=float, default=8.0)
ap.add_argument("--write", type=float, default=0.5)
ap.add_argument("--polymesh", default="/home/user/cfd/mesh/polyMesh")
ap.add_argument("--lib", default="/home/user/cfd/plasmaBurstForce/libplasmaBurstForce.so")
ap.add_argument("--geom", default="/home/user/cfd/sd7080_geom.json")
a = ap.parse_args()

geo = json.load(open(a.geom))
al = math.radians(a.aoa); ca, sa = math.cos(al), math.sin(al)
nu = 1.0 / a.re
H = lambda cls, obj: f"FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"
lst = lambda v: "(" + " ".join(f"{x:.10g}" for x in v) + ")"
c = a.case
for d in ("0", "constant", "system"):
    os.makedirs(os.path.join(c, d), exist_ok=True)
if os.path.isdir(a.polymesh):
    shutil.copytree(a.polymesh, os.path.join(c, "constant", "polyMesh"), dirs_exist_ok=True)

def w(rel, text):
    open(os.path.join(c, rel), "w").write(textwrap.dedent(text))

w("constant/transportProperties", H("dictionary", "transportProperties") + f"""
transportModel Newtonian;
nu {nu:.10g};
""")
w("constant/turbulenceProperties", H("dictionary", "turbulenceProperties") + "simulationType laminar;\n")

w("0/U", H("volVectorField", "U") + f"""
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({ca:.10g} {sa:.10g} 0);
boundaryField
{{
    farfield     {{ type freestreamVelocity; freestreamValue uniform ({ca:.10g} {sa:.10g} 0); }}
    airfoil      {{ type noSlip; }}
    frontAndBack {{ type empty; }}
}}
""")
w("0/p", H("volScalarField", "p") + """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    farfield     { type freestreamPressure; freestreamValue uniform 0; }
    airfoil      { type zeroGradient; }
    frontAndBack { type empty; }
}
""")

w("system/fvOptions", H("dictionary", "fvOptions") + f"""
plasma
{{
    type            plasmaBurstForce;
    active          {'yes' if a.dc > 0 else 'no'};
    plasmaBurstForceCoeffs
    {{
        fields      (U);
        Fplus       {a.fplus:.10g};
        DC          {a.dc:.10g};
        sharpness   0.005;
        dcScale     0.001;
        Aamp        {a.a_nd:.10g};
        sigmaUp     0.015;
        sigmaDown   0.06;
        zReach      0.0035;
        wallMask    0.001;
        decayRate   0.15;
        x0          {lst(geo['x0'])};
        zSurf       {lst(geo['zSurf'])};
        slope       {lst(geo['slope'])};
    }}
}}
""")

# wake-survey lines (same geometry as wake_check.py): through (x_s, z_wake(x_s)),
# perpendicular to the freestream, eta in [-0.5, 0.5]
def wake_line(xs):
    zte = 0.0
    zw = zte + (xs - 1.0) * math.tan(al)
    n = (-sa, ca)
    p0 = (xs - 0.5 * n[0], zw - 0.5 * n[1]); p1 = (xs + 0.5 * n[0], zw + 0.5 * n[1])
    return p0, p1
(w15a, w15b), (w20a, w20b) = wake_line(1.5), wake_line(2.0)
zmid = 0.05

w("system/controlDict", H("dictionary", "controlDict") + f"""
application     pimpleFoam;
libs            ("{a.lib}");
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {a.tend:.10g};
deltaT          2e-4;
adjustTimeStep  yes;
maxCo           {a.maxco:.10g};
maxDeltaT       2e-3;
writeControl    adjustableRunTime;
writeInterval   {a.write:.10g};
purgeWrite      0;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;

functions {{ }}
""")

w("system/fvSchemes", H("dictionary", "fvSchemes") + """
ddtSchemes      { default backward; }
gradSchemes     { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes   { default limited corrected 0.5; }
""")
w("system/fvSolution", H("dictionary", "fvSolution") + """
solvers
{
    p      { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    pFinal { $p; relTol 0; }
    "(U|UFinal)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }
}
PIMPLE
{
    momentumPredictor yes;
    nOuterCorrectors 3;
    nCorrectors 2;
    nNonOrthogonalCorrectors 1;
}
relaxationFactors { equations { ".*" 1; } }
""")
w("system/decomposeParDict", H("dictionary", "decomposeParDict") + f"""
numberOfSubdomains {a.np};
method simple;
simpleCoeffs {{ n ({a.np} 1 1); delta 0.001; }}
""")
json.dump(vars(a), open(os.path.join(c, "case_params.json"), "w"), indent=1)
print("case written:", c)
