"""
Smoke run of the full training path on one anchor with the real point counts:
200 Adam epochs + 20 L-BFGS iterations, then the full Mode 3/4 inference and
timing. Writes to a temporary directory, so it never leaves a da2_ checkpoint
in "anchor points/" for the real pilot to resume from.

Usage:  py tests/smoke_pilot.py [RE AOA]      (default 450000 5)
Not collected by pytest (takes a few minutes on the GPU).
"""
import csv
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "surrogate")]
os.chdir(ROOT)

import unsteady_pinn as up  # noqa: E402

N_ADAM, N_LBFGS = 200, 20


def main():
    Re, aoa = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (4.5e5, 5.0)
    out = tempfile.mkdtemp(prefix="aeolus_smoke_")
    print(f"Smoke run Re={Re:.0f} AoA={aoa} -> {out}")
    ok = up.train_one_anchor(Re, aoa, out_dir=out, n_adam=N_ADAM, n_lbfgs=N_LBFGS)
    assert ok, "train_one_anchor reported failure"

    stem = up.anchor_stem(Re, aoa)
    with open(os.path.join(out, f"{stem}_loss.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    losses = [float(r["loss"]) for r in rows]
    lift_rows = [r for r in rows if r["Cl_p"]]
    with open(os.path.join(out, f"{stem}_results.txt")) as f:
        results = f.read()
    with open(os.path.join(out, f"{stem}_timing.csv"), newline="") as f:
        timing = {r["metric"]: float(r["value"]) for r in csv.DictReader(f)}

    print("\n=== SMOKE SUMMARY ===")
    print(f"loss rows: {len(rows)}, NaN in logged losses: "
          f"{any(math.isnan(v) for v in losses)}")
    print("monitoring rows (phase, step, loss, Cl_p, Cd_p):")
    for r in lift_rows:
        print(f"  {r['phase']:6s} {r['step']:>5s}  {r['loss']}  {r['Cl_p']}  {r['Cd_p']}")
    print("timing fields:")
    for k, v in timing.items():
        print(f"  {k:28s} {v:.4g}")
    missing = [k for k in timing if f"{k}:" not in results]
    print(f"timing fields in results file: {'all' if not missing else 'MISSING ' + str(missing)}")
    print(f"results file has Cl_p / CL_ref / A_nd: "
          f"{all(s in results for s in ('baseline_Cl_p', 'mode3_Cl_p', 'mode4_Cl_p', 'CL_ref', 'A_nd:'))}")
    cp_csv = os.path.join(out, f"{stem}_cp.csv")
    cp_png = os.path.join(out, f"{stem}_cp.png")
    with open(cp_csv, newline="") as f:
        n_cp = sum(1 for _ in csv.DictReader(f))
    print(f"Cp outputs: {cp_csv} ({n_cp} stations), {cp_png} "
          f"({os.path.getsize(cp_png)} bytes)")
    assert not any(math.isnan(v) for v in losses)
    assert len(lift_rows) >= 2 and not missing
    assert "A_nd:" in results and n_cp == up.N_SURF


if __name__ == "__main__":
    main()
