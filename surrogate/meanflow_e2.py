"""
E2 and E1 on the final data ([20, 40]) with FROZEN_CONFIG.md version 2 (quadratic in DC).

  py meanflow_e2.py run [--phases e2 e1] [--epochs 80000]
      per phase: t3 (PDE scales on that phase's training data), training runs (detached-friendly,
      subprocesses at above-normal priority), then evaluation and the section-5 criteria.
  py meanflow_e2.py eval --phase e2|e1          evaluation only (best-validation checkpoints)

E2: train base, dc005, dc010; test dc002, dc0075. Runs: pinn (far field 0.1), dataonly, pinn_bc1 (far field 1.0).
E1: train base, dc005; test dc0075, dc010. Runs: pinn, dataonly.
Test cases are read only here, for evaluation, and never reach a Trainer or checkpoint selection.
Outputs: "anchor points/meanflow_final/<phase>/".
"""
import os
import sys
import json
import time
import argparse
import subprocess

import numpy as np
import torch
from scipy.spatial import cKDTree

import unsteady_pinn as up
import meanflow as mf

DATA = os.path.join(mf.DATA_DIR, "final", "meanflow_final_20_40.npz")
REF = os.path.join(mf.DATA_DIR, "final", "reference_20_40.json")
OUT = os.path.join("anchor points", "meanflow_final")
KEYS = ("Cl_p", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20")
SIZE_FRAC = {"Cl_p": 0.5, "Cd_p": 0.5, "Cd_f": 0.5, "Cd_wake15": 0.3, "Cd_wake20": 0.3}
CASE_DC = {"base": 0.0, "dc002": 0.02, "dc005": 0.05, "dc0075": 0.075, "dc010": 0.10}
PHASES = {"e2": {"split": "e2", "tests": ("dc002", "dc0075"),
                 "jobs": {"pinn": ["--tag", "pinn"], "dataonly": ["--tag", "dataonly", "--data-only"],
                          "pinn_bc1": ["--tag", "pinn_bc1", "--w-bc-other", "1.0"]}},
          "e1": {"split": "e1", "tests": ("dc0075", "dc010"),
                 "jobs": {"pinn": ["--tag", "pinn"], "dataonly": ["--tag", "dataonly", "--data-only"]}}}
DRAG_DC = (0.0, 0.02, 0.05, 0.075, 0.10)


# ---------------------------------------------------------------------------
def run_phase(phase, epochs, max_parallel):
    cfg = PHASES[phase]
    out = os.path.join(OUT, phase)
    os.makedirs(out, exist_ok=True)
    me = [sys.executable, "-u", os.path.abspath(mf.__file__)]
    flags = 0x00008000 if os.name == "nt" else 0          # ABOVE_NORMAL_PRIORITY_CLASS
    common = ["--data", DATA, "--out", out, "--split", cfg["split"], "--structure", "quad"]
    if not os.path.exists(os.path.join(out, "scales.json")):
        print(f"[{phase}] t3 ...", flush=True)
        subprocess.run(me + ["t3"] + common, check=True, creationflags=flags,
                       stdout=open(os.path.join(out, "t3.log"), "w"), stderr=subprocess.STDOUT)
    print(f"[{phase}] scales {json.load(open(os.path.join(out, 'scales.json')))}", flush=True)
    queue = []
    for tag, extra in cfg["jobs"].items():
        ck = os.path.join(out, f"meanflow_{tag}.pt")
        if os.path.exists(ck) and torch.load(ck, map_location="cpu", weights_only=False)["epoch"] == epochs:
            print(f"[{phase}] {tag}: complete, skipped", flush=True)
            continue
        queue.append((tag, me + ["train"] + common + ["--epochs", str(epochs), "--val-frac", "0.1"] + extra))
    running = {}
    while queue or running:
        while queue and len(running) < max_parallel:
            tag, cmd = queue.pop(0)
            fh = open(os.path.join(out, f"train_{tag}.log"), "w")
            running[tag] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, creationflags=flags), fh)
            print(f"[{phase}] started {tag}: pid {running[tag][0].pid} at {time.strftime('%H:%M:%S')}", flush=True)
        time.sleep(30)
        for tag in list(running):
            pr, fh = running[tag]
            if pr.poll() is not None:
                fh.close()
                print(f"[{phase}] {tag} finished, exit {pr.returncode} at {time.strftime('%H:%M:%S')}", flush=True)
                assert pr.returncode == 0, f"{tag} failed"
                del running[tag]
    subprocess.run(me[:2] + [os.path.abspath(__file__), "eval", "--phase", phase, "--out", OUT], check=True,
                   creationflags=flags)


# ---------------------------------------------------------------------------
def load_case(prefix):
    """One case of the final file at its in-domain cells: EVALUATION ONLY."""
    with np.load(DATA) as d:
        x, z = np.asarray(d["x"]), np.asarray(d["z"])
        keep = mf.in_domain(x, z)
        zone = np.where(d["zone_footprint"], 0, np.where(d["zone_bl"], 1, np.where(d["zone_wake"], 2, 3)))
        Um, pm, R = d[f"{prefix}_Um"], d[f"{prefix}_pm"], d[f"{prefix}_R"]
    Y = np.column_stack([Um[:, 0], Um[:, 1], pm, R[:, 0], R[:, 1], R[:, 2]])
    return {"x": x[keep], "z": z[keep], "Y": Y[keep], "zone": zone[keep], "dc": CASE_DC[prefix]}


def cfd_abs(ref, case, k):
    return ref["base_20_40"][k] if case == "base" else ref["cases"][case][k]["absolute"]


def unseen_points(n=50_000, seed=1):
    rng = np.random.default_rng(seed)
    xs, zs = [], []
    while sum(len(a) for a in xs) < n:
        x = rng.uniform(mf.X_LO, mf.X_HI, n); z = rng.uniform(mf.Z_LO, mf.Z_HI, n)
        m = ~np.asarray(up.is_inside_airfoil(x, z), dtype=bool)
        xs.append(x[m]); zs.append(z[m])
    return np.concatenate(xs)[:n], np.concatenate(zs)[:n], rng.uniform(0.02, mf.DC_MAX, n)


def residuals_on(net, x, z, DC, chunk=2048):
    rx, rz, rc = [], [], []
    for i in range(0, len(x), chunk):
        xt, zt = mf.T(x[i:i + chunk]).requires_grad_(True), mf.T(z[i:i + chunk]).requires_grad_(True)
        r = mf.residuals(net, xt, zt, mf.T(DC[i:i + chunk]))
        for lst, v in zip((rx, rz, rc), r):
            lst.append(v.detach().cpu().numpy().ravel())
    return (np.concatenate(a) for a in (rx, rz, rc))


def evaluate_model(net, tests, ref, ctx):
    out = {"tests": {}}
    m0 = mf.net_metrics(net, 0.0)
    for c, case in tests.items():
        F = mf.net_eval(net, case["x"], case["z"], case["dc"])
        Y, zone = case["Y"], case["zone"]
        mc = mf.net_metrics(net, case["dc"])
        delta = {k: mc[k] - m0[k] for k in KEYS}
        mom = mf.momentum_with_cfd_R(net, ctx["rnet"][c], case["x"], case["z"], case["dc"], zone)
        out["tests"][c] = {
            "dc": case["dc"],
            "rmse": {zn: {v: float(np.sqrt(((F[zone == k, j] - Y[zone == k, j]) ** 2).mean()))
                          for j, v in enumerate(mf.VARS)} | {"n": int((zone == k).sum())}
                     for k, zn in enumerate(mf.ZONES)},
            "delta": delta, "abs": mc,
            "momentum_cfd_R": mom,
            "R_abs_err": {zn: {v: float(np.abs(F[zone == k, 3 + j] - Y[zone == k, 3 + j]).mean())
                               for j, v in enumerate(("uu", "uw", "ww"))}
                          | {"cfd_mean_abs": {v: float(np.abs(Y[zone == k, 3 + j]).mean())
                                              for j, v in enumerate(("uu", "uw", "ww"))}}
                          for k, zn in enumerate(mf.ZONES)}}
    # physics on 50,000 unseen points, DC in [0.02, 0.10]
    x, z, DC = ctx["unseen"]
    rx, rz, rc = residuals_on(net, x, z, DC)
    mom = np.hypot(rx, rz)
    out["unseen"] = {"n": len(x), "dc_range": [0.02, 0.10], "continuity_mean_abs": float(np.abs(rc).mean()),
                     "continuity_max_abs": float(np.abs(rc).max()), "momentum_mean_abs": float(mom.mean()),
                     "momentum_max_abs": float(mom.max())}
    for name, v in (("continuity", np.abs(rc)), ("momentum", mom)):
        top = np.argsort(-v)[:20]
        out["unseen"][f"worst20_{name}"] = [
            {"r": float(v[i]), "x": float(x[i]), "z": float(z[i]), "DC": float(DC[i]),
             "wall_dist": float(ctx["wd"][i]), "zone": mf.ZONES[ctx["zone_u"][i]]} for i in top]
    # DC sweep and the drag points
    out["dc_sweep"] = {f"{d:.2f}": mf.net_metrics(net, d) for d in np.round(np.arange(0, 0.1001, 0.01), 2)}
    out["dc_sweep"]["0.075"] = mf.net_metrics(net, 0.075)
    out["drag_slopes"] = drag_slopes(lambda d, k: out["dc_sweep"][f"{d:.3f}".rstrip("0").ljust(4, "0")][k])
    if net.structure == "quad":
        cx = np.concatenate([case["x"] for case in list(tests.values())[:1]])
        cz = np.concatenate([case["z"] for case in list(tests.values())[:1]])
        cz_zone = list(tests.values())[0]["zone"]
        out["quad_parts"] = mf.quad_parts_size(net, cx, cz, cz_zone)
    return out


def drag_slopes(get):
    """Segment slopes d(net drag)/dDC over DC 0, 0.02, 0.05, 0.075, 0.10 (net drag = wake drag incl. R_ss)."""
    out = {}
    for k in ("Cd_wake15", "Cd_wake20"):
        out[k] = {f"{a:g}-{b:g}": (get(b, k) - get(a, k)) / (b - a) for a, b in zip(DRAG_DC[:-1], DRAG_DC[1:])}
    return out


def criterion_A(delta, ref, case):
    rows, ok = {}, True
    for k in KEYS:
        r = ref["cases"][case][k]
        d, se, m = r["delta"], r["SE"], delta[k]
        sig = abs(d) > 2 * se
        sign_ok = (np.sign(m) == np.sign(d)) if sig else None
        tol = max(SIZE_FRAC[k] * abs(d), 2 * se)
        size_ok = abs(m - d) <= tol
        rows[k] = {"model": m, "cfd": d, "SE": se, "cfd_beyond_2SE": bool(sig),
                   "sign_ok": None if sign_ok is None else bool(sign_ok), "err": abs(m - d), "tol": tol,
                   "size_ok": bool(size_ok)}
        ok = ok and size_ok and (sign_ok is not False)
    return {"rows": rows, "pass": bool(ok)}


def criterion_B(p, t, case):
    P, Tw = p["tests"][case], t["tests"][case]
    fields = {}
    for zn in ("footprint", "bl"):
        for v in ("u", "w", "p"):
            a, b = P["rmse"][zn][v], Tw["rmse"][zn][v]
            fields[f"{zn} {v}"] = {"pinn": a, "twin": b, "ratio_twin_over_pinn": b / a, "pass": b / a >= 1.5}
    nf = sum(f["pass"] for f in fields.values())
    mp, mt = P["momentum_cfd_R"]["footprint+bl"], Tw["momentum_cfd_R"]["footprint+bl"]
    cp, ct = p["unseen"]["continuity_mean_abs"], t["unseen"]["continuity_mean_abs"]
    out = {"fields": fields, "fields_passing": int(nf), "fields_pass": nf >= 4,
           "momentum": {"pinn": mp, "twin": mt, "ratio": mt / mp, "pass": mt / mp >= 1.5},
           "continuity": {"pinn": cp, "twin": ct, "pass": cp < ct}}
    out["pass"] = bool(out["fields_pass"] and out["momentum"]["pass"] and out["continuity"]["pass"])
    return out


def outcome(B, A_pinn, tests):
    b = [B[c]["pass"] for c in tests]
    a = [A_pinn[c]["pass"] for c in tests]
    if all(b) and all(a):
        return "Physics improves prediction inside the trained range"
    if all(b):
        return "Physics improves physical consistency but not accuracy"
    if not any(b):
        return "No measurable benefit from physics"
    return "Mixed results across the two test DC values"


def per_dc_outcome(b, a):
    if b and a:
        return "Physics improves prediction inside the trained range"
    if b:
        return "Physics improves physical consistency but not accuracy"
    return "No measurable benefit from physics"


def evaluate_phase(phase):
    cfg = PHASES[phase]
    out = os.path.join(OUT, phase)
    ref = json.load(open(REF))
    up.steady.GEOMETRY = "smooth"
    train = mf.load_training(DATA, cfg["split"])
    tests = {c: load_case(c) for c in cfg["tests"]}
    for c, case in tests.items():
        assert c not in train["cases"], c
    x, z, DC = unseen_points()
    wd = up.wall_distance(torch.tensor(x), torch.tensor(z)).numpy().ravel()
    _, j = cKDTree(np.column_stack([train["x"], train["z"]])).query(np.column_stack([x, z]))
    ctx = {"unseen": (x, z, DC), "wd": wd, "zone_u": train["zone"][j], "rnet": {}, "rfit": {}}
    for c, case in tests.items():
        ctx["rnet"][c], ctx["rfit"][c] = mf.fit_R_smooth(case)
    # CFD consistency: integrated values from the cell means vs the reference (all five E2/E1 cases)
    cfd_check = {}
    base_m = mf.CellField(train["x"], train["z"], train["cases"]["base"]["Y"]).metrics()
    for c in ("dc002", "dc005", "dc0075", "dc010"):
        cc = load_case(c)
        m = mf.CellField(cc["x"], cc["z"], cc["Y"]).metrics()
        cfd_check[c] = {k: {"from_means": m[k] - base_m[k], "reference": ref["cases"][c][k]["delta"],
                            "SE": ref["cases"][c][k]["SE"]} for k in KEYS}
    res = {}
    for tag in cfg["jobs"]:
        net, meta = mf.load_net(os.path.join(out, f"meanflow_{tag}_best.pt"))
        res[tag] = evaluate_model(net, tests, ref, ctx)
        res[tag]["meta"] = {k: meta.get(k) for k in ("pde", "epoch", "w_bc_other", "data", "split", "structure",
                                                      "best_val", "scales")} | {"config": meta["config"]}
        print(f"[{phase}] evaluated {tag}", flush=True)
    crit = {"A": {}, "B": {}, "outcome_per_dc": {}}
    for tag in cfg["jobs"]:
        crit["A"][tag] = {c: criterion_A(res[tag]["tests"][c]["delta"], ref, c) for c in tests}
    for tag in [t for t in cfg["jobs"] if t != "dataonly"]:
        crit["B"][tag] = {c: criterion_B(res[tag], res["dataonly"], c) for c in tests}
    crit["outcome"] = outcome(crit["B"]["pinn"], crit["A"]["pinn"], tests)
    crit["outcome_per_dc"] = {c: per_dc_outcome(crit["B"]["pinn"][c]["pass"], crit["A"]["pinn"][c]["pass"])
                              for c in tests}
    crit["outcome_bc1"] = outcome(crit["B"]["pinn_bc1"], crit["A"]["pinn_bc1"], tests) if "pinn_bc1" in crit["B"] else None
    cfd = {"abs": {c: {k: cfd_abs(ref, c, k) for k in KEYS} for c in CASE_DC},
           "drag_slopes": drag_slopes(lambda d, k: cfd_abs(ref, [c for c, v in CASE_DC.items() if v == d][0], k))}
    json.dump({"phase": phase, "results": res, "criteria": crit, "cfd": cfd, "cfd_check": cfd_check,
               "R_fit_norm_mse": ctx["rfit"]}, open(os.path.join(out, "eval.json"), "w"), indent=1, default=float)
    print(json.dumps({"outcome": crit["outcome"], "per_dc": crit["outcome_per_dc"],
                      "B": {t: {c: v[c]["pass"] for c in tests} for t, v in crit["B"].items()},
                      "A": {t: {c: v[c]["pass"] for c in tests} for t, v in crit["A"].items()}}, indent=1), flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "eval"))
    ap.add_argument("--phases", nargs="*", default=["e2", "e1"])
    ap.add_argument("--phase", default="e2")
    ap.add_argument("--epochs", type=int, default=80_000)
    ap.add_argument("--max-parallel", type=int, default=3)
    ap.add_argument("--out", default=None, help="output root (default anchor points/meanflow_final)")
    args = ap.parse_args(argv[1:])
    global OUT
    if args.out:
        OUT = args.out
    if args.cmd == "eval":
        return evaluate_phase(args.phase)
    for ph in args.phases:
        run_phase(ph, args.epochs, args.max_parallel)


if __name__ == "__main__":
    main(sys.argv)
