"""Surrogate amendment S2 (2 Dec 2026): selection on the training DC values (no fresh data) and STEP D on the fresh
CFD points (DC 0.035, 0.06). Rules fixed in SURROGATE_FROZEN.md, "Amendment (2 Dec): S2"; evaluation only.

    py surrogate_eval_s2.py select          # S2 or pinn_bc1; md5s; writes anchor points/surrogate_s2/selection_s2.json
    py surrogate_eval_s2.py fresh           # STEP D; writes anchor points/surrogate_s2/eval_s2.json

Models
  a    S2 (final)                       a-t  S2-twin (final)
  b    pinn_bc1 (E2, far field 1.0, final)   b-t  E2 twin (e2/meanflow_dataonly.pt, final, far field 0.1)
  c    quadratic through zero, s = DC/0.10, unweighted least squares on the CFD changes at 0.02, 0.05, 0.075, 0.10
  c2   quadratic through zero, exact through the CFD changes at 0.05 and 0.10 (a/2 + b/4 = y(0.05), a + b = y(0.10))
  d    E2 PINN (far field 0.1, final checkpoint, matched to b-t)
  e    S1b as frozen (857a19c), reported only
(b) vs (b-t): far field 1.0 vs 0.1 differs besides the physics; (d) vs (b-t) is the matched far-field-0.1 pair.
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
from scipy.spatial import cKDTree

import unsteady_pinn as up
import meanflow as mf
import meanflow_e2 as e2
import surrogate_eval as se

OUT = os.path.join("anchor points", "surrogate_s2")
FRESH_NPZ = os.path.join(se.FRESH_DIR, "meanflow_fresh_20_40.npz")
FRESH_REF = os.path.join(se.FRESH_DIR, "reference_fresh_20_40.json")
MD5_EXPECTED = {FRESH_NPZ: "8172e7d931956e81dca70250f5c802b8", FRESH_REF: "42ce9e286275a46413cdaa0739fd6c5a"}
CFD_UNAMBIGUOUS_EXPECTED = {"wake": 30, "surface": 25}
E2D = os.path.join(e2.OUT, "e2")
NETS = {"a": os.path.join(OUT, "s2_pinn.pt"),
        "a-t": os.path.join(OUT, "s2_twin.pt"),
        "b": os.path.join(E2D, "meanflow_pinn_bc1.pt"),
        "b-t": os.path.join(E2D, "meanflow_dataonly.pt"),
        "d": os.path.join(E2D, "meanflow_pinn.pt"),
        "e": os.path.join(se.OUT, "s1b_pinn_best.pt")}
LABEL = {"a": "S2", "a-t": "S2-twin", "b": "pinn_bc1", "b-t": "E2 twin", "c": "quad fit (4 pts)",
         "c2": "quad fit (0.05, 0.10)", "d": "E2 PINN (ff 0.1)", "e": "S1b (frozen, reported only)"}
HELD_OUT_MODELS = ("b", "b-t", "c2", "d")          # trained on DC 0, 0.05, 0.10 only
HELD_OUT = {"dc002": 0.02, "dc0075": 0.075}
PAIRS = (("a", "a-t"), ("b", "b-t"), ("d", "b-t"))
PAIR_NOTE = ("far field 1.0 vs 0.1 differs besides the physics; (d) vs (b-t) is the matched far-field-0.1 pair")


class QuadFit2:
    """delta(DC) = a s + b s^2 exactly through the CFD changes at DC 0.05 (s = 0.5) and 0.10 (s = 1)."""

    def __init__(self, cfd):
        self.coef = {}
        A = np.array([[0.5, 0.25], [1.0, 1.0]])
        for k in se.KEYS:
            self.coef[k] = np.linalg.solve(A, [cfd["dc005"][k][0], cfd["dc010"][k][0]])

    def delta(self, dc, k):
        s = dc / mf.DC_MAX
        a, b = self.coef[k]
        return float(a * s + b * s * s)


# --- criteria -----------------------------------------------------------------------------
def force_rows(model, cfd, cases):
    """Per case: wake drags |m - CFD| <= max(30% |CFD|, 2 SE) and sign right; Cl_p, Cd_p <= max(50% |CFD|, 2 SE),
    sign right where |CFD| > 2 SE; Cd_f reported."""
    out = {}
    for c, dc in cases.items():
        rows = {}
        for k in se.KEYS:
            d, sd = cfd[c][k]
            m = model.delta(dc, k)
            row = {"model": m, "cfd": d, "SE": sd, "err": abs(m - d), "cfd_beyond_2SE": bool(abs(d) > 2 * sd)}
            if k in se.TOL:
                row["tol"] = max(se.TOL[k] * abs(d), 2 * sd)
                row["size_ok"] = bool(row["err"] <= row["tol"])
                if k in se.WAKE:
                    row["sign_ok"] = bool(np.sign(m) == np.sign(d))
                else:
                    row["sign_ok"] = bool(np.sign(m) == np.sign(d)) if abs(d) > 2 * sd else None
                row["pass"] = bool(row["size_ok"] and row["sign_ok"] is not False)
            rows[k] = row
        out[c] = {"dc": dc, "rows": rows, "wake_pass": all(rows[k]["pass"] for k in se.WAKE),
                  "Cl_p_pass": rows["Cl_p"]["pass"], "Cd_p_pass": rows["Cd_p"]["pass"]}
    return out


def sign_rule(model, ref):
    """Selection (ii): right sign of dCd_wake15, dCd_wake20 at the four training DC values; of dCl_p, dCd_p where
    |CFD| > 2 SE."""
    rows, ok = [], True
    for c, dc in se.KNOWN.items():
        for k in ("Cl_p", "Cd_p", "Cd_wake15", "Cd_wake20"):
            d, sd = ref["cases"][c][k]["delta"], ref["cases"][c][k]["SE"]
            m = model.delta(dc, k)
            applies = k in se.WAKE or abs(d) > 2 * sd
            right = bool(np.sign(m) == np.sign(d))
            rows.append({"case": c, "dc": dc, "key": k, "model": m, "cfd": d, "SE": sd, "applies": applies,
                         "sign_ok": right})
            if applies and not right:
                ok = False
    return {"rows": rows, "pass": ok}


class PairSE:
    """pair_SE / pair_SE_surface: 21 keys "a|b", a < b, over the seven CFD DC values; values = SE of the direct
    run-to-run difference."""

    def __init__(self, tab, kind):
        self.kind, self.tab = kind, {}
        dcs = set(se.CONTROL_DC)
        for key, v in tab.items():
            a, b = (round(float(t), 4) for t in key.split("|"))
            assert a < b and a in dcs and b in dcs, (kind, key)
            self.tab[(a, b)] = float(v["SE"] if isinstance(v, dict) else v)
        assert len(self.tab) == 21 == len(tab), (kind, len(tab))

    def __call__(self, a, b):
        a, b = round(a, 4), round(b, 4)
        return self.tab[(min(a, b), max(a, b))]


def verdict(fr, sl, ct):
    forces = all(fr[c]["wake_pass"] and fr[c]["Cl_p_pass"] for c in se.FRESH)
    return {"forces_pass_both": forces, "slope_pass": sl["pass"], "control_pass": ct["pass"],
            "control_inconclusive": ct["inconclusive"], "working": bool(forces and sl["pass"] and ct["pass"])}


# --- selection ----------------------------------------------------------------------------
def select():
    ref = json.load(open(se.REF))
    res = {}
    for tag in ("a", "b"):
        m = se.NetModel(NETS[tag])
        res[tag] = {"slope": se.slope_test(m), "signs": sign_rule(m, ref)}
        res[tag]["pass"] = bool(res[tag]["slope"]["pass"] and res[tag]["signs"]["pass"])
        bad = [(r["case"], r["key"]) for r in res[tag]["signs"]["rows"] if r["applies"] and not r["sign_ok"]]
        print(f"{LABEL[tag]}: slope {'decreasing everywhere' if res[tag]['slope']['pass'] else 'NOT decreasing'} "
              f"({res[tag]['slope']['n_nonnegative']} non-decreasing steps); wrong signs {bad}", flush=True)
    chosen = "S2" if res["a"]["pass"] else "pinn_bc1"
    md5s = {LABEL[t]: {"path": NETS[t], "md5": se.md5(NETS[t])} for t in ("a", "a-t", "b", "d", "b-t")}
    out = {"rule": "S2 if (i) its dCd_wake15 decreases at every step on DC 0:0.005:0.10 and (ii) right signs at the "
                   "training DC values; else pinn_bc1. Twin: S2-twin with S2, E2 twin with pinn_bc1.",
           "chosen": chosen, "twin": "S2-twin" if chosen == "S2" else "E2 twin", "checks": res, "md5": md5s,
           "info": {t: json.load(open(os.path.join(OUT, f"s2_{t}_info.json"))) for t in ("pinn", "twin")}}
    json.dump(out, open(os.path.join(OUT, "selection_s2.json"), "w"), indent=1, default=float)
    print(f"chosen: {chosen} (twin: {out['twin']})")
    for k, v in md5s.items():
        print(f"  md5 {k}: {v['md5']}  {v['path']}")


# --- STEP D -------------------------------------------------------------------------------
def check_files():
    for p, want in MD5_EXPECTED.items():
        got = se.md5(p)
        if got != want:
            raise SystemExit(f"STOP: md5 of {p} is {got}, expected {want}")
    fref = json.load(open(FRESH_REF))
    pairs = {"wake": PairSE(fref["pair_SE"], "wake"), "surface": PairSE(fref["pair_SE_surface"], "surface")}
    return fref, pairs


def cfd_table(ref, fref):
    t = {"base": {k: (0.0, 0.0) for k in se.KEYS}}
    for c in se.KNOWN:
        t[c] = {k: (ref["cases"][c][k]["delta"], ref["cases"][c][k]["SE"]) for k in se.KEYS}
    for c in se.FRESH:
        t[c] = {k: (fref["cases"][c][k]["delta"], fref["cases"][c][k]["SE"]) for k in se.KEYS}
    return t


def head_to_head(nets, ref):
    up.steady.GEOMETRY = "smooth"
    train = mf.load_training(e2.DATA, "s1")
    tests = {c: se.load_fresh_case(c, FRESH_NPZ) for c in se.FRESH}
    x, z, DC = e2.unseen_points()
    wd = up.wall_distance(torch.tensor(x), torch.tensor(z)).numpy().ravel()
    _, j = cKDTree(np.column_stack([train["x"], train["z"]])).query(np.column_stack([x, z]))
    ctx = {"unseen": (x, z, DC), "wd": wd, "zone_u": train["zone"][j], "rnet": {}, "rfit": {}}
    for c, case in tests.items():
        ctx["rnet"][c], ctx["rfit"][c] = mf.fit_R_smooth(case)
    res = {}
    for tag in ("a", "a-t", "b", "b-t", "d"):
        print(f"  head-to-head: evaluating {LABEL[tag]}", flush=True)
        res[tag] = e2.evaluate_model(nets[tag].net, tests, ref, ctx)
    comp = {f"{p}|{t}": {c: e2.criterion_B(res[p], res[t], c) for c in se.FRESH} for p, t in PAIRS}
    base = mf.CellField(train["x"], train["z"], train["cases"]["base"]["Y"]).metrics()
    check = {c: {k: mf.CellField(tc["x"], tc["z"], tc["Y"]).metrics()[k] - base[k] for k in se.KEYS}
             for c, tc in tests.items()}
    return res, comp, ctx["rfit"], check


def fresh():
    fref, pairs = check_files()
    ref = json.load(open(se.REF))
    cfd = cfd_table(ref, fref)
    nets = {t: se.NetModel(p) for t, p in NETS.items()}
    models = {**nets, "c": se.QuadFit(cfd), "c2": QuadFit2(cfd)}
    ctrl = se.cfd_control(cfd, pairs["wake"])
    ctrl_s = se.cfd_control(cfd, pairs["surface"])
    n_w, n_s = sum(r["unambiguous"] for r in ctrl), sum(r["unambiguous"] for r in ctrl_s)
    print(f"CFD control: {n_w} of 61 unambiguous (wake), {n_s} of 61 (surface)", flush=True)
    if (n_w, n_s) != (CFD_UNAMBIGUOUS_EXPECTED["wake"], CFD_UNAMBIGUOUS_EXPECTED["surface"]):
        json.dump({"control_cfd": ctrl, "control_cfd_surface": ctrl_s}, open(os.path.join(OUT, "control_stop.json"), "w"),
                  indent=1, default=float)
        raise SystemExit(f"STOP: CFD control counts {n_w} / {n_s} differ from the expected 30 / 25")
    gm = {f"{x:g}": float(mf.gate_mean(x)[0]) for x in se.CONTROL_DC}
    out = {"cfd": cfd, "control_cfd": ctrl, "control_cfd_surface": ctrl_s, "gate_mean": gm,
           "C_T": {k: v * se.C_T_PER_GATE for k, v in gm.items()},
           "quad_coef": {"c": {k: v.tolist() for k, v in models["c"].coef.items()},
                         "c2": {k: v.tolist() for k, v in models["c2"].coef.items()}},
           "labels": LABEL, "pair_note": PAIR_NOTE, "models": {}}
    for tag, m in models.items():
        fr = force_rows(m, cfd, se.FRESH)
        sl = se.slope_test(m)
        ct = se.control_test(m, ctrl)
        r = {"forces": fr, "slope": sl, "control": ct, "control_surface": se.control_test(m, ctrl_s, "surface"),
             "verdict": verdict(fr, sl, ct)}
        if tag in HELD_OUT_MODELS:
            r["held_out_not_fresh"] = force_rows(m, cfd, HELD_OUT)
        if tag in nets:
            r["meta"] = {k: nets[tag].meta.get(k) for k in ("epoch", "best_val", "w_bc_other", "pde", "split")}
            r["sweep"] = {f"{x:.3f}": m.metrics(x) for x in sorted({0.0, *se.FRESH.values(), *se.KNOWN.values()})}
        out["models"][tag] = r
        print(f"[{tag}] {LABEL[tag]}: {r['verdict']}", flush=True)
    res, comp, rfit, check = head_to_head(nets, ref)
    out["head_to_head"] = {"results": res, "comparison": comp, "R_fit_norm_mse": rfit,
                           "cfd_check": {c: {k: {"from_means": check[c][k], "reference": cfd[c][k][0],
                                                 "SE": cfd[c][k][1]} for k in se.KEYS} for c in se.FRESH}}
    json.dump(out, open(os.path.join(OUT, "eval_s2.json"), "w"), indent=1, default=float)
    print("done")


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "fresh"))
    a = ap.parse_args(argv[1:])
    select() if a.cmd == "select" else fresh()


if __name__ == "__main__":
    main(sys.argv)
