"""Working surrogate S1: evaluation on the fresh CFD points (DC 0.035 and 0.06). Criteria fixed before the fresh file
was opened (see SURROGATE_FROZEN.md); evaluation only, nothing trains here.

Models: the chosen S1 PINN variant (S1b or S1c, STEP C selection) and its twin (best checkpoints), the quadratic
through zero, s = DC/0.10, fitted by unweighted least squares to the four CFD changes at DC 0.02, 0.05, 0.075, 0.10 of
each integrated quantity, and the E2 PINN (far field 0.1) and E2 twin as they are (their scored best checkpoints).

Quantities: changes against DC 0 of Cl_p, Cd_p, Cd_f, Cd_wake15, Cd_wake20 (wake drag including R_ss), network path
(`meanflow.net_metrics`) as in E2. CFD changes and SE: reference_20_40.json (DC 0.02-0.10) and
reference_fresh_20_40.json (DC 0.035, 0.06).

Per fresh DC, each model:
  wake drags: |m - CFD| <= max(30% |CFD|, 2 SE) and the sign right;
  Cl_p, Cd_p: |m - CFD| <= max(50% |CFD|, 2 SE); sign right where |CFD| > 2 SE.
Slope: delta Cd_wake15 on DC = 0, 0.005, ..., 0.10 decreases at every step.
Control: on the seven CFD DC values, J(DC; w) = dCd_wake15(DC) + w DC, w = 0 ... 0.030 step 0.0005; a weight counts
when the CFD optimum is unambiguous: J(second) - J(best) > 2 SE_pair(best, second), SE_pair from "pair_SE" in the fresh
reference (the SE of the direct run-to-run difference; a pair with DC 0: that case's SE vs the baseline). Match fraction
of the model's argmin; fewer than 10 unambiguous weights = inconclusive.
Secondary control (not part of "working"): the same with J from surface net drag dCd_p + dCd_f - C_T(DC),
C_T = gate_mean(DC) x 0.0072427, SE_pair from "pair_SE_surface".
Working: wake-drag and Cl_p criteria pass at both fresh DC values, slope negative everywhere, control match >= 90% (or
the control test inconclusive, stated).

    py surrogate_eval.py --select           # STEP C: score the S1b and S1c PINNs at the four training DC values
    py surrogate_eval.py --fresh <meanflow_fresh_20_40.npz> --fresh-ref <reference_fresh_20_40.json>
Writes anchor points/surrogate_s1/selection.json and chosen.json (--select); eval.json.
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

OUT = os.path.join("anchor points", "surrogate_s1")
REF = os.path.join(mf.DATA_DIR, "final", "reference_20_40.json")
FRESH_DIR = os.path.join(mf.DATA_DIR, "fresh")
KEYS = ("Cl_p", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20")
KNOWN = {"dc002": 0.02, "dc005": 0.05, "dc0075": 0.075, "dc010": 0.10}
FRESH = {"dc0035": 0.035, "dc006": 0.06}
CONTROL_DC = (0.0, 0.02, 0.035, 0.05, 0.06, 0.075, 0.10)
SLOPE_DC = np.round(np.arange(0, 0.1001, 0.005), 3)
W_GRID = np.round(np.arange(0, 0.030 + 1e-12, 0.0005), 4)
TOL = {"Cl_p": 0.5, "Cd_p": 0.5, "Cd_wake15": 0.3, "Cd_wake20": 0.3}
WAKE = ("Cd_wake15", "Cd_wake20")
C_T_PER_GATE = 0.0072427
SCORED = ("Cl_p", "Cd_p", "Cd_wake15", "Cd_wake20")
E2_NETS = {"e2_pinn": os.path.join(e2.OUT, "e2", "meanflow_pinn_best.pt"),
           "e2_twin": os.path.join(e2.OUT, "e2", "meanflow_dataonly_best.pt")}
WARM_PINN = os.path.join(e2.OUT, "e2", "meanflow_pinn_bc1.pt")
WARM_TWIN = os.path.join(e2.OUT, "e2", "meanflow_dataonly.pt")
CHOSEN = os.path.join(OUT, "chosen.json")
WORKING_MODELS = ("s1_pinn", "s1_twin", "quad_fit")


def s1_paths(variant):
    """Best checkpoints of S1 variant b or c; "e2" = option 1 (S1 = E2: the warm starts, pinn_bc1 and data-only final)."""
    if variant == "e2":
        return {"s1_pinn": WARM_PINN, "s1_twin": WARM_TWIN}
    return {"s1_pinn": os.path.join(OUT, f"s1{variant}_pinn_best.pt"),
            "s1_twin": os.path.join(OUT, f"s1{variant}_dataonly_best.pt")}


def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --- CFD reference ------------------------------------------------------------------------
def cfd_table(ref, fref):
    """{case: {k: (delta, SE)}} for the known and fresh cases, plus base (0, 0)."""
    t = {"base": {k: (0.0, 0.0) for k in KEYS}}
    for c in KNOWN:
        t[c] = {k: (ref["cases"][c][k]["delta"], ref["cases"][c][k]["SE"]) for k in KEYS}
    for c in FRESH:
        t[c] = {k: (fref["cases"][c][k]["delta"], fref["cases"][c][k]["SE"]) for k in KEYS}
    return t


CASE_OF = {0.0: "base", **{v: c for c, v in KNOWN.items()}, **{v: c for c, v in FRESH.items()}}


# --- models as delta(DC, key) -------------------------------------------------------------
class NetModel:
    def __init__(self, path):
        self.net, self.meta = mf.load_net(path)
        self._m = {}

    def metrics(self, dc):
        dc = round(float(dc), 4)
        if dc not in self._m:
            self._m[dc] = mf.net_metrics(self.net, dc)
        return self._m[dc]

    def delta(self, dc, k):
        return self.metrics(dc)[k] - self.metrics(0.0)[k]


class QuadFit:
    """delta(DC) = a s + b s^2, s = DC / 0.10, unweighted least squares through zero on the four CFD changes at
    DC 0.02, 0.05, 0.075, 0.10."""

    def __init__(self, cfd):
        s = np.array([v / mf.DC_MAX for v in KNOWN.values()])
        A = np.column_stack([s, s * s])
        self.coef = {}
        for k in KEYS:
            y = np.array([cfd[c][k][0] for c in KNOWN])
            self.coef[k] = np.linalg.lstsq(A, y, rcond=None)[0]

    def delta(self, dc, k):
        s = dc / mf.DC_MAX
        a, b = self.coef[k]
        return float(a * s + b * s * s)


# --- criteria -----------------------------------------------------------------------------
def force_criteria(model, cfd):
    out = {}
    for c, dc in FRESH.items():
        rows = {}
        for k in KEYS:
            d, se = cfd[c][k]
            m = model.delta(dc, k)
            row = {"model": m, "cfd": d, "SE": se, "err": abs(m - d), "cfd_beyond_2SE": bool(abs(d) > 2 * se)}
            if k in TOL:
                row["tol"] = max(TOL[k] * abs(d), 2 * se)
                row["size_ok"] = bool(row["err"] <= row["tol"])
                if k in WAKE:
                    row["sign_ok"] = bool(np.sign(m) == np.sign(d))
                else:
                    row["sign_ok"] = bool(np.sign(m) == np.sign(d)) if abs(d) > 2 * se else None
                row["pass"] = bool(row["size_ok"] and row["sign_ok"] is not False)
            rows[k] = row
        out[c] = {"rows": rows,
                  "wake_pass": all(rows[k]["pass"] for k in WAKE),
                  "Cl_p_pass": rows["Cl_p"]["pass"],
                  "Cd_p_pass": rows["Cd_p"]["pass"]}
    return out


def slope_test(model):
    d = np.array([model.delta(x, "Cd_wake15") for x in SLOPE_DC])
    steps = np.diff(d) / np.diff(SLOPE_DC)
    return {"dc": SLOPE_DC.tolist(), "delta_wake15": d.tolist(), "slopes": steps.tolist(),
            "n_nonnegative": int((steps >= 0).sum()), "pass": bool((steps < 0).all())}


def c_t(dc):
    """C_T(DC) = gate_mean(DC) x 0.0072427 (gate integrated over one period)."""
    return float(mf.gate_mean(dc)[0]) * C_T_PER_GATE


def control_series(src, kind):
    """J at w = 0 on the control DC values: kind "wake" = dCd_wake15; "surface" = dCd_p + dCd_f - C_T(DC).
    src: the CFD table (dict) or a model with .delta."""
    dcs = CONTROL_DC
    if isinstance(src, dict):
        get = lambda x, k: src[CASE_OF[x]][k][0]
    else:
        get = src.delta
    if kind == "wake":
        return np.array([get(x, "Cd_wake15") for x in dcs])
    return np.array([get(x, "Cd_p") + get(x, "Cd_f") - c_t(x) for x in dcs])


class PairSE:
    """SE of the direct run-to-run difference of two CFD cases, from the fresh reference: kind "wake" ("pair_SE") or
    "surface" ("pair_SE_surface"). A pair with DC 0 uses the table entry if present, else that case's SE vs the
    baseline (se0[case])."""

    def __init__(self, tab, kind, se0):
        self.kind, self.tab, self.se0 = kind, tab, se0

    def __call__(self, a, b):
        ca, cb = CASE_OF[round(a, 4)], CASE_OF[round(b, 4)]
        for x, y in ((ca, cb), (cb, ca)):
            for key in (f"{x}|{y}", f"{x}-{y}", f"{x},{y}", f"{x}_{y}", f"{x}:{y}", f"{x} {y}", f"{x}/{y}"):
                if key in self.tab:
                    v = self.tab[key]
                    return float(v["SE"] if isinstance(v, dict) else v)
            if isinstance(self.tab.get(x), dict) and y in self.tab[x]:
                v = self.tab[x][y]
                return float(v["SE"] if isinstance(v, dict) else v)
        if "base" in (ca, cb):
            return float(self.se0[cb if ca == "base" else ca])
        raise KeyError(f"pair SE for ({ca}, {cb}) not found in the {self.kind} table")


def cfd_control(cfd, pair_se):
    dcs = np.array(CONTROL_DC)
    d = control_series(cfd, pair_se.kind)
    rows = []
    for w in W_GRID:
        J = d + w * dcs
        o = np.argsort(J)
        b, s = o[0], o[1]
        gap, se = J[s] - J[b], pair_se(float(dcs[b]), float(dcs[s]))
        rows.append({"w": float(w), "cfd_opt": float(dcs[b]), "second": float(dcs[s]), "gap": float(gap),
                     "SE_pair": float(se), "need": float(2 * se), "unambiguous": bool(gap > 2 * se)})
    return rows


def control_test(model, ctrl, kind="wake"):
    dcs = np.array(CONTROL_DC)
    d = control_series(model, kind)
    out, hits, n = [], 0, 0
    for r in ctrl:
        mo = float(dcs[np.argmin(d + r["w"] * dcs)])
        out.append({"w": r["w"], "model_opt": mo, "cfd_opt": r["cfd_opt"], "unambiguous": r["unambiguous"]})
        if r["unambiguous"]:
            n += 1
            hits += mo == r["cfd_opt"]
    frac = hits / n if n else float("nan")
    return {"model_J_w0": dict(zip(map(str, CONTROL_DC), d.tolist())), "per_w": out, "n_unambiguous": n,
            "matches": hits, "match_fraction": frac, "inconclusive": n < 10,
            "pass": bool(n < 10 or frac >= 0.9)}


def verdict(fc, sl, ct):
    forces = all(fc[c]["wake_pass"] and fc[c]["Cl_p_pass"] for c in FRESH)
    ok = forces and sl["pass"] and ct["pass"]
    return {"forces_pass_both": forces, "slope_pass": sl["pass"], "control_pass": ct["pass"],
            "control_inconclusive": ct["inconclusive"], "working": bool(ok)}


# --- fresh fields (head-to-head, not part of "working") -----------------------------------
def load_fresh_case(prefix, path):
    """One fresh case at its in-domain cells: EVALUATION ONLY. Cell geometry and zones from the fresh file when it
    carries them, else from the final file (same mesh, checked by size)."""
    with np.load(path) as d, np.load(e2.DATA) as f:
        g = d if "x" in d.files else f
        x, z = np.asarray(g["x"]), np.asarray(g["z"])
        zsrc = d if "zone_footprint" in d.files else f
        zone = np.where(zsrc["zone_footprint"], 0, np.where(zsrc["zone_bl"], 1, np.where(zsrc["zone_wake"], 2, 3)))
        Um, pm, R = d[f"{prefix}_Um"], d[f"{prefix}_pm"], d[f"{prefix}_R"]
    assert len(Um) == len(x) == len(zone), (prefix, len(Um), len(x), len(zone))
    keep = mf.in_domain(x, z)
    Y = np.column_stack([Um[:, 0], Um[:, 1], pm, R[:, 0], R[:, 1], R[:, 2]])
    return {"x": x[keep], "z": z[keep], "Y": Y[keep], "zone": zone[keep], "dc": FRESH[prefix]}


def head_to_head(models, fresh_path, ref):
    up.steady.GEOMETRY = "smooth"
    train = mf.load_training(e2.DATA, "s1")
    tests = {c: load_fresh_case(c, fresh_path) for c in FRESH}
    x, z, DC = e2.unseen_points()
    wd = up.wall_distance(torch.tensor(x), torch.tensor(z)).numpy().ravel()
    _, j = cKDTree(np.column_stack([train["x"], train["z"]])).query(np.column_stack([x, z]))
    ctx = {"unseen": (x, z, DC), "wd": wd, "zone_u": train["zone"][j], "rnet": {}, "rfit": {}}
    for c, case in tests.items():
        ctx["rnet"][c], ctx["rfit"][c] = mf.fit_R_smooth(case)
    res = {tag: e2.evaluate_model(models[tag].net, tests, ref, ctx) for tag in ("s1_pinn", "s1_twin")}
    comp = {c: e2.criterion_B(res["s1_pinn"], res["s1_twin"], c) for c in FRESH}
    # CFD consistency: changes integrated from the fresh cell means vs the fresh reference
    base = mf.CellField(train["x"], train["z"], train["cases"]["base"]["Y"]).metrics()
    check = {c: {k: mf.CellField(t["x"], t["z"], t["Y"]).metrics()[k] - base[k] for k in KEYS}
             for c, t in tests.items()}
    return res, comp, ctx["rfit"], check


def selection_score(model, ref):
    """STEP C: sum over the four training DC values and Cl_p, Cd_p, Cd_wake15, Cd_wake20 of
    |model change - CFD change| / max(|CFD change|, 2 SE). Cd_f is reported, not scored."""
    rows, score = {}, 0.0
    for c, dc in KNOWN.items():
        rows[c] = {}
        for k in KEYS:
            d, se = ref["cases"][c][k]["delta"], ref["cases"][c][k]["SE"]
            m = model.delta(dc, k)
            rows[c][k] = {"model": m, "cfd": d, "SE": se, "term": abs(m - d) / max(abs(d), 2 * se)}
            if k in SCORED:
                score += rows[c][k]["term"]
    return {"score": score, "rows": rows, "Cd_f_terms_not_scored": sum(rows[c]["Cd_f"]["term"] for c in KNOWN)}


def select():
    ref = json.load(open(REF))
    out = {"variants": {}, "context": {}}
    for v in ("b", "c"):
        info = {t: json.load(open(os.path.join(OUT, f"s1{v}_{t}_info.json"))) for t in ("pinn", "dataonly")}
        paths = s1_paths(v)
        sc = {t: selection_score(NetModel(paths[f"s1_{t}"]), ref) for t in ("pinn", "twin")}
        out["variants"][v] = {"info": info, "pinn": sc["pinn"], "twin": sc["twin"],
                              "md5": {t: md5(p) for t, p in paths.items()},
                              "pinn_beats_warm_start": bool(info["pinn"]["best_val_epoch"] > 0),
                              "twin_beats_warm_start": bool(info["dataonly"]["best_val_epoch"] > 0)}
        print(f"S1{v}: PINN score {sc['pinn']['score']:.4f} (best epoch {info['pinn']['best_val_epoch']}, "
              f"val {info['pinn']['best_val']:.5g}, warm start {info['pinn']['val_at_warm_start']:.5g}); twin score "
              f"{sc['twin']['score']:.4f} (best epoch {info['dataonly']['best_val_epoch']})", flush=True)
    for tag, p in {"warm_pinn_bc1": WARM_PINN, "warm_twin": WARM_TWIN, **E2_NETS}.items():
        out["context"][tag] = selection_score(NetModel(p), ref)
        print(f"{tag}: score {out['context'][tag]['score']:.4f}", flush=True)
    ok = [v for v in ("b", "c") if out["variants"][v]["pinn_beats_warm_start"]]
    chosen = min(ok, key=lambda v: out["variants"][v]["pinn"]["score"]) if ok else "e2"
    out["chosen"] = chosen
    out["rule"] = ("lower PINN score wins and its twin goes with it; a variant whose PINN did not beat its warm start "
                   "under its own validation is not eligible; neither eligible -> option 1 (S1 = E2)")
    json.dump(out, open(os.path.join(OUT, "selection.json"), "w"), indent=1, default=float)
    json.dump({"variant": chosen, **s1_paths(chosen)}, open(CHOSEN, "w"), indent=1)
    print(f"chosen: {chosen}", flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", default=os.path.join(FRESH_DIR, "meanflow_fresh_20_40.npz"))
    ap.add_argument("--fresh-ref", default=os.path.join(FRESH_DIR, "reference_fresh_20_40.json"))
    ap.add_argument("--select", action="store_true", help="STEP C: score the S1b and S1c PINNs, write chosen.json")
    ap.add_argument("--self-check", action="store_true",
                    help="before the fresh file: control rule on the five known points only")
    a = ap.parse_args(argv[1:])
    if a.select:
        return select()
    ref = json.load(open(REF))
    if a.self_check:
        global CONTROL_DC
        CONTROL_DC = (0.0, 0.02, 0.05, 0.075, 0.10)
        t = {"base": {k: (0.0, 0.0) for k in KEYS}}
        t.update({c: {k: (ref["cases"][c][k]["delta"], ref["cases"][c][k]["SE"]) for k in KEYS} for c in KNOWN})
        se = {c: t[c]["Cd_wake15"][1] for c in t}
        def naive(a, b):
            return float(np.hypot(se[CASE_OF[round(a, 4)]], se[CASE_OF[round(b, 4)]]))
        naive.kind = "wake"
        ctrl = cfd_control(t, naive)
        print(f"known five points, superseded sqrt(SE_a^2 + SE_b^2) rule: {sum(r['unambiguous'] for r in ctrl)} of "
              f"{len(ctrl)} weights unambiguous")
        return
    fref = json.load(open(a.fresh_ref))
    cfd = cfd_table(ref, fref)
    chosen = json.load(open(CHOSEN))
    models = {tag: NetModel(p) for tag, p in {**s1_paths(chosen["variant"]), **E2_NETS}.items()}
    models["quad_fit"] = QuadFit(cfd)
    se0 = {c: cfd[c]["Cd_wake15"][1] for c in cfd}
    ctrl = cfd_control(cfd, PairSE(fref["pair_SE"], "wake", se0))
    ctrl_s = cfd_control(cfd, PairSE(fref["pair_SE_surface"], "surface", {}))
    gm = {f"{x:g}": float(mf.gate_mean(x)[0]) for x in CONTROL_DC}
    out = {"chosen": chosen, "cfd": cfd, "control_cfd": ctrl, "control_cfd_surface": ctrl_s, "gate_mean": gm,
           "C_T": {k: v * C_T_PER_GATE for k, v in gm.items()},
           "quad_coef": {k: v.tolist() for k, v in models["quad_fit"].coef.items()}, "models": {}}
    for tag, m in models.items():
        fc, sl, ct = force_criteria(m, cfd), slope_test(m), control_test(m, ctrl)
        r = {"forces": fc, "slope": sl, "control": ct, "control_surface": control_test(m, ctrl_s, "surface"),
             "verdict": verdict(fc, sl, ct)}
        if isinstance(m, NetModel):
            r["meta"] = {k: m.meta.get(k) for k in ("epoch", "best_val", "w_bc_other", "pde", "split")}
            r["fresh_sweep"] = {f"{x:.3f}": m.metrics(x) for x in sorted({0.0, *FRESH.values(), *KNOWN.values()})}
        out["models"][tag] = r
        print(f"[{tag}] {r['verdict']}", flush=True)
    res, comp, rfit, check = head_to_head(models, a.fresh, ref)
    out["head_to_head"] = {"results": res, "comparison": comp, "R_fit_norm_mse": rfit,
                           "cfd_check": {c: {k: {"from_means": check[c][k], "reference": cfd[c][k][0],
                                                 "SE": cfd[c][k][1]} for k in KEYS} for c in FRESH}}
    json.dump(out, open(os.path.join(OUT, "eval.json"), "w"), indent=1, default=float)
    print(json.dumps({t: out["models"][t]["verdict"] for t in out["models"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv)
