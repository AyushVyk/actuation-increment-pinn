"""S3 evaluation on the bundle7 fresh points (DC 0.0275, 0.085). Criteria fixed before the test simulations (bundle7) existed;
models frozen in SURROGATE_S3_FROZEN.md (8451a48). Evaluation only; nothing trains here.

Models (force changes as delta(DC, key)):
  s3      S3 PINN, final (s3_pinn.pt)           S3 force path (exact difference form, P2)
  s3-t    S3-twin, final (s3_twin.pt)           S3 force path
  quad    quadratic through zero, s = DC/0.10, unweighted least squares on the six CFD changes (0.02 ... 0.10)
  s2      S2 (surrogate_s2/s2_pinn.pt)          network path (meanflow.net_metrics), as in the S2 evaluation
  bc1     pinn_bc1 (meanflow_final/e2/...)      network path
  s3-tb   twin-B (s3_twin_b.pt), pre-registered 05:45 IST 3 Dec; only with `twin_b`, after its md5 is committed
  s3-pb   PINN-B (s3_pinn_b.pt), pre-registered 14:21 IST 3 Dec (S3_PINN_B_PREREG.md); only with `pinn_b`

Criteria, at DC 0.0275 and 0.085:
  1 wake drag 1.5 and 2.0: |m - CFD| <= max(30% |CFD|, 2 SE), sign right;
  2 Cl_p and Cd_p: |m - CFD| <= max(50% |CFD|, 2 SE), sign right where |CFD| > 2 SE; Cd_f reported;
  3 dwake1.5 decreasing at every step on DC = 0, 0.005, ..., 0.10;
  4 signs of dwake1.5 and dwake2.0 right at all six training DCs.
"Works" = all four. Also reported: change-field RMSE / sigma_c by zone; difference- and full-form residuals on 50,000
unseen points (S3 models); control test on the nine CFD DCs (pair_SE, pair_SE_surface from the file), with margins.

    py surrogate_eval_s3.py run       # S3, S3-twin, quad, S2, pinn_bc1 -> anchor points/surrogate_s3/eval_s3.json
    py surrogate_eval_s3.py twin_b    # twin-B, same criteria -> anchor points/surrogate_s3/eval_s3_twin_b.json
    py surrogate_eval_s3.py pinn_b    # PINN-B, same criteria -> anchor points/surrogate_s3/eval_s3_pinn_b.json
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
import surrogate_eval_s2 as s2e
import surrogate_s3 as s3

F7_DIR = os.path.join(mf.DATA_DIR, "fresh7")
F7_NPZ = os.path.join(F7_DIR, "meanflow_fresh_20_40.npz")
F7_REF = os.path.join(F7_DIR, "reference_fresh_20_40.json")
F7_MD5 = {F7_NPZ: "e567ea58c36591b85b05f5060972917e", F7_REF: "c037000b6468485699d12f87c408fd5a"}
CONTROL_EXPECTED = {"wake": 18, "surface": 24}
TEST = {"dc00275": 0.0275, "dc0085": 0.085}
TRAIN = dict(s3.CASES)
CONTROL_DC = (0.0, 0.02, 0.0275, 0.035, 0.05, 0.06, 0.075, 0.085, 0.10)
CASE_OF = {0.0: "base", **{v: c for c, v in TRAIN.items()}, **{v: c for c, v in TEST.items()}}
KEYS = se.KEYS
NETS = {"s3": os.path.join(s3.OUT, "s3_pinn.pt"), "s3-t": os.path.join(s3.OUT, "s3_twin.pt"),
        "s2": s2e.NETS["a"], "bc1": s2e.NETS["b"]}
FROZEN_MD5 = {"s3": "8c0597d8ec2fe04564b8ede649e23ed6", "s3-t": "1648e8a9d83a32de3f1dfaf5b6ba4164",
              "s2": "bc375e72ff027cd6b8eee0b17f03d8bb", "bc1": "948a0096ab707e2b71cade6d8799a162",
              "s3-tb": "66a27c666630ce741590e8714cd96850", "s3-pb": "85916a29ef9dac55e3c873e918af918f"}
TWIN_B = os.path.join(s3.OUT, "s3_twin_b.pt")
PINN_B = os.path.join(s3.OUT, "s3_pinn_b.pt")
LABEL = {"s3": "S3", "s3-t": "S3-twin", "s3-tb": "twin-B", "s3-pb": "PINN-B", "quad": "quad fit (6 CFD changes)", "s2": "S2",
         "bc1": "pinn_bc1"}


# --- CFD -----------------------------------------------------------------------------------
def check_files():
    for p, want in F7_MD5.items():
        got = se.md5(p)
        if got != want:
            raise SystemExit(f"STOP: md5 of {p} is {got}, expected {want}")


def cfd_table():
    ref = json.load(open(se.REF))
    r6 = json.load(open(s3.FRESH_REF))
    r7 = json.load(open(F7_REF))
    t = {"base": {k: (0.0, 0.0) for k in KEYS}}
    for c in TRAIN:
        src = r6 if c in s3.FRESH_CASES else ref
        t[c] = {k: (src["cases"][c][k]["delta"], src["cases"][c][k]["SE"]) for k in KEYS}
    for c in TEST:
        t[c] = {k: (r7["cases"][c][k]["delta"], r7["cases"][c][k]["SE"]) for k in KEYS}
    return t, r7


class PairSE9:
    """pair_SE / pair_SE_surface of the bundle7 reference: 36 keys "a|b", a < b, over the nine CFD DC values."""

    def __init__(self, tab, kind):
        self.kind, self.tab = kind, {}
        for key, v in tab.items():
            a, b = (round(float(s), 4) for s in key.split("|"))
            assert a < b and a in CONTROL_DC and b in CONTROL_DC, (kind, key)
            self.tab[(a, b)] = float(v["SE"] if isinstance(v, dict) else v)
        assert len(self.tab) == 36 == len(tab), (kind, len(tab))

    def __call__(self, a, b):
        a, b = round(a, 4), round(b, 4)
        return self.tab[(min(a, b), max(a, b))]


def c_t(dc):
    return float(mf.gate_mean(dc)[0]) * se.C_T_PER_GATE


def series(src, kind):
    get = (lambda x, k: src[CASE_OF[x]][k][0]) if isinstance(src, dict) else src.delta
    if kind == "wake":
        return np.array([get(x, "Cd_wake15") for x in CONTROL_DC])
    return np.array([get(x, "Cd_p") + get(x, "Cd_f") - c_t(x) for x in CONTROL_DC])


def cfd_control(cfd, pse):
    dcs, d = np.array(CONTROL_DC), series(cfd, pse.kind)
    rows = []
    for w in se.W_GRID:
        J = d + w * dcs
        o = np.argsort(J)
        gap, sep = J[o[1]] - J[o[0]], pse(float(dcs[o[0]]), float(dcs[o[1]]))
        rows.append({"w": float(w), "cfd_opt": float(dcs[o[0]]), "second": float(dcs[o[1]]), "gap": float(gap),
                     "SE_pair": float(sep), "margin_in_2SE": float(gap / (2 * sep)), "unambiguous": bool(gap > 2 * sep),
                     "J_cfd": J.tolist()})
    return rows


def control_test(model, ctrl, kind):
    """Match of the model's argmin to the CFD optimum on the unambiguous weights. Margins: the CFD gap / 2 SE_pair; the
    model's own gap between its best and second DC; the CFD cost of the model's choice, J_cfd(model opt) - J_cfd(cfd opt),
    in units of SE_pair(model opt, cfd opt)."""
    dcs, d = np.array(CONTROL_DC), series(model, kind)
    per, hits, n = [], 0, 0
    for r in ctrl:
        J = d + r["w"] * dcs
        o = np.argsort(J)
        mo = float(dcs[o[0]])
        jc = np.array(r["J_cfd"])
        regret = float(jc[o[0]] - jc.min())
        reg_se = regret / PSE[kind](mo, r["cfd_opt"]) if mo != r["cfd_opt"] else 0.0
        per.append({"w": r["w"], "model_opt": mo, "cfd_opt": r["cfd_opt"], "unambiguous": r["unambiguous"],
                    "match": mo == r["cfd_opt"], "model_gap": float(J[o[1]] - J[o[0]]), "cfd_regret": regret,
                    "cfd_regret_in_SE_pair": reg_se, "cfd_margin_in_2SE": r["margin_in_2SE"]})
        if r["unambiguous"]:
            n += 1
            hits += mo == r["cfd_opt"]
    frac = hits / n if n else float("nan")
    return {"J_w0": dict(zip(map(str, CONTROL_DC), d.tolist())), "per_w": per, "n_unambiguous": n, "matches": hits,
            "match_fraction": frac, "inconclusive": n < 10, "pass_90": bool(n >= 10 and frac >= 0.9)}


PSE = {}


# --- models --------------------------------------------------------------------------------
class S3Model:
    """Force changes through the S3 force path: exact difference form on the change field sigma (s M1 + s^2 M2)."""

    def __init__(self, path, fp):
        self.net, self.meta = s3.load_net(path)
        self.fp = fp
        self.px, self.pz = mf.T(fp.px), mf.T(fp.pz)
        self._m = {}

    def change(self, x, z, dc):
        return s3.change_np(self.net, x, z, dc)

    def delta(self, dc, k):
        dc = round(float(dc), 5)
        if dc not in self._m:
            D = s3.change_np(self.net, self.fp.px, self.fp.pz, dc)
            self._m[dc] = {kk: float(v) for kk, v in self.fp.delta_forces(D, np).items()}
        return self._m[dc][k]


class NetModel(se.NetModel):
    def change(self, x, z, dc):
        return mf.net_eval(self.net, x, z, dc) - mf.net_eval(self.net, x, z, 0.0)


class Quad6:
    """delta = a s + b s^2, s = DC/0.10, unweighted least squares through zero on the six CFD changes."""

    def __init__(self, cfd):
        s = np.array([v / mf.DC_MAX for v in TRAIN.values()])
        A = np.column_stack([s, s * s])
        self.coef = {k: np.linalg.lstsq(A, np.array([cfd[c][k][0] for c in TRAIN]), rcond=None)[0] for k in KEYS}

    def delta(self, dc, k):
        s = dc / mf.DC_MAX
        a, b = self.coef[k]
        return float(a * s + b * s * s)


# --- criteria ------------------------------------------------------------------------------
def sign_train(model, cfd):
    rows, ok = [], True
    for c, dc in TRAIN.items():
        for k in se.WAKE:
            m, d = model.delta(dc, k), cfd[c][k][0]
            right = bool(np.sign(m) == np.sign(d))
            rows.append({"case": c, "dc": dc, "key": k, "model": m, "cfd": d, "SE": cfd[c][k][1], "sign_ok": right})
            ok &= right
    return {"rows": rows, "pass": ok}


def train_errors(model, cfd):
    return {c: {k: {"model": model.delta(dc, k), "cfd": cfd[c][k][0], "SE": cfd[c][k][1],
                    "err_SE": (model.delta(dc, k) - cfd[c][k][0]) / cfd[c][k][1]} for k in KEYS}
            for c, dc in TRAIN.items()}


def verdict(fr, sl, sg):
    c1 = all(fr[c]["wake_pass"] for c in TEST)
    c2 = all(fr[c]["Cl_p_pass"] and fr[c]["Cd_p_pass"] for c in TEST)
    return {"1_wake": c1, "2_Clp_Cdp": c2, "3_slope": sl["pass"], "4_train_signs": sg["pass"],
            "works": bool(c1 and c2 and sl["pass"] and sg["pass"])}


def force_score(fr):
    """For the comparison with the quadratic: sum over the 8 scored rows of |m - CFD| / tol."""
    return float(sum(fr[c]["rows"][k]["err"] / fr[c]["rows"][k]["tol"] for c in TEST for k in se.TOL))


# --- fields --------------------------------------------------------------------------------
def load_tests(data):
    with np.load(F7_NPZ) as f, np.load(s3.DATA) as raw:
        assert np.allclose(f["x"], raw["x"], atol=1e-12) and np.allclose(f["z"], raw["z"], atol=1e-12)
        keep = data["keep"]
        out = {}
        for c, dc in TEST.items():
            Y = s3._Y(f, c, keep)
            h = {}
            for nm, cols in (("Um", (0, 1)), ("R", (3, 4, 5))):
                d12 = (f[f"{c}_{nm}_h1"] - f[f"{c}_{nm}_h2"])[keep]
                for j, col in enumerate(cols):
                    h[col] = 0.5 * d12[:, j]        # SE of the mean of two halves ~ |h1 - h2| / 2
            out[c] = {"dc": dc, "dY": Y - data["Y0"], "half_noise": h}
    return out


def field_rmse(models, data, tests):
    zone, x, z = data["zone"], data["x"], data["z"]
    regions = {"all": np.ones(len(x), bool), **{zn: zone == k for k, zn in enumerate(mf.ZONES)}}
    out = {}
    for c, t in tests.items():
        rows = {"zero_change": {}, "cfd_half_noise": {}}
        for rg, m in regions.items():
            rows["zero_change"][rg] = {v: float(np.sqrt((t["dY"][m, j] ** 2).mean()) / s3.SIGMA[j])
                                       for j, v in enumerate(s3.VARS)}
            rows["cfd_half_noise"][rg] = {s3.VARS[j]: float(np.sqrt((t["half_noise"][j][m] ** 2).mean()) / s3.SIGMA[j])
                                          for j in t["half_noise"]}
        for tag, mdl in models.items():
            if not hasattr(mdl, "change"):
                continue
            e = mdl.change(x, z, t["dc"]) - t["dY"]
            rows[tag] = {rg: {v: float(np.sqrt((e[m, j] ** 2).mean()) / s3.SIGMA[j]) for j, v in enumerate(s3.VARS)}
                         for rg, m in regions.items()}
        out[c] = rows
    return out


def residuals(models, data):
    """Difference form: r_diff of the model's change on the base (Green-Gauss base gradients and f_spatial at the
    nearest cell). Full form: r_full = r_base + r_diff, with r_base the base's own full residual from s3_base_grad.npz
    at the nearest cell (exact: the convective terms expand exactly and f(0) = 0)."""
    x, z, DC = e2.unseen_points()
    _, j = cKDTree(np.column_stack([data["x"], data["z"]])).query(np.column_stack([x, z]))
    with np.load(s3.INPUTS) as g:
        rb = g["base_residual_mom"][data["keep"]][j]
        rbc = g["base_residual_cont"][data["keep"]][j]
    U0 = torch.tensor(data["Y0"][j, :2], dtype=torch.float32, device=up.DEVICE)
    G0 = torch.tensor(data["grad_q0"][j], dtype=torch.float32, device=up.DEVICE)
    F = torch.tensor(data["f_spatial"][j], dtype=torch.float32, device=up.DEVICE)
    zone = data["zone"][j]
    regions = {"all": np.ones(len(x), bool), **{zn: zone == k for k, zn in enumerate(mf.ZONES)}}
    sig = torch.tensor(s3.SIGMA, dtype=torch.float32, device=up.DEVICE).reshape(1, 6)

    def summ(rx, rz, rc):
        mom = np.sqrt(rx ** 2 + rz ** 2)
        return {rg: {"rms_mom": float(np.sqrt((mom[m] ** 2).mean())), "rms_cont": float(np.sqrt((rc[m] ** 2).mean())),
                     "L_pde_scaled": float((mom[m] ** 2).mean() / data["S_r"] ** 2 + (rc[m] ** 2).mean() / data["S_rc"] ** 2)}
                for rg, m in regions.items()}

    out = {"n_points": len(x), "DC_range": [0.02, mf.DC_MAX],
           "base_only": summ(rb[:, 0], rb[:, 1], rbc)}
    for tag, mdl in models.items():
        rx, rz, rc = [], [], []
        for i in range(0, len(x), 2048):
            sl = slice(i, i + 2048)
            xt, zt = mf.T(x[sl]).requires_grad_(True), mf.T(z[sl]).requires_grad_(True)
            dct = mf.T(DC[sl])
            M1, M2 = mdl.net(xt, zt)
            s = dct / mf.DC_MAX
            r = s3.pde_residual((s * M1 + s * s * M2) * sig, xt, zt, U0[sl], G0[sl], F[sl], dct)
            for lst, v in zip((rx, rz, rc), r):
                lst.append(v.detach().cpu().numpy().ravel().astype(np.float64))
        rx, rz, rc = (np.concatenate(a) for a in (rx, rz, rc))
        out[tag] = {"difference": summ(rx, rz, rc), "full": summ(rx + rb[:, 0], rz + rb[:, 1], rc + rbc)}
    return out


# --- run -----------------------------------------------------------------------------------
def evaluate(tags, out_name, only=None):
    check_files()
    cfd, r7 = cfd_table()
    PSE["wake"], PSE["surface"] = PairSE9(r7["pair_SE"], "wake"), PairSE9(r7["pair_SE_surface"], "surface")
    ctrl = {k: cfd_control(cfd, PSE[k]) for k in ("wake", "surface")}
    n = {k: sum(r["unambiguous"] for r in ctrl[k]) for k in ctrl}
    print(f"CFD control (nine DCs): {n['wake']} of 61 unambiguous (wake 1.5), {n['surface']} of 61 (surface)", flush=True)
    if n != CONTROL_EXPECTED:
        raise SystemExit(f"STOP: control counts {n} differ from {CONTROL_EXPECTED}")
    data = s3.load_s3()
    fp = s3.ForcePath(data)
    paths = dict(NETS)
    if only is not None:
        paths = dict(only)
    md5s = {t: se.md5(p) for t, p in paths.items()}
    for t, h in md5s.items():
        if t in FROZEN_MD5 and h != FROZEN_MD5[t]:
            raise SystemExit(f"STOP: md5 of {paths[t]} is {h}, frozen {FROZEN_MD5[t]}")
    models = {}
    for t in tags:
        if t == "quad":
            models[t] = Quad6(cfd)
        elif t in ("s3", "s3-t", "s3-tb", "s3-pb"):
            models[t] = S3Model(paths[t], fp)
        else:
            models[t] = NetModel(paths[t])
    out = {"md5": md5s, "fresh7_md5": F7_MD5, "cfd": cfd, "control_cfd": ctrl, "labels": LABEL, "models": {}}
    if "quad" in models:
        out["quad_coef"] = {k: v.tolist() for k, v in models["quad"].coef.items()}
    for t, m in models.items():
        fr = s2e.force_rows(m, cfd, TEST)
        sl, sg = se.slope_test(m), sign_train(m, cfd)
        r = {"forces": fr, "slope": sl, "train_signs": sg, "train_errors": train_errors(m, cfd),
             "control": {k: control_test(m, ctrl[k], k) for k in ("wake", "surface")},
             "verdict": verdict(fr, sl, sg), "force_score": force_score(fr)}
        out["models"][t] = r
        print(f"[{t}] {LABEL[t]}: {r['verdict']}; force score {r['force_score']:.3f}; control wake "
              f"{r['control']['wake']['matches']}/{r['control']['wake']['n_unambiguous']}, surface "
              f"{r['control']['surface']['matches']}/{r['control']['surface']['n_unambiguous']}", flush=True)
    tests = load_tests(data)
    out["field_rmse_over_sigma"] = field_rmse(models, data, tests)
    print("fields done", flush=True)
    out["residuals_unseen"] = residuals({t: m for t, m in models.items() if isinstance(m, S3Model)}, data)
    print("residuals done", flush=True)
    json.dump(out, open(os.path.join(s3.OUT, out_name), "w"), indent=1, default=float)
    print("written", out_name, flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "twin_b", "pinn_b"))
    a = ap.parse_args(argv[1:])
    if a.cmd == "run":
        evaluate(("s3", "s3-t", "quad", "s2", "bc1"), "eval_s3.json")
    elif a.cmd == "twin_b":
        evaluate(("s3-tb",), "eval_s3_twin_b.json", only={"s3-tb": TWIN_B})
    else:
        evaluate(("s3-pb",), "eval_s3_pinn_b.json", only={"s3-pb": PINN_B})


if __name__ == "__main__":
    main(sys.argv)
