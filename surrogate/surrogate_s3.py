"""Surrogate S3 (2 Dec 2026): the change ("delta") surrogate, with S3 amendment A.

    q(x, z, DC) = q0(x, z) + sigma_c * [ s M1(x, z) + s^2 M2(x, z) ],   s = DC / 0.10,   q = (u, w, p, uu, uw, ww)

- q0 = the CFD baseline mean over [20, 40] at the cell centres; its gradients are the Green-Gauss gradients of the diag4
  scheme (s3_base_grad.npz, amendment A). Off the cell centres q0 follows the cell path that reproduces the CFD forces
  (check P2): on the surface the nearest wall-adjacent cell (meanflow.CellField), on the wake lines linear interpolation.
- sigma_c: the six values in PINN_DIAG.md.
- M1, M2: one sine MLP (6 x 160, omega0 10) on (x, z), 12 outputs, no further output scaling.
- Training data: the CFD change fields at DC 0.02, 0.035, 0.05, 0.06, 0.075, 0.10 (0.035 and 0.06 from the first fresh
  file, now training data), and the force changes with their SEs. Validation: the S1 10% cell split, held out from L_data
  (L_force is evaluated on the surface cells and wake lines; physics at all cells).

Losses (PINN; the twin drops L_pde):
  L_data  = mean over the six DC and training cells of sum_c ((dq_net - dq_CFD) / sigma_c)^2
  L_pde   = mean |r|^2 / S_r^2 + mean r_c^2 / S_rc^2 over the cells (estimated each step on 4,096 cells drawn uniformly
            from all cells: all 43,837 with second derivatives do not fit the 4 GB GPU), one DC per cell drawn in [0, 0.10];
            r = (U0.grad) dU + (dU.grad) U0 + (dU.grad) dU + grad dp - nu lap dU + div dR - f_bar(DC),  r_c = div dU
  L_force = (1/24) sum over the six DC and Cl_p, Cd_p, Cd_wake15, Cd_wake20 of ((dF_net - dF_CFD) / max(|dF_CFD|, 2 SE))^2,
            weight 0.1; dF in exact difference form (pressure forces linear in p; wake drag
            2 int [du_s (1 - 2 u_s0) - du_s^2 - dR_ss - dp] d eta)
  L_wall  = mean (du / sigma_u)^2 + (dw / sigma_w)^2 at aerofoil-surface points, DC uniform in [0, 0.10]; weight 1
  L_ff    = mean over u, w, p of (dq / sigma)^2 at far-field-line points, DC uniform in [0, 0.10]; weight 1
Schedule: Adam lr 1e-3 (E2 peak), 500-step linear warm-up from 0.1 lr, cosine to 0 over N epochs, gradient clipping at 1
(as E2), seed 0, final checkpoint. N is set after the warm-up from the measured s/epoch (handshake file N.json).
twin-B (pre-registered 05:45 IST 3 Dec, S3_TWIN_B_PREREG.md): the twin with peak lr 1e-4 (one tenth of the E2 peak),
everything else identical (N = 100,000 from N.json, seed, data, losses, schedule shape). Started only after the S3 PINN.

    py surrogate_s3.py checks             # P1 (amended), P2, P3 -> anchor points/surrogate_s3/checks.json
    py surrogate_s3.py smoke              # P4: 1,000-epoch PINN smoke run (not used for anything else)
    py surrogate_s3.py run                # PINN and twin in parallel, AboveNormal; both wait for N.json after the warm-up
    py surrogate_s3.py train --tag pinn|twin|twin_b|pinn_b
    py surrogate_s3.py train --tag twin_b --after-pinn   # waits for "s3_pinn finished" in run.log, then trains
"""
import os
import sys
import json
import math
import time
import hashlib
import argparse
import subprocess

import numpy as np
import torch
import torch.nn as nn

import unsteady_pinn as up
import meanflow as mf
import surrogate_s1 as s1

DATA = s1.DATA
FRESH = os.path.join(mf.DATA_DIR, "fresh", "meanflow_fresh_20_40.npz")
REF = os.path.join(mf.DATA_DIR, "final", "reference_20_40.json")
FRESH_REF = os.path.join(mf.DATA_DIR, "fresh", "reference_fresh_20_40.json")
INPUTS = os.path.join("anchor points", "s3_inputs", "s3_base_grad.npz")
P1_JSON = os.path.join("anchor points", "s3_inputs", "s3_P1.json")
MD5 = {INPUTS: "6699bcf2fa6e084534a67c8882d66edb", P1_JSON: "2a726941f954f4328e3a86624c4e5128",
       FRESH: "8172e7d931956e81dca70250f5c802b8", FRESH_REF: "42ce9e286275a46413cdaa0739fd6c5a"}
OUT = os.path.join("anchor points", "surrogate_s3")

VARS = mf.VARS
SIGMA = np.array([0.048391, 0.0052032, 0.0078336, 0.0042100, 0.00094279, 0.0012573])
CASES = {"dc002": 0.02, "dc0035": 0.035, "dc005": 0.05, "dc006": 0.06, "dc0075": 0.075, "dc010": 0.10}
FRESH_CASES = ("dc0035", "dc006")          # first fresh file: training data for S3
FORCE_KEYS = ("Cl_p", "Cd_p", "Cd_wake15", "Cd_wake20")
W_PDE, W_FORCE, W_WALL, W_FF = 1.0, 0.1, 1.0, 1.0
LR, WARMUP, N_MAX = 1e-3, 500, 100_000
N_WALL, N_FF = 1024, 1024
PDE_BATCH = 4096                  # cells per step for L_pde (uniform random; all cells do not fit a 4 GB GPU with 2nd derivatives)
NU = mf.NU
LOG_EVERY = 500


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_md5():
    for p, m in MD5.items():
        got = md5(p)
        assert got == m, f"md5 of {p}: {got}, expected {m}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _Y(npz, case, keep):
    Um, pm, R = npz[f"{case}_Um"], npz[f"{case}_pm"], npz[f"{case}_R"]
    return np.column_stack([Um[:, 0], Um[:, 1], pm, R[:, 0], R[:, 1], R[:, 2]])[keep].astype(np.float64)


def load_s3():
    """In-domain cells (the PINN domain, outside its aerofoil), in the order of meanflow_final_20_40.npz."""
    up.steady.GEOMETRY = "smooth"
    check_md5()
    d = mf.load_training(DATA, "s1")                     # final-file cases through the loader guard
    with np.load(DATA) as raw, np.load(FRESH) as fr, np.load(INPUTS) as g:
        x, z = raw["x"], raw["z"]
        keep = mf.in_domain(x, z)
        assert np.array_equal(x[keep], d["x"]) and np.array_equal(z[keep], d["z"])
        assert np.allclose(fr["x"], x, atol=1e-12) and np.allclose(fr["z"], z, atol=1e-12)
        assert np.allclose(g["x"], x, atol=1e-12) and np.allclose(g["z"], z, atol=1e-12)
        assert list(g["q0_order"]) == list(VARS)
        Y0 = d["cases"]["base"]["Y"]
        Y = {c: (d["cases"][c]["Y"] if c in d["cases"] else _Y(fr, c, keep)) for c in CASES}
        out = {"x": d["x"], "z": d["z"], "zone": d["zone"], "Y0": Y0,
               "dY": {c: Y[c] - Y0 for c in CASES},
               "grad_q0": g["grad_q0"][keep].astype(np.float64), "f_spatial": g["f_spatial"][keep].astype(np.float64),
               "S": float(g["S"]), "S_r": float(g["S_r"]), "S_rc": float(g["S_rc"]),
               "inbox": g["inbox"][keep], "keep": keep}
    ref, fref = json.load(open(REF)), json.load(open(FRESH_REF))
    out["force"] = {c: {k: ((fref if c in FRESH_CASES else ref)["cases"][c][k]["delta"],
                            (fref if c in FRESH_CASES else ref)["cases"][c][k]["SE"]) for k in mf_keys()}
                    for c in CASES}
    out["vcell"] = s1.val_cells(len(out["x"]))
    return out


def mf_keys():
    return ("Cl_p", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20")


# ---------------------------------------------------------------------------
# Force path: surface from the nearest wall-adjacent cell, wake lines by linear interpolation; difference form
# ---------------------------------------------------------------------------
class ForcePath:
    def __init__(self, data):
        x, z, Y0 = data["x"], data["z"], data["Y0"]
        self.cf = mf.CellField(x, z, Y0)
        wd = up.wall_distance(torch.tensor(x), torch.tensor(z)).numpy().ravel()
        near = np.flatnonzero(wd < 0.02)                    # the cells CellField uses for the surface
        xs, z_u, z_l, dz_u, dz_l = up.surface_stations(256)
        self.xs, self.dz_u, self.dz_l = xs, dz_u, dz_l
        self.idx = {}
        for side, zs in (("u", z_u), ("l", z_l)):
            _, j = self.cf.tree.query(np.column_stack([xs, zs]))
            self.idx[side] = near[j]
        self.dn = {s: wd[self.idx[s]] for s in self.idx}
        self.nrm = {"u": np.sqrt(1 + dz_u ** 2), "l": np.sqrt(1 + dz_l ** 2)}
        self.lines = {}
        for x_s in (1.5, 2.0):
            eta, lx, lz = mf.wake_line(x_s)
            q0 = self.cf(lx, lz)
            assert np.isfinite(q0).all()
            self.lines[x_s] = (eta, lx, lz, q0)
        self.q0_surf = {s: Y0[self.idx[s]] for s in self.idx}
        # points where the change is evaluated: surface cells (upper, lower), then the two wake lines
        self.px = np.concatenate([x[self.idx["u"]], x[self.idx["l"]]] + [self.lines[k][1] for k in (1.5, 2.0)])
        self.pz = np.concatenate([z[self.idx["u"]], z[self.idx["l"]]] + [self.lines[k][2] for k in (1.5, 2.0)])
        self.n_s, self.n_l = len(xs), len(self.lines[1.5][0])

    def split(self, D):
        n, m = self.n_s, self.n_l
        return D[:n], D[n:2 * n], D[2 * n:2 * n + m], D[2 * n + m:2 * n + 2 * m]

    def delta_forces(self, D, lib=np):
        """Exact force changes for a change field D at self.px, self.pz (rows: upper cells, lower cells, line 1.5, 2.0).
        lib = np or torch. Returns dict of Cl_p, Cd_p, Cd_f, Cd_wake15, Cd_wake20 changes."""
        t = (lambda a: torch.as_tensor(a, dtype=D.dtype, device=D.device)) if lib is torch else np.asarray
        trapz = torch.trapezoid if lib is torch else np.trapezoid
        Du, Dl, L15, L20 = self.split(D)
        xs, dzu, dzl = t(self.xs), t(self.dz_u), t(self.dz_l)
        Cd_p, Cl_p = up.wind_axis_pressure_forces(2 * Du[:, 2], 2 * Dl[:, 2], xs, dzu, dzl, mf.A, trapz)
        out = {"Cl_p": Cl_p, "Cd_p": Cd_p}
        ut_u = (Du[:, 0] + Du[:, 1] * dzu) / t(self.nrm["u"])
        ut_l = (Dl[:, 0] + Dl[:, 1] * dzl) / t(self.nrm["l"])
        out["Cd_f"] = (trapz(2 * NU * ut_u / t(self.dn["u"]) * (mf.CA + dzu * mf.SA), xs)
                       + trapz(2 * NU * ut_l / t(self.dn["l"]) * (mf.CA + dzl * mf.SA), xs))
        for x_s, L in ((1.5, L15), (2.0, L20)):
            eta, _, _, q0 = self.lines[x_s]
            us0 = t(q0[:, 0] * mf.CA + q0[:, 1] * mf.SA)
            dus = L[:, 0] * mf.CA + L[:, 1] * mf.SA
            dRss = L[:, 3] * mf.CA ** 2 + 2 * L[:, 4] * mf.CA * mf.SA + L[:, 5] * mf.SA ** 2
            out[f"Cd_wake{int(10 * x_s)}"] = 2 * trapz(dus * (1 - 2 * us0) - dus ** 2 - dRss - L[:, 2], t(eta))
        return out

    def cfd_delta(self, data, case):
        """CFD change field at the force points (cell values at the surface cells, linear interpolation on the lines)."""
        dY = data["dY"][case]
        cfc = mf.CellField(data["x"], data["z"], data["Y0"] + dY)
        rows = [dY[self.idx["u"]], dY[self.idx["l"]]]
        for x_s in (1.5, 2.0):
            _, lx, lz, q0 = self.lines[x_s]
            rows.append(cfc(lx, lz) - q0)
        return np.concatenate(rows)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class DeltaNet(nn.Module):
    """Sine MLP on (x, z) scaled to [-1, 1]; 12 outputs = M1 (6), M2 (6), in units of sigma_c."""

    def __init__(self, n_hidden=6, n_neurons=160, omega0=10.0, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.omega0 = omega0
        self.config = {"n_hidden": n_hidden, "n_neurons": n_neurons, "omega0": omega0, "outputs": "M1 (6), M2 (6)",
                       "sigma_c": SIGMA.tolist(), "model": "q = q0 + sigma_c * (s M1 + s^2 M2), s = DC / 0.10"}
        dims = [2] + [n_neurons] * n_hidden
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(n_neurons, 12)
        with torch.no_grad():
            for i, m in enumerate(self.hidden):
                fan = m.weight.shape[1]
                b = 1.0 / fan if i == 0 else math.sqrt(6.0 / fan) / omega0
                m.weight.uniform_(-b, b)
            bo = math.sqrt(6.0 / n_neurons) / omega0
            self.out.weight.uniform_(-bo, bo)
            self.out.bias.zero_()

    def forward(self, x, z):
        h = torch.cat([2 * (x - mf.X_LO) / (mf.X_HI - mf.X_LO) - 1, 2 * (z - mf.Z_LO) / (mf.Z_HI - mf.Z_LO) - 1], 1)
        for m in self.hidden:
            h = torch.sin(self.omega0 * m(h))
        o = self.out(h)
        return o[:, :6], o[:, 6:]


def load_net(path):
    ck = torch.load(path, map_location=up.DEVICE, weights_only=False)
    net = DeltaNet(**{k: ck["config"][k] for k in ("n_hidden", "n_neurons", "omega0")}).to(up.DEVICE)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


def change_np(net, x, z, DC, chunk=65536):
    """Physical change sigma * (s M1 + s^2 M2) at points, numpy (n, 6)."""
    s = DC / mf.DC_MAX
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            M1, M2 = net(mf.T(x[i:i + chunk]), mf.T(z[i:i + chunk]))
            out.append((s * M1 + s * s * M2).cpu().numpy().astype(np.float64))
    return np.concatenate(out) * SIGMA


def _g(y, v):
    return torch.autograd.grad(y, v, torch.ones_like(y), create_graph=True, retain_graph=True)[0]


def pde_residual(D, x, z, U0, G0, f_sp, DC):
    """Difference-form residuals at points. D (n, 6): the physical change (function of x, z with graph); U0 (n, 2) base u, w;
    G0 (n, 6, 2) base gradients (Green-Gauss); f_sp (n, 2) force profile; DC (n, 1). Returns r_x, r_z, r_c (n, 1)."""
    du, dw, dp, duu, duw, dww = (D[:, k:k + 1] for k in range(6))
    du_x, du_z, dw_x, dw_z = _g(du, x), _g(du, z), _g(dw, x), _g(dw, z)
    lap_u = _g(du_x, x) + _g(du_z, z)
    lap_w = _g(dw_x, x) + _g(dw_z, z)
    u0, w0 = U0[:, 0:1], U0[:, 1:2]
    u0_x, u0_z, w0_x, w0_z = G0[:, 0, 0:1], G0[:, 0, 1:2], G0[:, 1, 0:1], G0[:, 1, 1:2]
    g = mf.gate_mean_torch(DC)
    r_x = (u0 * du_x + w0 * du_z + du * u0_x + dw * u0_z + du * du_x + dw * du_z + _g(dp, x) - NU * lap_u
           + _g(duu, x) + _g(duw, z) - g * f_sp[:, 0:1])
    r_z = (u0 * dw_x + w0 * dw_z + du * w0_x + dw * w0_z + du * dw_x + dw * dw_z + _g(dp, z) - NU * lap_w
           + _g(duw, x) + _g(dww, z) - g * f_sp[:, 1:2])
    return r_x, r_z, du_x + dw_z


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class S3Trainer:
    def __init__(self, data, pde=True, seed=0, pde_batch=PDE_BATCH, lr=LR):
        self.d, self.pde, self.pde_batch, self.lr = data, pde, pde_batch, lr
        self.net = DeltaNet(seed=seed).to(up.DEVICE)
        T = mf.T
        x, z = data["x"], data["z"]
        self.n = len(x)
        self.cx, self.cz = T(x), T(z)
        self.tc, self.vc = np.flatnonzero(~data["vcell"]), np.flatnonzero(data["vcell"])
        self.sig = torch.tensor(SIGMA, dtype=torch.float32, device=up.DEVICE).reshape(1, 6)
        self.s = {c: dc / mf.DC_MAX for c, dc in CASES.items()}
        self.tgt = {c: torch.tensor(data["dY"][c] / SIGMA, dtype=torch.float32, device=up.DEVICE) for c in CASES}
        self.U0 = torch.tensor(data["Y0"][:, :2], dtype=torch.float32, device=up.DEVICE)
        self.G0 = torch.tensor(data["grad_q0"], dtype=torch.float32, device=up.DEVICE)
        self.fsp = torch.tensor(data["f_spatial"], dtype=torch.float32, device=up.DEVICE)
        self.S_r, self.S_rc = data["S_r"], data["S_rc"]
        self.fp = ForcePath(data)
        self.fpx, self.fpz = T(self.fp.px), T(self.fp.pz)
        self.F_cfd = {c: data["force"][c] for c in CASES}
        self.F_den = {c: {k: max(abs(self.F_cfd[c][k][0]), 2 * self.F_cfd[c][k][1]) for k in FORCE_KEYS} for c in CASES}
        # separate random streams: the PDE's (PINN only) does not shift the wall / far-field samples of the twin
        self.g_bc = torch.Generator(device="cpu").manual_seed(seed + 1)
        self.g_pde = torch.Generator(device="cpu").manual_seed(seed + 2)

    def _rand(self, n, gen):
        return torch.rand(n, generator=gen).numpy()

    def wall_points(self, n):
        xs = 1.0 - np.cos(0.5 * np.pi * self._rand(n, self.g_bc))
        upper = self._rand(n, self.g_bc) < 0.5
        zs = np.where(upper, up.sd7080_upper(xs) + 1e-5, up.sd7080_lower(xs) - 1e-5)
        return xs, zs, mf.DC_MAX * self._rand(n, self.g_bc)

    def ff_points(self, n):
        lens = np.array([mf.Z_HI - mf.Z_LO, mf.X_HI - mf.X_LO, mf.X_HI - mf.X_LO])
        which = np.searchsorted(np.cumsum(lens / lens.sum()), self._rand(n, self.g_bc))
        s = self._rand(n, self.g_bc)
        x, z = np.zeros(n), np.zeros(n)
        for j, name in enumerate(("inflow", "top", "bottom")):
            m = which == j
            x[m], z[m] = mf.line_points(name, s[m])
        return x, z, mf.DC_MAX * self._rand(n, self.g_bc)

    def data_term(self, M1, M2, rows):
        """mean over the six DC and the given cells of sum_c ((dq_net - dq_CFD) / sigma_c)^2; M1, M2 at those rows."""
        tot = 0.0
        for c, s in self.s.items():
            tot = tot + ((s * M1 + s * s * M2 - self.tgt[c][rows]) ** 2).sum(1).mean()
        return tot / len(self.s)

    def force_term(self, stats=None):
        M1, M2 = self.net(self.fpx, self.fpz)
        tot, rows = 0.0, {}
        for c, s in self.s.items():
            dF = self.fp.delta_forces((s * M1 + s * s * M2) * self.sig, torch)
            for k in FORCE_KEYS:
                e = (dF[k] - self.F_cfd[c][k][0]) / self.F_den[c][k]
                tot = tot + e ** 2
                rows[f"{c}:{k}"] = float(dF[k])
        return tot / (len(self.s) * len(FORCE_KEYS))

    def pde_term(self, cells=None):
        if cells is None:
            cells = np.arange(self.n)
        x = self.cx[cells].clone().requires_grad_(True)
        z = self.cz[cells].clone().requires_grad_(True)
        DC = mf.T(mf.DC_MAX * self._rand(len(cells), self.g_pde))
        M1, M2 = self.net(x, z)
        s = DC / mf.DC_MAX
        D = (s * M1 + s * s * M2) * self.sig
        rx, rz, rc = pde_residual(D, x, z, self.U0[cells], self.G0[cells], self.fsp[cells], DC)
        return ((rx ** 2 + rz ** 2).mean() / self.S_r ** 2 + (rc ** 2).mean() / self.S_rc ** 2), (M1, M2, cells)

    def loss(self, stats=None):
        L = {}
        if self.pde:
            cells = None if self.pde_batch is None else np.sort(
                (self._rand(self.pde_batch, self.g_pde) * self.n).astype(int))
            L["pde"], (M1, M2, cells) = self.pde_term(cells)
            if self.pde_batch is None:                    # all cells: reuse the forward for the data term
                L["data"] = self.data_term(M1[self.tc], M2[self.tc], self.tc)
        if "data" not in L:
            M1, M2 = self.net(self.cx[self.tc], self.cz[self.tc])
            L["data"] = self.data_term(M1, M2, self.tc)
        L["force"] = self.force_term()
        x, z, DC = self.wall_points(N_WALL)
        M1, M2 = self.net(mf.T(x), mf.T(z))
        s = mf.T(DC) / mf.DC_MAX
        D = s * M1 + s * s * M2
        L["wall"] = (D[:, 0] ** 2 + D[:, 1] ** 2).mean()
        x, z, DC = self.ff_points(N_FF)
        M1, M2 = self.net(mf.T(x), mf.T(z))
        s = mf.T(DC) / mf.DC_MAX
        L["farfield"] = ((s * M1 + s * s * M2)[:, :3] ** 2).sum(1).mean()
        tot = L["data"] + W_FORCE * L["force"] + W_WALL * L["wall"] + W_FF * L["farfield"]
        if self.pde:
            tot = tot + W_PDE * L["pde"]
        if stats is not None:
            stats.update({k: float(v) for k, v in L.items()})
        return tot

    def val_data(self):
        with torch.no_grad():
            M1, M2 = self.net(self.cx[self.vc], self.cz[self.vc])
            return float(self.data_term(M1, M2, self.vc))

    def lr_at(self, ep, N):
        if ep <= WARMUP:
            return self.lr * (0.1 + 0.9 * ep / WARMUP)
        return self.lr * 0.5 * (1 + math.cos(math.pi * min(ep - WARMUP, N - WARMUP) / (N - WARMUP)))

    def save(self, path, ep, extra=None):
        torch.save({"epoch": ep, "state": self.net.state_dict(), "config": self.net.config, "pde": self.pde,
                    "sigma_c": SIGMA.tolist(), "cases": CASES, "S_r": self.S_r, "S_rc": self.S_rc,
                    "pde_batch": self.pde_batch, "lr_peak": self.lr, **(extra or {})}, path)

    def fit(self, tag, N=None, log=None, ckpt=None, n_file=None, max_epochs=None):
        """N given: fixed schedule. N None: after the warm-up, write the measured s/epoch and wait for n_file."""
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        t0 = time.perf_counter()

        def record(ep, extra=None):
            st = {}
            if ep == 0:
                self.loss(st)                       # epoch 0: before any step
            else:
                st.update(last)
            st["val_data"] = self.val_data()
            st["lr"] = opt.param_groups[0]["lr"]
            msg = (f"  ep {ep:6d} | " + " ".join(f"{k} {v:.4e}" for k, v in st.items())
                   + f" | {time.perf_counter() - t0:.0f} s")
            print(msg, flush=True)
            if log:
                with open(log, "a") as f:
                    f.write(json.dumps({"ep": ep, **st, "s": time.perf_counter() - t0, **(extra or {})}) + "\n")
            return st

        last = {}
        hist = [record(0)]
        ep = 0
        total = N or N_MAX
        while ep < (max_epochs or total):
            ep += 1
            for gr in opt.param_groups:
                gr["lr"] = self.lr_at(ep, total)
            opt.zero_grad()
            st = {}
            loss = self.loss(st)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            st["total"] = float(loss)
            last = st
            if ep % LOG_EVERY == 0 or ep == (max_epochs or total):
                hist.append(record(ep))
                for k, v in hist[-1].items():
                    if not np.isfinite(v):
                        raise FloatingPointError(f"[s3_{tag}] {k} = {v} at epoch {ep}")
            if N is None and ep == WARMUP and n_file:
                rate = (time.perf_counter() - t0) / ep
                json.dump({"tag": tag, "epoch": ep, "s_per_epoch": rate, "time": time.strftime("%H:%M:%S")},
                          open(os.path.join(OUT, f"rate_{tag}.json"), "w"))
                print(f"[s3_{tag}] warm-up done, {rate:.3f} s/epoch; waiting for {n_file}", flush=True)
                while not os.path.exists(n_file):
                    time.sleep(5)
                total = int(json.load(open(n_file))["N"])
                assert WARMUP < total <= N_MAX
                print(f"[s3_{tag}] N = {total}", flush=True)
            if ckpt and ep % 5000 == 0:
                self.save(ckpt.replace(".pt", "_last.pt"), ep, {"N": total})
        if ckpt:
            self.save(ckpt, ep, {"N": total})
        secs = time.perf_counter() - t0
        return {"epochs": ep, "N": total, "seconds": secs, "s_per_epoch": secs / max(ep, 1), "final": hist[-1],
                "peak_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan")}


# ---------------------------------------------------------------------------
# Checks P1 (amended), P2, P3
# ---------------------------------------------------------------------------
def checks():
    os.makedirs(OUT, exist_ok=True)
    data = load_s3()
    p1 = json.load(open(P1_JSON))
    res = {"md5": {p: md5(p) for p in MD5}}
    # P1 (amendment A): L_pde of the CFD change fields (Green-Gauss residuals of s3_P1.json) at the six DC
    S, S_r, S_rc = p1["S"], p1["S_r"], p1["S_rc"]
    P1 = {}
    for dcs, zz in p1["P1"].items():
        n = sum(v["n"] for v in zz.values())
        mr2 = sum(v["n"] * (v["rms_r_over_S"] * S) ** 2 for v in zz.values()) / n
        mc2 = sum(v["n"] * (v["rms_rc_over_S"] * S) ** 2 for v in zz.values()) / n
        P1[dcs] = {"L_r": mr2 / S_r ** 2, "L_rc": mc2 / S_rc ** 2, "L_pde": mr2 / S_r ** 2 + mc2 / S_rc ** 2, "n_cells": n}
    with np.load(INPUTS) as g:
        ib = g["inbox"]
        P1["check_S_r_from_r_cfd_dc010"] = float(np.sqrt((g["r_cfd_dc010"][ib] ** 2).mean()))
    res["P1"] = P1
    # P2: cell path with q0 + dq_CFD reproduces the reference force changes
    fp = ForcePath(data)
    P2 = {}
    for c in CASES:
        dF = fp.delta_forces(fp.cfd_delta(data, c))
        P2[c] = {k: {"path": float(dF[k]), "ref": data["force"][c][k][0], "SE": data["force"][c][k][1],
                     "dev_SE": abs(float(dF[k]) - data["force"][c][k][0]) / data["force"][c][k][1]} for k in mf_keys()}
    res["P2"] = P2
    res["P2_pass"] = bool(all(P2[c][k]["dev_SE"] <= 0.5 for c in CASES for k in FORCE_KEYS))
    # P3: M1 = M2 = 0 gives a zero change and r = -f_bar exactly
    tr = S3Trainer(data, pde=True)
    with torch.no_grad():
        tr.net.out.weight.zero_()
        tr.net.out.bias.zero_()
    P3 = {}
    for dc in (0.02, 0.05, 0.10):
        acc = {"max_abs_change": 0.0, "max_abs_r_plus_f": 0.0, "max_abs_rc": 0.0, "max_abs_f": 0.0}
        for i in range(0, tr.n, 4096):
            c = np.arange(i, min(i + 4096, tr.n))
            x = tr.cx[c].clone().requires_grad_(True)
            z = tr.cz[c].clone().requires_grad_(True)
            DC = mf.T(np.full(len(c), dc))
            M1, M2 = tr.net(x, z)
            s = DC / mf.DC_MAX
            D = (s * M1 + s * s * M2) * tr.sig
            rx, rz, rc = pde_residual(D, x, z, tr.U0[c], tr.G0[c], tr.fsp[c], DC)
            g = mf.gate_mean_torch(DC)
            fx, fz = g * tr.fsp[c, 0:1], g * tr.fsp[c, 1:2]
            for k, v in (("max_abs_change", D.abs().max()),
                         ("max_abs_r_plus_f", torch.max((rx + fx).abs().max(), (rz + fz).abs().max())),
                         ("max_abs_rc", rc.abs().max()), ("max_abs_f", torch.hypot(fx, fz).max())):
                acc[k] = max(acc[k], float(v))
        P3[f"{dc:g}"] = acc
    dF0 = fp.delta_forces(np.zeros((len(fp.px), 6)))
    P3["force_changes_at_zero"] = {k: float(v) for k, v in dF0.items()}
    # the file's force profile vs the PINN's (E2) f_spatial at the cells
    fx, fz = mf.f_spatial(mf.T(data["x"]), mf.T(data["z"]))
    fpinn = torch.cat([fx, fz], 1).detach().cpu().numpy()
    P3["f_spatial_file_vs_E2"] = {"max_abs_diff": float(np.abs(fpinn - data["f_spatial"]).max()),
                                  "max_abs": float(np.abs(data["f_spatial"]).max())}
    res["P3"] = P3
    res["P3_pass"] = bool(all(v["max_abs_change"] == 0 and v["max_abs_r_plus_f"] == 0 and v["max_abs_rc"] == 0
                              for k, v in P3.items() if k[0].isdigit()))
    res["cells"] = {"n": int(tr.n), "train": int(len(tr.tc)), "val": int(len(tr.vc))}
    json.dump(res, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({"P1": P1, "P2_pass": res["P2_pass"], "P3": P3, "P3_pass": res["P3_pass"]}, indent=1, default=float))
    for c in CASES:
        print(c, " ".join(f"{k} {P2[c][k]['path']:+.6f}/{P2[c][k]['ref']:+.6f} ({P2[c][k]['dev_SE']:.2f} SE)" for k in mf_keys()))


def smoke(pde_batch=PDE_BATCH, epochs=1000):
    os.makedirs(OUT, exist_ok=True)
    data = load_s3()
    tr = S3Trainer(data, pde=True, pde_batch=pde_batch)
    log = os.path.join(OUT, "smoke_pinn_log.jsonl")
    if os.path.exists(log):
        os.remove(log)
    global LOG_EVERY
    LOG_EVERY = 100
    info = tr.fit("smoke", N=N_MAX, log=log, max_epochs=epochs)
    json.dump(info, open(os.path.join(OUT, "smoke_info.json"), "w"), indent=1, default=float)
    print(info, flush=True)


LR_PEAK = {"pinn": LR, "twin": LR, "twin_b": LR / 10,       # twin_b: pre-registered 05:45 IST 3 Dec
           "pinn_b": LR / 10}                               # pinn_b: pre-registered 3 Dec (S3_PINN_B_PREREG.md)
PDE_TAGS = ("pinn", "pinn_b")


def wait_for_pinn(poll=30):
    """twin-B starts only after the S3 PINN has finished, so the PINN is not slowed."""
    rl = os.path.join(OUT, "run.log")
    print(f"[s3_twin_b] waiting for 's3_pinn finished' in {rl} from {time.strftime('%H:%M:%S')}", flush=True)
    while not (os.path.exists(rl) and "s3_pinn finished" in open(rl, encoding="utf-8", errors="replace").read()):
        time.sleep(poll)
    print(f"[s3_twin_b] S3 PINN finished; starting at {time.strftime('%H:%M:%S')}", flush=True)


def train(tag, pde_batch=PDE_BATCH):
    os.makedirs(OUT, exist_ok=True)
    data = load_s3()
    lr = LR_PEAK[tag]
    tr = S3Trainer(data, pde=(tag in PDE_TAGS), pde_batch=pde_batch, lr=lr)
    print(f"[s3_{tag}] S3 {'PINN' if tr.pde else 'twin (no L_pde)'}; cases {CASES}; cells {tr.n} (train {len(tr.tc)}, "
          f"val {len(tr.vc)}); sigma_c {SIGMA.tolist()}; S_r {tr.S_r:.5f} S_rc {tr.S_rc:.5f}; weights pde {W_PDE} "
          f"force {W_FORCE} wall {W_WALL} ff {W_FF}; lr {lr}, warm-up {WARMUP}, cosine to 0 over N; pde batch "
          f"{pde_batch or 'all cells'}", flush=True)
    ck = os.path.join(OUT, f"s3_{tag}.pt")
    log = os.path.join(OUT, f"s3_{tag}_log.jsonl")
    if os.path.exists(log):
        os.remove(log)
    info = tr.fit(tag, N=None, log=log, ckpt=ck, n_file=os.path.join(OUT, "N.json"))
    print(f"[s3_{tag}] {info}", flush=True)
    json.dump(info, open(os.path.join(OUT, f"s3_{tag}_info.json"), "w"), indent=1, default=float)


def run(pde_batch=PDE_BATCH):
    os.makedirs(OUT, exist_ok=True)
    nf = os.path.join(OUT, "N.json")
    assert not os.path.exists(nf), "remove the old N.json first"
    flags = 0x00008000 if os.name == "nt" else 0          # ABOVE_NORMAL_PRIORITY_CLASS
    procs = {}
    for tag in ("pinn", "twin"):
        fh = open(os.path.join(OUT, f"train_s3_{tag}.log"), "w")
        cmd = [sys.executable, os.path.abspath(__file__), "train", "--tag", tag]
        if pde_batch:
            cmd += ["--pde-batch", str(pde_batch)]
        procs[tag] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, creationflags=flags), fh)
        print(f"started s3_{tag}: pid {procs[tag][0].pid} at {time.strftime('%H:%M:%S')}", flush=True)
    for tag, (p, fh) in procs.items():
        rc = p.wait()
        fh.close()
        print(f"s3_{tag} finished, exit {rc} at {time.strftime('%H:%M:%S')}", flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("checks", "smoke", "run", "train"))
    ap.add_argument("--tag", choices=("pinn", "twin", "twin_b", "pinn_b"))
    ap.add_argument("--pde-batch", type=int, default=PDE_BATCH)
    ap.add_argument("--after-pinn", action="store_true")
    a = ap.parse_args(argv[1:])
    if a.after_pinn:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)
        wait_for_pinn()
    {"checks": lambda: checks(), "smoke": lambda: smoke(a.pde_batch), "run": lambda: run(a.pde_batch),
     "train": lambda: train(a.tag, a.pde_batch)}[a.cmd]()


if __name__ == "__main__":
    main(sys.argv)
