"""
Mean-flow PINN with supervised Reynolds stresses (Path A), Re 450k, alpha 5 deg.

Model   (u, w, p, uu, uw, ww)(x, z, DC); F+ is not an input (all data at F+ 1;
        the cycle-mean force does not depend on F+). uu, ww = R_SCALE softplus(.)
        >= 0, uw = R_SCALE (.). Inputs scaled to [-1, 1]; sine MLP.
Force   f_bar(x, z; DC) = gate_mean(DC) f_spatial(x, z): f_spatial = the PINN's
        MultiPlasmaActuators force at gate = 1 (A_nd 2.634); gate_mean(DC) = mean
        of burst_waveform over one period (F+ = 1).
Loss    PDE (steady mean flow; skipped by the data-only twin, --data-only):
          (u.grad)u + grad p - nu lap u + div R - f_bar = 0 (x, z), div u = 0,
          each divided by its RMS on a data-fitted network (T3 -> scales json).
        data: (u, w, p, uu, uw, ww) at the CFD cells for the TRAINING cases only
          (base = DC 0, dc005 = DC 0.05), each variable divided by its std;
          weight W_DATA_FOOTPRINT in the footprint zone (set from T3).
          dc010 is held out: load_training() never reads it (assert + test).
        wall u = w = 0, R = 0; inflow / top / bottom Dirichlet (u, w, p): the CFD
          mean of the training case at DC 0 / 0.05 (interpolated from the mesh
          cells), and the base values with weight W_BC_OTHER at other DC; outflow
          du/dx = dw/dx = 0.
        dR regularisation: R(x, z, DC) - R(x, z, 0), weight W_DR_STRONG where
          x <= 0.30 and wall distance < 0.03, W_DR_WEAK elsewhere.
Points  CFD cell centres in the domain + uniform random points; DC: one third 0,
        one third 0.05, one third U(0, 0.10].

Usage (every command takes --data NPZ [--ref JSON]; default the provisional file):
  py meanflow.py t3        [--steps N]      data-only short fit, residual by zone, scales json
  py meanflow.py smoke                      200 epochs, time / memory / loss terms
  py meanflow.py train     [--data-only] [--epochs N] [--tag NAME] [--w-bc-other W]
  py meanflow.py eval      --ckpt PATH      metrics vs the reference (held-out DC 0.10)
  py meanflow.py all       [--epochs N]     t3, PINN, data-only twin, eval both (sequential)
  py meanflow.py parallel  [--epochs N]     PINN, data-only twin and the PINN with far-field
                                            weight 1.0 at DC without data, in parallel; eval all
"""
import os
import sys
import glob
import json
import math
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

import unsteady_pinn as up

RE          = 450_000.0
NU          = 1.0 / RE
AOA         = 5.0
A           = math.radians(AOA)
CA, SA      = math.cos(A), math.sin(A)
DC_MAX      = 0.10
DATA_DIR    = os.path.join("anchor points", "meanflow_data")
DATA_DEFAULT = os.path.join(DATA_DIR, "meanflow_provisional_9_14.npz")
OUT_DIR     = os.path.join("anchor points", "meanflow")
TRAIN_CASES = {"base": 0.0, "dc005": 0.05}
HELDOUT_PREFIX = "dc010"
TEST_PREFIXES = ("dc002", "dc0075")   # E2 test cases: never train, never select a checkpoint
FPLUS_PREFIXES = ("f033dc005", "f3dc005")   # F+ 0.33 / 3 (final data): CFD-only check, never train
FRESH_PREFIXES = ("dc0035", "dc006")   # S1 fresh test points (DC 0.035 / 0.06): never train, never select
# training cases per split; "provisional" for the [9, 14] file, "e2" / "e1" for the final [20, 40] file
SPLITS = {"provisional": {"base": 0.0, "dc005": 0.05},
          "e2": {"base": 0.0, "dc005": 0.05, "dc010": 0.10},
          "e1": {"base": 0.0, "dc005": 0.05},
          # working surrogate S1: all five F+ 1 cases of the final file
          "s1": {"base": 0.0, "dc002": 0.02, "dc005": 0.05, "dc0075": 0.075, "dc010": 0.10}}
C_T_REF     = 0.000338
R_SCALE     = 0.01
VARS        = ("u", "w", "p", "uu", "uw", "ww")
ZONES       = ("footprint", "bl", "wake", "rest")
X_LO, X_HI, Z_LO, Z_HI = -1.0, 2.5, -1.0, 1.0

# loss weights (printed at start)
W_DATA      = 1.0
W_DATA_FOOTPRINT = 0.1     # data weight in zone_footprint (T3: a data-fitted network's
                           # residual there is 50-140x |f_bar|), 1 elsewhere
W_PDE       = 1.0
W_WALL      = 1.0
W_FF        = 1.0
W_BC_OTHER  = 0.1          # far-field targets at DC without data (base values)
W_OUT       = 1.0
W_DR_STRONG = 10.0         # x <= 0.30 and wall distance < 0.03
W_DR_WEAK   = 0.1
W_POS       = 1.0          # quad structure: ((min(uu, 0) / std_uu)^2 + (min(ww, 0) / std_ww)^2) at the PDE points
DR_X, DR_D  = 0.30, 0.03
N_DATA, N_PDE, N_WALL, N_FF, N_OUT = 4096, 4096, 1024, 1024, 512


# ---------------------------------------------------------------------------
# Data (held-out guard)
# ---------------------------------------------------------------------------
def assert_training_key(key: str, path: str = "", split=None):
    """VALIDATION_ONLY files never train; the S1 fresh points dc0035_*, dc006_* and the F+ 0.33 / 3 cases
    never train; dc002_*, dc0075_* (E2 test cases) train only in the S1 split; dc010_* trains only in the
    E2 and S1 splits (held out on the provisional data and in E1)."""
    assert not key.startswith(FRESH_PREFIXES), f"{key} is an S1 fresh test point (DC 0.035 / 0.06) and never trains"
    assert not key.startswith(FPLUS_PREFIXES), f"{key} is an F+ check case and never trains"
    if split != "s1":
        assert not key.startswith(TEST_PREFIXES), f"{key} is an E2 test case (DC 0.02 / 0.075) and never trains"
    if split not in ("e2", "s1"):
        assert not key.startswith(HELDOUT_PREFIX), f"{key} is held out (DC 0.10) and never trains"
    assert "VALIDATION_ONLY" not in os.path.basename(path), (
        f"{path} is VALIDATION_ONLY data and never trains")


def reference_path(data_path):
    refs = sorted(glob.glob(os.path.join(os.path.dirname(data_path), "reference_*.json")))
    assert len(refs) == 1, f"give --ref: found {refs}"
    return refs[0]


def in_domain(x, z):
    return ((x >= X_LO) & (x <= X_HI) & (z >= Z_LO) & (z <= Z_HI)
            & ~np.asarray(up.is_inside_airfoil(x, z), dtype=bool))


def resolve_split(path, split="auto"):
    if split == "auto":
        split = "provisional" if "provisional" in os.path.basename(path) else "e2"
    assert split in SPLITS, split
    assert (split == "provisional") == ("provisional" in os.path.basename(path)), (path, split)
    return split


def load_training(path, split="auto"):
    """Training cases of `split` only (keys read through the guard). Cells inside the
    PINN domain and outside its aerofoil; zones; far-field line values."""
    assert_training_key("", path)
    split = resolve_split(path, split)
    up.steady.GEOMETRY = "smooth"
    with np.load(path) as d:
        get = lambda k: (assert_training_key(k, path, split), np.asarray(d[k]))[1]
        x, z = get("x"), get("z")
        keep = in_domain(x, z)
        out = {"path": path, "x": x[keep], "z": z[keep], "area": get("area")[keep],
               "zone": np.where(get("zone_footprint")[keep], 0,
                                np.where(get("zone_bl")[keep], 1,
                                         np.where(get("zone_wake")[keep], 2, 3))),
               "cases": {}, "lines": {}, "split": split}
        band = (x > X_LO - 0.6) & (x < X_HI + 0.6) & (z > Z_LO - 0.6) & (z < Z_HI + 0.6)
        tri = None
        for case, dc in SPLITS[split].items():
            Um, pm, R = get(f"{case}_Um"), get(f"{case}_pm"), get(f"{case}_R")
            Y = np.column_stack([Um[:, 0], Um[:, 1], pm, R[:, 0], R[:, 1], R[:, 2]])
            out["cases"][case] = {"dc": dc, "Y": Y[keep]}
            # far-field lines: linear interpolation of the cell means
            if tri is None:
                tri = np.column_stack([x[band], z[band]])
            itp = LinearNDInterpolator(tri, Y[band][:, :3])
            out["lines"][case] = far_field_lines(itp)
        out["std"] = np.concatenate([c["Y"] for c in out["cases"].values()]).std(0)
    return out


LINE_N = {"inflow": 201, "top": 351, "bottom": 351}


def line_points(name, s):
    """Physical (x, z) of line `name` at parameter s in [0, 1]."""
    if name == "inflow":
        return np.full_like(s, X_LO), Z_LO + (Z_HI - Z_LO) * s
    zc = Z_HI if name == "top" else Z_LO
    return X_LO + (X_HI - X_LO) * s, np.full_like(s, zc)


def far_field_lines(itp):
    out = {}
    for name, n in LINE_N.items():
        s = np.linspace(0, 1, n)
        lx, lz = line_points(name, s)
        v = itp(lx, lz)
        assert np.isfinite(v).all(), f"far-field line {name} outside the mesh cells"
        out[name] = (s, v)
    return out


def load_heldout(path):
    """DC 0.10 at its 6,000 cells: EVALUATION ONLY (never passed to training)."""
    with np.load(path) as d:
        x, z = np.asarray(d["dc010_x"]), np.asarray(d["dc010_z"])
        cells = np.asarray(d["dc010_cells"])
        Um, pm, R = d["dc010_Um"], d["dc010_pm"], d["dc010_R"]
        zone = np.where(d["zone_footprint"][cells], 0, np.where(d["zone_bl"][cells], 1,
                        np.where(d["zone_wake"][cells], 2, 3)))
    keep = in_domain(x, z)
    Y = np.column_stack([Um[:, 0], Um[:, 1], pm, R[:, 0], R[:, 1], R[:, 2]])
    return {"x": x[keep], "z": z[keep], "Y": Y[keep], "zone": zone[keep], "dc": 0.10}


# ---------------------------------------------------------------------------
# Cycle-mean force
# ---------------------------------------------------------------------------
_BF = {}


def body_force():
    if "bf" not in _BF:
        _BF["bf"] = up.BurstBodyForce(anchor_Re=RE)
    return _BF["bf"]


def gate_mean(DC, n=200_001):
    """Mean of burst_waveform over one period at F+ = 1 (scalar or array)."""
    DC = np.atleast_1d(np.asarray(DC, dtype=np.float64))
    t = torch.linspace(0.0, 1.0, n, dtype=torch.float64)[:-1].reshape(1, -1)
    out = []
    for i in range(0, len(DC), 50):          # chunks: at most 50 x n doubles at a time
        D = torch.tensor(DC[i:i + 50]).reshape(-1, 1)
        g = up.burst_waveform(t.expand(len(D), -1), torch.ones_like(t).expand(len(D), -1),
                              D.expand(-1, t.shape[1]))
        out.append(g.mean(1).numpy())
    return np.concatenate(out)


_GT = {}


def gate_mean_torch(DC):
    """gate_mean by linear interpolation in a 2,001-point table on [0, DC_MAX]."""
    if "tab" not in _GT:
        grid = np.linspace(0, DC_MAX, 2001)
        _GT["tab"] = (torch.tensor(grid, dtype=torch.float32, device=up.DEVICE),
                      torch.tensor(gate_mean(grid), dtype=torch.float32, device=up.DEVICE))
    grid, val = _GT["tab"]
    i = torch.clamp((DC / DC_MAX * (len(grid) - 1)).floor().long(), 0, len(grid) - 2)
    w = DC / DC_MAX * (len(grid) - 1) - i.float()
    return val[i] * (1 - w) + val[i + 1] * w


def f_spatial(x, z):
    bf = body_force()
    fx, fz = bf.steady_bf(x, z, torch.full_like(x, up.AMP_MAX_NS), torch.full_like(x, RE))
    return fx, fz


def f_bar(x, z, DC):
    fx, fz = f_spatial(x, z)
    g = gate_mean_torch(DC)
    return g * fx, g * fz


def thrust_coefficient(DC=0.05):
    """2 x drag-axis integral of f_bar over the fluid (aerofoil masked), on a
    fine grid around the actuators."""
    up.steady.GEOMETRY = "smooth"
    dx, dz = 2.5e-4, 1.25e-4
    xs = np.arange(-0.15, 1.3, dx) + dx / 2
    zs = np.arange(-0.2, 0.25, dz) + dz / 2
    tot = 0.0
    for i in range(0, len(xs), 200):
        X, Z = np.meshgrid(xs[i:i + 200], zs, indexing="ij")
        x, z = X.ravel(), Z.ravel()
        tx = torch.tensor(x, dtype=torch.float32, device=up.DEVICE).reshape(-1, 1)
        tz = torch.tensor(z, dtype=torch.float32, device=up.DEVICE).reshape(-1, 1)
        fx, fz = f_spatial(tx, tz)
        fd = (fx * CA + fz * SA).double().cpu().numpy().ravel()
        fluid = ~np.asarray(up.is_inside_airfoil(x, z), dtype=bool)
        tot += fd[fluid].sum() * dx * dz
    return 2.0 * tot * float(gate_mean(DC)[0])


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class MeanNet(nn.Module):
    """structure "dc": DC is a third input of the sine trunk (version 1).
    structure "quad" (Amendment 1): trunk on (x, z) only with 3 x 6 outputs N0, N1, N2;
    q(x, z, DC) = N0 + s N1 + s^2 N2, s = DC / DC_MAX, for (u, w, p, uu, uw, ww)."""

    def __init__(self, n_hidden=6, n_neurons=160, omega0=10.0, seed=0, structure="dc"):
        super().__init__()
        assert structure in ("dc", "quad")
        torch.manual_seed(seed)
        self.structure = structure
        self.config = {"n_hidden": n_hidden, "n_neurons": n_neurons, "omega0": omega0,
                       "R_SCALE": R_SCALE, "structure": structure,
                       "inputs": ("x, z, DC (scaled to [-1, 1])" if structure == "dc" else
                                  "x, z (scaled to [-1, 1]); q = N0 + s N1 + s^2 N2, s = DC / 0.10")}
        self.omega0 = omega0
        dims = [3 if structure == "dc" else 2] + [n_neurons] * n_hidden
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(n_neurons, 6 if structure == "dc" else 18)
        with torch.no_grad():
            for i, m in enumerate(self.hidden):
                fan = m.weight.shape[1]
                b = 1.0 / fan if i == 0 else math.sqrt(6.0 / fan) / omega0
                m.weight.uniform_(-b, b)
            fan = self.out.weight.shape[1]
            self.out.weight.uniform_(-math.sqrt(6.0 / fan) / omega0, math.sqrt(6.0 / fan) / omega0)
            self.out.bias.zero_()
            self.out.bias[0] = CA          # start near the freestream
            self.out.bias[1] = SA

    def _trunk(self, h):
        for m in self.hidden:
            h = torch.sin(self.omega0 * m(h))
        return self.out(h)

    def parts(self, x, z):
        """quad: (N0, N1, N2), each (n, 6) in output units (stresses times R_SCALE)."""
        assert self.structure == "quad"
        o = self._trunk(torch.cat([2 * (x - X_LO) / (X_HI - X_LO) - 1,
                                   2 * (z - Z_LO) / (Z_HI - Z_LO) - 1], 1))
        sc = torch.ones(6, dtype=o.dtype, device=o.device)
        sc[3:] = R_SCALE
        return o[:, 0:6] * sc, o[:, 6:12] * sc, o[:, 12:18] * sc

    def forward(self, x, z, DC):
        if self.structure == "quad":
            N0, N1, N2 = self.parts(x, z)
            s = DC / DC_MAX
            q = N0 + s * N1 + s * s * N2
            return tuple(q[:, k:k + 1] for k in range(6))
        h = torch.cat([2 * (x - X_LO) / (X_HI - X_LO) - 1, 2 * (z - Z_LO) / (Z_HI - Z_LO) - 1,
                       2 * DC / DC_MAX - 1], 1)
        o = self._trunk(h)
        sp = torch.nn.functional.softplus
        return (o[:, 0:1], o[:, 1:2], o[:, 2:3],
                R_SCALE * sp(o[:, 3:4]), R_SCALE * o[:, 4:5], R_SCALE * sp(o[:, 5:6]))


def _g(y, v):
    return torch.autograd.grad(y, v, torch.ones_like(y), create_graph=True, retain_graph=True)[0]


def operator(net, x, z, DC):
    """M(q) = (u.grad)u + grad p - nu lap u + div R (x, z) and div u, without
    the force; x, z require grad."""
    u, w, p, uu, uw, ww = net(x, z, DC)
    u_x, u_z, w_x, w_z = _g(u, x), _g(u, z), _g(w, x), _g(w, z)
    p_x, p_z = _g(p, x), _g(p, z)
    lap_u = _g(u_x, x) + _g(u_z, z)
    lap_w = _g(w_x, x) + _g(w_z, z)
    divR_x = _g(uu, x) + _g(uw, z)
    divR_z = _g(uw, x) + _g(ww, z)
    M_x = u * u_x + w * u_z + p_x - NU * lap_u + divR_x
    M_z = u * w_x + w * w_z + p_z - NU * lap_w + divR_z
    return M_x, M_z, u_x + w_z


def residuals(net, x, z, DC):
    """(r_x, r_z, r_c) of the steady mean-flow equations; x, z require grad."""
    M_x, M_z, c = operator(net, x, z, DC)
    fx, fz = f_bar(x, z, DC)
    return M_x - fx, M_z - fz, c


def diff_residuals(net, x, z, DC, M0=None):
    """Residual of the actuation change on the same points:
    r_diff = [M(q(DC)) - M(q(0))] - f_bar(DC), c_diff = div u(DC) - div u(0).
    Also returns the absolute (M(q(DC)) - f_bar, div u(DC)) for the weak term."""
    M1x, M1z, c1 = operator(net, x, z, DC)
    M0x, M0z, c0 = M0 if M0 is not None else operator(net, x, z, torch.zeros_like(DC))
    fx, fz = f_bar(x, z, DC)
    return ((M1x - M0x) - fx, (M1z - M0z) - fz, c1 - c0), (M1x - fx, M1z - fz, c1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def T(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=up.DEVICE).reshape(-1, 1)


VAL_SEED = 1234
W_ABS = 0.01               # weak absolute residual, relative to the difference term (form "diff")


def val_split(n_rows, frac, seed=VAL_SEED):
    """Fixed validation rows (fraction frac of the (case, cell) rows)."""
    if frac <= 0:
        return np.zeros(n_rows, dtype=bool)
    rng = np.random.default_rng(seed)
    m = np.zeros(n_rows, dtype=bool)
    m[rng.choice(n_rows, int(round(frac * n_rows)), replace=False)] = True
    return m


class Trainer:
    def __init__(self, data, scales=None, pde=True, w_bc_other=W_BC_OTHER, seed=0, omega0=10.0,
                 n_hidden=6, n_neurons=160, n_data=N_DATA, form="abs", w_abs=W_ABS, val_frac=0.0,
                 structure="quad"):
        assert form in ("abs", "diff")
        self.d = data
        self.pde = pde
        self.form = form
        self.structure = structure
        self.w_abs = w_abs
        self.w_bc_other = w_bc_other
        self.net = MeanNet(n_hidden=n_hidden, n_neurons=n_neurons, omega0=omega0, seed=seed,
                           structure=structure).to(up.DEVICE)
        self.scales = scales or {"r_x": 1.0, "r_z": 1.0, "r_c": 1.0}
        self.std = T(data["std"]).reshape(1, -1)
        self.cx, self.cz = T(data["x"]), T(data["z"])
        self.Y = {c: T(v["Y"]).reshape(-1, 6) for c, v in data["cases"].items()}
        self.ncell = len(data["x"])
        self.wrow = T(np.where(data["zone"] == 0, W_DATA_FOOTPRINT, 1.0))
        # (case, cell) rows: global row = case index * ncell + cell
        self.cases = list(data["cases"])
        self.case_dc = np.array([data["cases"][c]["dc"] for c in self.cases])
        self.Yall = torch.cat([self.Y[c] for c in self.cases], 0)
        nrow = len(self.cases) * self.ncell
        self.val_frac = val_frac
        self.val_mask = val_split(nrow, val_frac)
        self.train_rows = np.flatnonzero(~self.val_mask)
        self.val_rows = np.flatnonzero(self.val_mask)
        self.n_data = min(n_data, len(self.train_rows))
        wd = up.wall_distance(torch.tensor(data["x"]), torch.tensor(data["z"])).numpy().ravel()
        self.wd_cells = wd
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        np.random.seed(seed)

    # --- point sets
    def _rand(self, n):
        return torch.rand(n, generator=self.gen).numpy()

    def dc_mix(self, n):
        """Equal share for each training DC value, one share U(0, DC_MAX]
        (2 training cases: thirds, identical to the provisional runs)."""
        k = n // (len(self.case_dc) + 1)
        return np.concatenate([np.full(k, dc) for dc in self.case_dc]
                              + [DC_MAX * (1 - self._rand(n - len(self.case_dc) * k))])

    def pde_points(self, n):
        k = n // 2
        i = (self._rand(k) * self.ncell).astype(int)
        x = [self.d["x"][i]]
        z = [self.d["z"][i]]
        have = 0
        while have < n - k:
            xu = X_LO + (X_HI - X_LO) * self._rand(2 * (n - k))
            zu = Z_LO + (Z_HI - Z_LO) * self._rand(2 * (n - k))
            m = ~np.asarray(up.is_inside_airfoil(xu, zu), dtype=bool)
            x.append(xu[m]); z.append(zu[m]); have += m.sum()
        x, z = np.concatenate(x)[:n], np.concatenate(z)[:n]
        return x, z, self.dc_mix(n)

    def wall_points(self, n):
        xs = 1.0 - np.cos(0.5 * np.pi * self._rand(n))
        upper = self._rand(n) < 0.5
        zs = np.where(upper, up.sd7080_upper(xs) + 1e-5, up.sd7080_lower(xs) - 1e-5)
        return xs, zs, self.dc_mix(n)

    def ff_points(self, n):
        names = np.array(["inflow", "top", "bottom"])
        lens = np.array([Z_HI - Z_LO, X_HI - X_LO, X_HI - X_LO])
        which = np.searchsorted(np.cumsum(lens / lens.sum()), self._rand(n))
        s = self._rand(n)
        x, z = np.zeros(n), np.zeros(n)
        tgt = {}
        DC = self.dc_mix(n)
        for case in self.cases:
            tgt[case] = np.zeros((n, 3))
        for j, name in enumerate(names):
            m = which == j
            x[m], z[m] = line_points(name, s[m])
            for case in self.cases:
                ls, lv = self.d["lines"][case][name]
                tgt[case][m] = np.column_stack([np.interp(s[m], ls, lv[:, k]) for k in range(3)])
        # at a training DC: that case's lines, weight 1; otherwise the base (DC 0) lines, w_bc_other
        base = self.cases[int(np.flatnonzero(self.case_dc == 0.0)[0])]
        y = tgt[base].copy()
        w = np.full(n, self.w_bc_other)
        for case, cdc in zip(self.cases, self.case_dc):
            at = DC == cdc
            y[at], w[at] = tgt[case][at], 1.0
        return x, z, DC, y, w

    # --- loss
    def loss(self, stats=None):
        net = self.net
        L = {}
        # data (training rows only; all of them when n_data covers the set)
        if self.n_data >= len(self.train_rows):
            rows = self.train_rows
        else:
            rows = self.train_rows[(self._rand(self.n_data) * len(self.train_rows)).astype(int)]
        L["data"] = self.data_loss(rows)
        # PDE and dR on the same points
        x, z, DC = self.pde_points(N_PDE)
        xt, zt, Dt = T(x).requires_grad_(True), T(z).requires_grad_(True), T(DC)
        if self.pde and self.form == "abs":
            rx, rz, rc = residuals(net, xt, zt, Dt)
            L["r_x"] = ((rx / self.scales["r_x"]) ** 2).mean()
            L["r_z"] = ((rz / self.scales["r_z"]) ** 2).mean()
            L["r_c"] = ((rc / self.scales["r_c"]) ** 2).mean()
        elif self.pde:
            (dx_, dz_, dc_), (rx, rz, rc) = diff_residuals(net, xt, zt, Dt)
            pos = torch.as_tensor(DC > 0, device=up.DEVICE).reshape(-1, 1)
            npos = pos.sum().clamp(min=1)
            L["d_x"] = ((dx_ / self.scales["f_diff"]) ** 2 * pos).sum() / npos
            L["d_z"] = ((dz_ / self.scales["f_diff"]) ** 2 * pos).sum() / npos
            L["d_c"] = ((dc_ / self.scales["c_diff"]) ** 2 * pos).sum() / npos
            L["r_x"] = ((rx / self.scales["r_x"]) ** 2).mean()
            L["r_z"] = ((rz / self.scales["r_z"]) ** 2).mean()
            L["r_c"] = ((rc / self.scales["r_c"]) ** 2).mean()
        if self.structure == "quad":
            # a sum of terms cannot keep softplus positivity: penalise negative uu, ww
            _, _, _, uu, _, ww = net(T(x), T(z), T(DC))
            L["pos"] = ((torch.clamp(uu, max=0) / self.std[0, 3]) ** 2
                        + (torch.clamp(ww, max=0) / self.std[0, 5]) ** 2).mean()
        m = DC > 0
        if m.any():
            xm, zm, Dm = T(x[m]), T(z[m]), T(DC[m])
            R1 = torch.cat(net(xm, zm, Dm)[3:], 1)
            R0 = torch.cat(net(xm, zm, torch.zeros_like(Dm))[3:], 1)
            wd = up.wall_distance(torch.tensor(x[m]), torch.tensor(z[m])).numpy().ravel()
            wgt = T(np.where((x[m] <= DR_X) & (wd < DR_D), W_DR_STRONG, W_DR_WEAK))
            L["dR"] = (wgt * ((R1 - R0) / self.std[:, 3:]) ** 2).mean()
        # wall
        x, z, DC = self.wall_points(N_WALL)
        o = net(T(x), T(z), T(DC))
        L["wall"] = (((o[0] / self.std[0, 0]) ** 2 + (o[1] / self.std[0, 1]) ** 2).mean()
                     + sum(((o[3 + k] / self.std[0, 3 + k]) ** 2).mean() for k in range(3)))
        # far field
        x, z, DC, y, w = self.ff_points(N_FF)
        o = torch.cat(net(T(x), T(z), T(DC))[:3], 1)
        L["farfield"] = (T(w) * ((o - T(y).reshape(-1, 3)) / self.std[:, :3]) ** 2).mean()
        # outflow
        zo = Z_LO + (Z_HI - Z_LO) * self._rand(N_OUT)
        xo = T(np.full(N_OUT, X_HI)).requires_grad_(True)
        u, w_, *_ = net(xo, T(zo), T(self.dc_mix(N_OUT)))
        L["outflow"] = ((_g(u, xo) / self.std[0, 0]) ** 2).mean() + ((_g(w_, xo) / self.std[0, 1]) ** 2).mean()
        tot = (W_DATA * L["data"] + W_WALL * L["wall"] + W_FF * L["farfield"] + W_OUT * L["outflow"]
               + L.get("dR", 0.0) + W_POS * L.get("pos", 0.0))
        if self.pde and self.form == "abs":
            tot = tot + W_PDE * (L["r_x"] + L["r_z"] + L["r_c"])
        elif self.pde:
            tot = tot + W_PDE * (L["d_x"] + L["d_z"] + L["d_c"]
                                 + self.w_abs * (L["r_x"] + L["r_z"] + L["r_c"]))
        if stats is not None:
            stats.update({k: float(v) for k, v in L.items()})
        return tot

    def data_loss(self, rows):
        rows_t = torch.as_tensor(rows, device=up.DEVICE)
        cell = torch.as_tensor(rows % self.ncell, device=up.DEVICE)
        DCd = T(self.case_dc[rows // self.ncell])
        pred = torch.cat(self.net(self.cx[cell], self.cz[cell], DCd), 1)
        return (self.wrow[cell] * ((pred - self.Yall[rows_t]) / self.std) ** 2).mean()

    def val_loss(self, chunk=65536):
        """Data loss (same weighting) on the fixed validation rows."""
        if len(self.val_rows) == 0:
            return float("nan")
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(self.val_rows), chunk):
                r = self.val_rows[i:i + chunk]
                tot += float(self.data_loss(r)) * len(r)
        return tot / len(self.val_rows)

    def fit(self, epochs, lr=1e-3, warmup=1000, log_every=500, ckpt=None, log=None):
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.SequentialLR(
            opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=warmup),
                  torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs - warmup), 1e-6)],
            milestones=[warmup])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.best_val = (float("inf"), 0)
        for ep in range(1, epochs + 1):
            opt.zero_grad()
            st = {}
            loss = self.loss(st)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            sch.step()
            if ep % log_every == 0 or ep == 1 or ep == epochs:
                if len(self.val_rows):
                    st["val"] = self.val_loss()
                    if st["val"] < self.best_val[0]:
                        self.best_val = (st["val"], ep)
                        if ckpt:
                            self.save(ckpt.replace(".pt", "_best.pt"), ep)
                msg = (f"  ep {ep:6d} | loss {loss.item():.4e} | "
                       + " ".join(f"{k} {v:.3e}" for k, v in st.items())
                       + f" | {time.perf_counter() - t0:.0f} s")
                print(msg, flush=True)
                if log:
                    with open(log, "a") as f:
                        f.write(json.dumps({"ep": ep, "loss": loss.item(), **st,
                                            "s": time.perf_counter() - t0}) + "\n")
            if ckpt and (ep % 5000 == 0 or ep == epochs):
                self.save(ckpt, ep)
        secs = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan")
        return {"epochs": epochs, "seconds": secs, "s_per_epoch": secs / epochs, "peak_mb": peak,
                "best_val": self.best_val[0], "best_val_epoch": self.best_val[1]}

    def save(self, path, ep):
        torch.save({"epoch": ep, "state": self.net.state_dict(), "config": self.net.config,
                    "pde": self.pde, "form": self.form, "structure": self.structure, "w_abs": self.w_abs, "n_data": self.n_data,
                    "val_frac": self.val_frac, "scales": self.scales, "w_bc_other": self.w_bc_other,
                    "best_val": getattr(self, "best_val", (float("nan"), 0)),
                    "data": self.d["path"], "split": self.d.get("split")}, path)


def load_net(path):
    ck = torch.load(path, map_location=up.DEVICE, weights_only=False)
    net = MeanNet(**{k: ck["config"][k] for k in ("n_hidden", "n_neurons", "omega0")},
                  structure=ck["config"].get("structure", "dc")).to(up.DEVICE)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck


# ---------------------------------------------------------------------------
# Metrics (network fields and CFD cell means)
# ---------------------------------------------------------------------------
def net_eval(net, x, z, DC, chunk=65536):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            o = net(T(x[i:i + chunk]), T(z[i:i + chunk]), T(np.full(len(x[i:i + chunk]), DC)))
            out.append(torch.cat(o, 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def wake_line(x_s, n=401):
    eta = np.linspace(-0.5, 0.5, n)
    return eta, x_s - eta * SA, (x_s - 1.0) * math.tan(A) + eta * CA


def cd_wake(eta, F):
    """Cd_wake = 2 int[u_s (1 - u_s) - R_ss - p] d eta for fields F (n, 6)."""
    u, w, p, uu, uw, ww = F.T
    us = u * CA + w * SA
    Rss = uu * CA ** 2 + 2 * uw * CA * SA + ww * SA ** 2
    return float(2.0 * np.trapezoid(us * (1 - us) - Rss - p, eta))


def surface_forces_from(p_up, p_lo, ut_up, ut_lo, dn_up, dn_lo, n_x=256):
    """Cl_p, Cd_p, Cd_f (wind axes) from surface pressure and tangential
    velocity at normal distance dn on 256 cosine stations per side
    (Cf = 2 nu u_t / dn)."""
    x, z_u, z_l, dz_u, dz_l = up.surface_stations(n_x)
    Cp_u, Cp_l = 2 * p_up, 2 * p_lo
    Cd_p, Cl_p = up.wind_axis_pressure_forces(Cp_u, Cp_l, x, dz_u, dz_l, A, np.trapezoid)
    Cf_u = 2 * NU * ut_up / dn_up
    Cf_l = 2 * NU * ut_lo / dn_lo
    Cd_f = float(np.trapezoid(Cf_u * (CA + dz_u * SA), x) + np.trapezoid(Cf_l * (CA + dz_l * SA), x))
    return {"Cl_p": float(Cl_p), "Cd_p": float(Cd_p), "Cd_f": Cd_f}


def net_metrics(net, DC, probe=1e-3):
    x, z_u, z_l, dz_u, dz_l = up.surface_stations(256)
    n_u, n_l = np.sqrt(1 + dz_u ** 2), np.sqrt(1 + dz_l ** 2)
    Fu, Fl = net_eval(net, x, z_u, DC), net_eval(net, x, z_l, DC)
    Pu, Pl = net_eval(net, x, z_u + probe, DC), net_eval(net, x, z_l - probe, DC)
    ut_u = (Pu[:, 0] + Pu[:, 1] * dz_u) / n_u
    ut_l = (Pl[:, 0] + Pl[:, 1] * dz_l) / n_l
    m = surface_forces_from(Fu[:, 2], Fl[:, 2], ut_u, ut_l, probe / n_u, probe / n_l)
    for xs in (1.5, 2.0):
        eta, lx, lz = wake_line(xs)
        m[f"Cd_wake{int(10 * xs)}"] = cd_wake(eta, net_eval(net, lx, lz, DC))
    return m


class CellField:
    """CFD cell means of one case as fields: linear interpolation inside the
    cell cloud, nearest wall-adjacent cell for the surface."""

    def __init__(self, x, z, Y):
        self.x, self.z, self.Y = x, z, Y
        self.itp = LinearNDInterpolator(np.column_stack([x, z]), Y)
        wd = up.wall_distance(torch.tensor(x), torch.tensor(z)).numpy().ravel()
        near = wd < 0.02
        self.nx, self.nz, self.nY, self.nwd = x[near], z[near], Y[near], wd[near]
        self.tree = cKDTree(np.column_stack([self.nx, self.nz]))

    def __call__(self, x, z):
        return self.itp(x, z)

    def metrics(self):
        x, z_u, z_l, dz_u, dz_l = up.surface_stations(256)
        out = {}
        vals = []
        for zs, dz in ((z_u, dz_u), (z_l, dz_l)):
            _, j = self.tree.query(np.column_stack([x, zs]))
            nrm = np.sqrt(1 + dz ** 2)
            ut = (self.nY[j, 0] + self.nY[j, 1] * dz) / nrm
            vals.append((self.nY[j, 2], ut, self.nwd[j]))
        out.update(surface_forces_from(vals[0][0], vals[1][0], vals[0][1], vals[1][1],
                                       vals[0][2], vals[1][2]))
        for xs in (1.5, 2.0):
            eta, lx, lz = wake_line(xs)
            out[f"Cd_wake{int(10 * xs)}"] = cd_wake(eta, self(lx, lz))
        return out


# ---------------------------------------------------------------------------
# T3: data-fitted network residual by zone; PDE scales
# ---------------------------------------------------------------------------
def residual_at(net, x, z, DC, chunk=2048):
    out = [[], [], [], []]
    for i in range(0, len(x), chunk):
        xt, zt = T(x[i:i + chunk]).requires_grad_(True), T(z[i:i + chunk]).requires_grad_(True)
        Dt = T(np.full(len(x[i:i + chunk]), DC))
        r = residuals(net, xt, zt, Dt)
        fx, fz = f_bar(xt, zt, Dt)
        for k, v in enumerate(list(r) + [torch.sqrt(fx ** 2 + fz ** 2)]):
            out[k].append(v.detach().cpu().numpy().ravel())
    return [np.concatenate(o) for o in out]


def t3(data, steps=3000, omega0=10.0, out_dir=OUT_DIR, structure="quad"):
    """Data-only short fit; residual by zone against |f_bar|; PDE scales."""
    tr = Trainer(data, pde=False, omega0=omega0, structure=structure)
    info = tr.fit(steps, log_every=1000)
    res = {"steps": steps, "omega0": omega0, "structure": structure, "fit": info, "zones": {}}
    for case, dc in ((c, v["dc"]) for c, v in data["cases"].items()):
        rx, rz, rc, fm = residual_at(tr.net, data["x"], data["z"], dc)
        F = net_eval(tr.net, data["x"], data["z"], dc)
        Y = data["cases"][case]["Y"]
        res["zones"][case] = {}
        for k, zn in enumerate(ZONES):
            m = data["zone"] == k
            res["zones"][case][zn] = {
                "n": int(m.sum()), "mean_|r_x|": float(np.abs(rx[m]).mean()),
                "mean_|r_z|": float(np.abs(rz[m]).mean()), "mean_|r_c|": float(np.abs(rc[m]).mean()),
                "mean_|f_bar|": float(fm[m].mean()),
                "fit_rmse": {v: float(np.sqrt(((F[m, j] - Y[m, j]) ** 2).mean())) for j, v in enumerate(VARS)},
                "fit_r2": {v: float(1 - ((F[m, j] - Y[m, j]) ** 2).sum() / max(((Y[m, j] - Y[m, j].mean()) ** 2).sum(), 1e-30))
                           for j, v in enumerate(VARS)}}
        if dc == 0.05:
            res["scales"] = {"r_x": float(np.sqrt((rx ** 2).mean())),
                             "r_z": float(np.sqrt((rz ** 2).mean())),
                             "r_c": float(np.sqrt((rc ** 2).mean()))}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "t3.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res, tr


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def momentum_with_cfd_R(net, rnet, x, z, dc, zone, chunk=2048):
    """|M(u, w, p from the network; R from the smooth fit of R_CFD) - f_bar| at the
    cells (x, z), DC = dc; by zone."""
    mm, fm = [], []
    for i in range(0, len(x), chunk):
        xt, zt = T(x[i:i + chunk]).requires_grad_(True), T(z[i:i + chunk]).requires_grad_(True)
        D = T(np.full(len(x[i:i + chunk]), dc))
        u, w, p, *_ = net(xt, zt, D)
        _, _, _, uu, uw, ww = rnet(xt, zt, torch.zeros_like(D))
        u_x, u_z, w_x, w_z = _g(u, xt), _g(u, zt), _g(w, xt), _g(w, zt)
        fx, fz = f_bar(xt, zt, D)
        mx = (u * u_x + w * u_z + _g(p, xt) - NU * (_g(u_x, xt) + _g(u_z, zt)) + _g(uu, xt) + _g(uw, zt) - fx)
        mz = (u * w_x + w * w_z + _g(p, zt) - NU * (_g(w_x, xt) + _g(w_z, zt)) + _g(uw, xt) + _g(ww, zt) - fz)
        mm.append(torch.sqrt(mx ** 2 + mz ** 2).detach().cpu().numpy().ravel())
        fm.append(torch.sqrt(fx ** 2 + fz ** 2).detach().cpu().numpy().ravel())
    mm, fm = np.concatenate(mm), np.concatenate(fm)
    fb = (zone == 0) | (zone == 1)
    return {"by_zone": {zn: {"mean": float(mm[zone == k].mean()), "mean_|f_bar|": float(fm[zone == k].mean())}
                        for k, zn in enumerate(ZONES)},
            "footprint+bl": float(mm[fb].mean()), "mean": float(mm.mean()), "max": float(mm.max())}


def val_data_loss(net, data, frac=0.1):
    """Data loss (training weighting) on the fixed validation rows (VAL_SEED)."""
    cases = list(data["cases"])
    n = len(data["x"])
    rows = np.flatnonzero(val_split(len(cases) * n, frac))
    cell = rows % n
    F = np.zeros((len(rows), 6))
    Y = np.zeros((len(rows), 6))
    for ci, c in enumerate(cases):
        m = rows // n == ci
        F[m] = net_eval(net, data["x"][cell[m]], data["z"][cell[m]], data["cases"][c]["dc"])
        Y[m] = data["cases"][c]["Y"][cell[m]]
    w = np.where(data["zone"][cell] == 0, W_DATA_FOOTPRINT, 1.0)[:, None]
    return float((w * ((F - Y) / data["std"]) ** 2).mean())


def fit_R_smooth(ho, steps=4000, seed=0):
    """Smooth MLP fit R_CFD(x, z) at one DC (all given cells) for div R_CFD."""
    torch.manual_seed(seed)
    net = MeanNet(n_hidden=4, n_neurons=96, omega0=10.0, seed=seed).to(up.DEVICE)
    x, z, Y = T(ho["x"]), T(ho["z"]), T(ho["Y"][:, 3:]).reshape(-1, 3)
    s = Y.std(0, keepdim=True)
    D = torch.zeros_like(x)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        o = torch.cat(net(x, z, D)[3:], 1)
        loss = (((o - Y) / s) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net, float(loss)


def quad_parts_size(net, x, z, zone, chunk=65536):
    """quad: RMS of N0, N1, N2 per output over the cells, and |N2| / |N1| (RMS ratio),
    overall and by zone."""
    P = [[], [], []]
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            for k, v in enumerate(net.parts(T(x[i:i + chunk]), T(z[i:i + chunk]))):
                P[k].append(v.cpu().numpy())
    N0, N1, N2 = (np.concatenate(a).astype(np.float64) for a in P)
    rms = lambda a: np.sqrt((a ** 2).mean(0))
    out = {"rms_N0": dict(zip(VARS, rms(N0).tolist())), "rms_N1": dict(zip(VARS, rms(N1).tolist())),
           "rms_N2": dict(zip(VARS, rms(N2).tolist())),
           "N2_over_N1": dict(zip(VARS, (rms(N2) / rms(N1)).tolist())), "by_zone": {}}
    for k, zn in enumerate(ZONES):
        m = zone == k
        out["by_zone"][zn] = dict(zip(VARS, (rms(N2[m]) / rms(N1[m])).tolist()))
    return out


def evaluate(net, data, ho, ref, n_unseen=50_000, seed=1):
    """Metrics for one network (inference only)."""
    rng = np.random.default_rng(seed)
    out = {}
    if getattr(net, "structure", "dc") == "quad":
        out["quad_parts"] = quad_parts_size(net, data["x"], data["z"], data["zone"])
    # field RMSE by zone: DC 0.05 (training cells), DC 0.10 (held-out cells)
    F5 = net_eval(net, data["x"], data["z"], 0.05)
    F10 = net_eval(net, ho["x"], ho["z"], 0.10)
    for name, F, Y, zone in (("dc005", F5, data["cases"]["dc005"]["Y"], data["zone"]),
                             ("dc010_heldout", F10, ho["Y"], ho["zone"])):
        out[f"rmse_{name}"] = {zn: {v: float(np.sqrt(((F[zone == k, j] - Y[zone == k, j]) ** 2).mean()))
                                    for j, v in enumerate(VARS)} | {"n": int((zone == k).sum())}
                               for k, zn in enumerate(ZONES)}
    # integrated changes
    m0, m5, m10 = net_metrics(net, 0.0), net_metrics(net, 0.05), net_metrics(net, 0.10)
    keys = ("Cl_p", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20")
    out["delta_dc005"] = {k: m5[k] - m0[k] for k in keys}
    out["delta_dc010"] = {k: m10[k] - m0[k] for k in keys}
    out["abs"] = {"dc0": m0, "dc005": m5, "dc010": m10}
    # d(wake drag)/dDC at 0.05 (central difference) vs CFD finite differences
    wp, wm = net_metrics(net, 0.06)["Cd_wake15"], net_metrics(net, 0.04)["Cd_wake15"]
    out["dwake15_dDC"] = {"net_central_0.05": (wp - wm) / 0.02,
                          "cfd_0_to_0.10": (ref["dc010"]["Cd_wake15"] - ref["base"]["Cd_wake15"]) / 0.10,
                          "cfd_0_to_0.05": (ref["dc005"]["Cd_wake15"] - ref["base"]["Cd_wake15"]) / 0.05,
                          "cfd_0.05_to_0.10": (ref["dc010"]["Cd_wake15"] - ref["dc005"]["Cd_wake15"]) / 0.05}
    # physics on unseen points
    xs, zs = [], []
    while sum(len(a) for a in xs) < n_unseen:
        x = rng.uniform(X_LO, X_HI, n_unseen); z = rng.uniform(Z_LO, Z_HI, n_unseen)
        m = ~np.asarray(up.is_inside_airfoil(x, z), dtype=bool)
        xs.append(x[m]); zs.append(z[m])
    x, z = np.concatenate(xs)[:n_unseen], np.concatenate(zs)[:n_unseen]
    DC = rng.uniform(0, DC_MAX, n_unseen); DC[DC == 0] = DC_MAX
    rx, rz, rc = [], [], []
    for i in range(0, n_unseen, 2048):
        xt, zt = T(x[i:i + 2048]).requires_grad_(True), T(z[i:i + 2048]).requires_grad_(True)
        r = residuals(net, xt, zt, T(DC[i:i + 2048]))
        for lst, v in zip((rx, rz, rc), r):
            lst.append(v.detach().cpu().numpy().ravel())
    rx, rz, rc = (np.concatenate(a) for a in (rx, rz, rc))
    mom = np.hypot(rx, rz)
    out["unseen"] = {"n": n_unseen, "continuity_mean_abs": float(np.abs(rc).mean()),
                     "continuity_max_abs": float(np.abs(rc).max()),
                     "momentum_mean_abs": float(mom.mean()), "momentum_max_abs": float(mom.max())}
    # locations of the 20 worst continuity and momentum residuals
    wd = up.wall_distance(torch.tensor(x), torch.tensor(z)).numpy().ravel()
    _, j = cKDTree(np.column_stack([data["x"], data["z"]])).query(np.column_stack([x, z]))
    zn_u = data["zone"][j]
    for name, v in (("continuity", np.abs(rc)), ("momentum", mom)):
        top = np.argsort(-v)[:20]
        out["unseen"][f"worst20_{name}"] = [
            {"r": float(v[i]), "x": float(x[i]), "z": float(z[i]), "DC": float(DC[i]),
             "wall_dist": float(wd[i]), "zone": ZONES[zn_u[i]]} for i in top]
    # momentum with the CFD stresses (smooth MLP fit of R_CFD): DC 0.10 (held out), DC 0.05 (training)
    rnet, rloss = fit_R_smooth(ho)
    out["momentum_dc010_with_cfd_R"] = momentum_with_cfd_R(net, rnet, ho["x"], ho["z"], 0.10, ho["zone"]) | {
        "divR_source": "smooth MLP fit of R_CFD at the DC 0.10 cells (autograd divergence)",
        "R_fit_norm_mse": rloss}
    r5 = {"x": data["x"], "z": data["z"], "Y": data["cases"]["dc005"]["Y"]}
    rnet5, rloss5 = fit_R_smooth(r5)
    out["momentum_dc005_with_cfd_R"] = momentum_with_cfd_R(net, rnet5, data["x"], data["z"], 0.05, data["zone"]) | {
        "divR_source": "smooth MLP fit of R_CFD at the DC 0.05 cells (autograd divergence)",
        "R_fit_norm_mse": rloss5}
    out["val_data_loss"] = val_data_loss(net, data)
    # DC sweep
    out["dc_sweep"] = {f"{d:.2f}": {k: v for k, v in net_metrics(net, d).items()
                                    if k in ("Cl_p", "Cd_p", "Cd_wake15", "Cd_wake20")}
                       for d in np.round(np.arange(0, 0.1001, 0.01), 2)}
    Rn = F10[:, 3:]
    out["R_abs_err_dc010"] = {v: float(np.abs(Rn[:, j] - ho["Y"][:, 3 + j]).mean()) for j, v in enumerate(("uu", "uw", "ww"))} | {
        "cfd_mean_abs": {v: float(np.abs(ho["Y"][:, 3 + j]).mean()) for j, v in enumerate(("uu", "uw", "ww"))}}
    return out


def table(results, ref):
    """PINN vs data-only side by side."""
    names = list(results)
    L = []
    for dck, rk in (("delta_dc005", "delta_dc005"), ("delta_dc010", "delta_dc010")):
        L.append(f"\nChanges vs DC 0, {dck[6:]} ({'training fit' if '005' in dck else 'HELD OUT'})")
        L.append(f"{'':12s}" + "".join(f"{n:>14s}" for n in names) + f"{'CFD':>14s}")
        for k in ("Cl_p", "Cd_p", "Cd_f", "Cd_wake15", "Cd_wake20"):
            L.append(f"{k:12s}" + "".join(f"{results[n][dck][k]:+14.6f}" for n in names)
                     + f"{ref[rk][k]:+14.6f}")
    for fld in ("rmse_dc005", "rmse_dc010_heldout"):
        L.append(f"\nField RMSE {fld[5:]} (u / w / p / uu / uw / ww)")
        for zn in ZONES:
            L.append(f"  {zn:10s}" + "   ".join(
                f"{n}: " + " ".join(f"{results[n][fld][zn][v]:.4f}" for v in VARS) for n in names))
    L.append("\nPhysics (unseen points, DC in (0, 0.10]): continuity mean / max, momentum mean / max")
    for n in names:
        u_ = results[n]["unseen"]
        L.append(f"  {n:12s} {u_['continuity_mean_abs']:.4e} / {u_['continuity_max_abs']:.4e}   "
                 f"{u_['momentum_mean_abs']:.4e} / {u_['momentum_max_abs']:.4e}")
    L.append("Momentum at DC 0.10 with the CFD stresses (mean |r| by zone; |f_bar| in brackets)")
    for n in names:
        b = results[n]["momentum_dc010_with_cfd_R"]["by_zone"]
        L.append(f"  {n:12s} " + "  ".join(f"{zn} {b[zn]['mean']:.4f} ({b[zn]['mean_|f_bar|']:.4f})" for zn in ZONES))
    L.append("|R_net - R_CFD| at DC 0.10 (mean; CFD mean |R| in brackets)")
    for n in names:
        r = results[n]["R_abs_err_dc010"]
        L.append(f"  {n:12s} " + "  ".join(f"{v} {r[v]:.5f} ({r['cfd_mean_abs'][v]:.5f})" for v in ("uu", "uw", "ww")))
    L.append("d(Cd_wake 1.5)/dDC")
    for n in names:
        d = results[n]["dwake15_dDC"]
        L.append(f"  {n:12s} net {d['net_central_0.05']:+.5f}   CFD 0->0.10 {d['cfd_0_to_0.10']:+.5f}, "
                 f"0->0.05 {d['cfd_0_to_0.05']:+.5f}, 0.05->0.10 {d['cfd_0.05_to_0.10']:+.5f}")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("t3", "smoke", "train", "eval", "all", "parallel"))
    ap.add_argument("--data", default=DATA_DEFAULT)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--epochs", type=int, default=20_000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--omega0", type=float, default=10.0)
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--w-bc-other", type=float, default=W_BC_OTHER)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ckpt", nargs="*", default=None)
    ap.add_argument("--form", choices=("abs", "diff"), default="abs")
    ap.add_argument("--hidden", type=int, default=6)
    ap.add_argument("--neurons", type=int, default=160)
    ap.add_argument("--n-data", type=int, default=N_DATA)
    ap.add_argument("--val-frac", type=float, default=0.0)
    ap.add_argument("--w-abs", type=float, default=W_ABS)
    ap.add_argument("--scales", default=None, help="scales json (default OUT/scales.json)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=("auto",) + tuple(SPLITS), default="auto",
                    help="training cases: auto = provisional for the [9, 14] file, e2 for the final file")
    ap.add_argument("--structure", choices=("quad", "dc"), default="quad",
                    help="quad: q = N0 + s N1 + s^2 N2 (Amendment 1, version 2); dc: DC as an input (version 1)")
    args = ap.parse_args(argv[1:])
    ref = json.load(open(args.ref or reference_path(args.data))) if args.cmd in ("eval", "all", "parallel") else None
    os.makedirs(args.out, exist_ok=True)
    data = load_training(args.data, args.split)
    print(f"data {args.data}: {len(data['x'])} cells in the domain; split {data['split']}, training cases "
          f"{ {c: v['dc'] for c, v in data['cases'].items()} }; never trained: {TEST_PREFIXES + FPLUS_PREFIXES}")
    print(f"weights: data {W_DATA} (footprint {W_DATA_FOOTPRINT}), pde {W_PDE}, wall {W_WALL}, far field {W_FF} (other DC "
          f"{args.w_bc_other}), outflow {W_OUT}, dR strong {W_DR_STRONG} (x <= {DR_X}, d < {DR_D}) "
          f"/ weak {W_DR_WEAK}", flush=True)
    scales_path = args.scales or os.path.join(args.out, "scales.json")
    size = dict(n_hidden=args.hidden, n_neurons=args.neurons, n_data=args.n_data,
                form=args.form, w_abs=args.w_abs, val_frac=args.val_frac, seed=args.seed,
                structure=args.structure)

    def scales():
        if not os.path.exists(scales_path):
            res, _ = t3(data, args.steps, args.omega0, args.out, args.structure)
            json.dump(res["scales"], open(scales_path, "w"), indent=1)
        s = json.load(open(scales_path))
        print(f"PDE scales (RMS on the data-fitted state, DC 0.05): {s}", flush=True)
        return s

    if args.cmd == "t3":
        res, _ = t3(data, args.steps, args.omega0, args.out, args.structure)
        json.dump(res["scales"], open(scales_path, "w"), indent=1)
        print(json.dumps(res, indent=1))
        return
    if args.cmd == "parallel":
        # PINN, data-only twin and the far-field-weight sensitivity PINN at the
        # same time (subprocesses, above-normal priority), then eval all three
        import subprocess
        scales()
        base = [sys.executable, os.path.abspath(__file__), "train", "--data", args.data,
                "--out", args.out, "--epochs", str(args.epochs), "--omega0", str(args.omega0)]
        if args.ref:
            base += ["--ref", args.ref]
        jobs = {"pinn": base + ["--tag", "pinn"],
                "dataonly": base + ["--tag", "dataonly", "--data-only"],
                "pinn_bc1": base + ["--tag", "pinn_bc1", "--w-bc-other", "1.0"]}
        flags = 0x00008000 if os.name == "nt" else 0          # ABOVE_NORMAL_PRIORITY_CLASS
        procs = {}
        for tag, cmd in jobs.items():
            ck = os.path.join(args.out, f"meanflow_{tag}.pt")
            if os.path.exists(ck) and torch.load(ck, map_location="cpu",
                                                 weights_only=False)["epoch"] == args.epochs:
                print(f"{tag}: complete checkpoint ({args.epochs} epochs) exists, skipped", flush=True)
                continue
            fh = open(os.path.join(args.out, f"train_{tag}.log"), "w")
            procs[tag] = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                           creationflags=flags), fh)
            print(f"started {tag}: pid {procs[tag][0].pid}", flush=True)
        for tag, (pr, fh) in procs.items():
            rc = pr.wait()
            fh.close()
            print(f"{tag} finished, exit {rc}", flush=True)
        args.ckpt = [os.path.join(args.out, f"meanflow_{t}.pt") for t in jobs]
        args.cmd = "eval"
    if args.cmd == "smoke":
        for pde in (True, False):
            tr = Trainer(data, scales=scales(), pde=pde, omega0=args.omega0,
                         w_bc_other=args.w_bc_other)
            info = tr.fit(200, warmup=20, log_every=50)
            print(f"SMOKE {'PINN' if pde else 'data-only'}: {info}", flush=True)
        return
    if args.cmd in ("train", "all"):
        runs = [(not args.data_only, args.tag)] if args.cmd == "train" else [(True, "pinn"), (False, "dataonly")]
        ckpts = []
        for pde, tag in runs:
            tag = tag or ("pinn" if pde else "dataonly")
            tr = Trainer(data, scales=scales(), pde=pde, omega0=args.omega0, w_bc_other=args.w_bc_other, **size)
            print(f"[{tag}] structure {args.structure}, size {args.hidden} x {args.neurons}, data rows/step {tr.n_data}, form {args.form}"
                  f" (weak absolute weight {args.w_abs}), validation rows {len(tr.val_rows)}", flush=True)
            ck = os.path.join(args.out, f"meanflow_{tag}.pt")
            log = os.path.join(args.out, f"meanflow_{tag}_log.jsonl")
            if os.path.exists(log):
                os.remove(log)
            print(f"\n[{tag}] {'PINN' if pde else 'data-only twin'}, {args.epochs} epochs", flush=True)
            info = tr.fit(args.epochs, ckpt=ck, log=log)
            print(f"[{tag}] {info}", flush=True)
            ckpts.append(ck)
        if args.cmd == "train":
            return
        args.ckpt = ckpts
    if args.cmd in ("eval", "all"):
        ho = load_heldout(args.data)
        results = {}
        for ck in args.ckpt:
            net, meta = load_net(ck)
            name = os.path.basename(ck).replace("meanflow_", "").replace(".pt", "")
            results[name] = evaluate(net, data, ho, ref)
            results[name]["meta"] = {"pde": meta["pde"], "epoch": meta["epoch"],
                                     "w_bc_other": meta["w_bc_other"], "data": meta["data"],
                                     "form": meta.get("form", "abs"), "config": meta["config"],
                                     "structure": meta.get("structure", "dc"),
                                     "best_val": meta.get("best_val")}
        txt = table(results, ref)
        print(txt)
        with open(os.path.join(args.out, "eval.json"), "w") as f:
            json.dump({"results": results, "table": txt, "ref": ref}, f, indent=1)


if __name__ == "__main__":
    main(sys.argv)
