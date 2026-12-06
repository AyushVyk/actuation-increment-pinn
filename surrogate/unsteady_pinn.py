"""
2D UNSTEADY Navier-Stokes PINN for NS-DBD BURST plasma actuation on SD7080.

Per-point model: trained for one (Re, AoA) anchor point.
Inputs are (x, z, t, F+, DC) — burst frequency and duty cycle are parametric.

NS-DBD vs AC-DBD scope split:
  - Mode 2 (OpenFOAM, separate)      : AC-DBD constant-on, continuous wall jet.
  - Mode 3/4 (this module)           : NS-DBD short-pulse forcing — much higher
                                       peak amplitude, much lower duty cycle,
                                       triggers shear-layer instability rather
                                       than driving a steady wall jet.

PINN-modelling caveat: the PINN cannot resolve real ns-pulse durations on
convective time scales, so we approximate NS-DBD as a sharp-but-finite pulse
train (sharpness 0.005 of period) with NS-DBD-scale peak amplitude.

Used to compare:
  - Random burst     (Mode 3): query at fixed (F+, DC) in the trained range.
  - Predictive burst (Mode 4): optimize over (F+, DC) for minimum drag.

Unsteady NS (non-dim, normalised by rho*U^2 and chord):
  Momentum (x): du/dt + u*du/dx + v*du/dz = -dp/dx + (1/Re)*(d2u/dx2 + d2u/dz2) + fx
  Momentum (z): dv/dt + u*dv/dx + v*dv/dz = -dp/dz + (1/Re)*(d2v/dx2 + d2v/dz2) + fz
  Continuity:   du/dx + dv/dz = 0

Body force (burst-modulated):
  f(x, z, t, F+, DC) = f_steady(x, z, AMP_MAX_NS) * waveform(t, F+, DC)
  waveform = sharp periodic pulse: on when cos(2π F+ t) > cos(π DC)

Usage:
  py unsteady_pinn.py --anchor 450000 5   # trains one anchor (Re, AoA in deg)
  py unsteady_pinn.py --matrix            # trains ANCHOR_MATRIX in order
  py unsteady_pinn.py            # trains ANCHOR_RE / ANCHOR_AOA (set below)
  py unsteady_pinn.py --smoke    # inference smoke test against XFLR5 Mode-1

Outputs go to "anchor points/" as {CKPT_PREFIX}Re..k_AoA.._{ckpt.pt,
results.txt, loss.csv, timing.csv}. Domain, sampling, BCs and the data
anchor are described in CHANGES.md.
"""

import os
import sys
import csv
import math
import time
import importlib
from dataclasses import dataclass
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse geometry, constants, base actuator spatial template from steady module.
# (PINN-Steady the trained network is not used here — only the utility code:
#  airfoil shape, actuator positions, physical constants, and the spatial
#  body-force template MultiPlasmaActuators. Mode 2 has moved to OpenFOAM.)
steady = importlib.import_module("2d_ns_pinn")
sd7080_upper      = steady.sd7080_upper
sd7080_lower      = steady.sd7080_lower
sd7080_camber     = steady.sd7080_camber
is_inside_airfoil = steady.is_inside_airfoil
N_SURF                    = steady.N_SURF
surface_stations          = steady.surface_stations
wind_axis_pressure_forces = steady.wind_axis_pressure_forces
ACTUATOR_POSITIONS = steady.ACTUATOR_POSITIONS
CHORD_M = steady.CHORD_M
DEVICE  = steady.DEVICE

# Air for the body-force conversion: ISA 20 km, the paper's physical case.
# (The da_ / first da2_ anchors used sea level, 8.25x the authority.)
RHO_AIR = steady.RHO_ISA20     # kg/m^3
NU_AIR  = steady.NU_ISA20      # m^2/s

# NS-DBD peak body force per actuator (per unit span).
# Reference: AC-DBD steady force is ~50 mN/m (steady.AMP_MAX). NS-DBD peak
# during the ns-pulse is 10-100x higher in real hardware; on laptop-scale
# PINN we calibrate down to keep training stable across the Re envelope
# (amp_nondim scales as 1/Re^2, so low-Re anchors see larger non-dim authority;
# at ISA 20 km A_nd = 23.71 / 8.54 / 4.35 / 2.63 at Re = 150k / 250k / 350k / 450k).
# 500 mN/m = 10x AC-DBD, mid-range of NS-DBD literature. Phase 2 cluster
# compute would allow scaling back up to 1000+ mN/m.
AMP_MAX_NS = 500.0    # mN/m (= 0.5 N/m peak per actuator)


# ---------------------------------------------------------------------------
# Burst waveform — smooth pulse train, differentiable
# ---------------------------------------------------------------------------
def burst_waveform(
    t: torch.Tensor, F_plus: torch.Tensor, DC: torch.Tensor,
    sharpness: float = 0.005,
) -> torch.Tensor:
    """
    Sharp periodic pulse train — NS-DBD-style modulation.

      Pulse is "on" when cos(2π F+ t) > cos(π DC)  (fraction DC of each cycle).
      Sigmoid smoothing (sharpness=0.005) gives near-square pulses while
      staying differentiable for autograd.

      Multiplicative DC-envelope (1 − exp(−DC/0.001)) ensures the gate is
      exactly 0 at DC=0 (clean "no actuator" baseline for data anchoring).
      Envelope ≈ 1 for DC ≥ 0.005, so AC-DBD/NS-DBD regimes are unchanged.

    t, F_plus, DC : same-shape tensors (N, 1).
    Returns:        (N, 1) modulation factor in [0, 1].
    """
    phase = 2.0 * math.pi * F_plus * t
    threshold = torch.cos(math.pi * DC)
    raw_gate = torch.sigmoid((torch.cos(phase) - threshold) / sharpness)
    dc_envelope = 1.0 - torch.exp(-DC / 0.001)
    return raw_gate * dc_envelope


class BurstBodyForce:
    """
    Wraps the steady multi-actuator body force with a time-varying modulation.

    The spatial profile (Gaussian, asymmetric, tangent-direction) is identical
    to the steady model. The amplitude is gated by `burst_waveform(t, F+, DC)`.
    """

    def __init__(self, anchor_Re: float, rho: float = RHO_AIR, nu: float = NU_AIR):
        self.steady_bf = steady.MultiPlasmaActuators(
            positions=ACTUATOR_POSITIONS,
            sigma=0.015, z_reach=0.0035,
            downstream_influence=0.06, decay_rate=0.15,
            rho=rho, nu=nu,
        )
        self.anchor_Re = anchor_Re
        # Peak non-dimensional body force of one actuator during a pulse
        self.A_nd = float(self.steady_bf.amp_nondim(AMP_MAX_NS, anchor_Re))

    def __call__(
        self,
        x: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
        F_plus: torch.Tensor, DC: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # NS-DBD peak body force per sample during the "on" pulse.
        amp_phys = torch.full_like(x, AMP_MAX_NS)
        Re_phys  = torch.full_like(x, self.anchor_Re)
        fx_steady, fz_steady = self.steady_bf(x, z, amp_phys, Re_phys)

        # Sharp pulse modulation (NS-DBD)
        gate = burst_waveform(t, F_plus, DC)
        return fx_steady * gate, fz_steady * gate


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class SinAct(nn.Module):
    """sin(omega * x). omega = 1 is the original activation; SIREN uses
    omega = OMEGA0 in every layer (Sitzmann et al. 2020 reference code)."""

    def __init__(self, omega: float = 1.0):
        super().__init__()
        self.omega = float(omega)

    def forward(self, x):
        return torch.sin(self.omega * x) if self.omega != 1.0 else torch.sin(x)


# ---------------------------------------------------------------------------
# Wall distance and the boundary-layer stretched input feature
# (input-feature form of Zhang, Su & Yuan, JCP 541, 114338, 2025)
# ---------------------------------------------------------------------------
DELTA_BL = 5.0e-4
WALL_DIST_CHUNK = 4096
_SEG_CACHE: dict = {}


def _wall_segments(device, dtype):
    """Segment start points A (M, 2) and vectors AB (M, 2) of the closed
    surface polyline for the current GEOMETRY."""
    key = (steady.GEOMETRY, str(device), dtype)
    if key not in _SEG_CACHE:
        cx, cz = steady.airfoil_polyline()
        P = torch.tensor(np.stack([cx, cz], axis=1), dtype=dtype, device=device)
        AB = P[1:] - P[:-1]
        keep = (AB * AB).sum(1) > 0
        _SEG_CACHE[key] = (P[:-1][keep], AB[keep])
    return _SEG_CACHE[key]


def wall_distance(x: torch.Tensor, z: torch.Tensor,
                  chunk: int = WALL_DIST_CHUNK) -> torch.Tensor:
    """Distance (N, 1) from (x, z) to the airfoil surface polyline.
    The nearest segment is found without a graph (chunked over points); the
    distance to that segment is then recomputed with autograd, so dd/dx and
    dd/dz (and second derivatives) are exact almost everywhere — the min is
    differentiable wherever the nearest segment is unique."""
    A, AB = _wall_segments(x.device, x.dtype)
    ab2 = (AB * AB).sum(1)
    with torch.no_grad():
        xs, zs = x.detach().reshape(-1, 1), z.detach().reshape(-1, 1)
        idx = []
        for i in range(0, xs.shape[0], chunk):
            dx = xs[i:i + chunk] - A[:, 0]
            dz = zs[i:i + chunk] - A[:, 1]
            s = ((dx * AB[:, 0] + dz * AB[:, 1]) / ab2).clamp(0.0, 1.0)
            idx.append(((dx - s * AB[:, 0]) ** 2 + (dz - s * AB[:, 1]) ** 2).argmin(1))
        idx = torch.cat(idx) if idx else torch.empty(0, dtype=torch.long, device=x.device)
    a, ab, l2 = A[idx], AB[idx], ab2[idx].unsqueeze(1)
    dx = x.reshape(-1, 1) - a[:, 0:1]
    dz = z.reshape(-1, 1) - a[:, 1:2]
    s = ((dx * ab[:, 0:1] + dz * ab[:, 1:2]) / l2).clamp(0.0, 1.0)
    ex, ez = dx - s * ab[:, 0:1], dz - s * ab[:, 1:2]
    return torch.sqrt(ex * ex + ez * ez + 1e-24)


def _eta_bl_unit(d):
    """log(1 + d/DELTA_BL) / log(1 + 1/DELTA_BL): 0 at the wall, 1 at d = c."""
    return torch.log1p(d / DELTA_BL) / math.log1p(1.0 / DELTA_BL)


def _max_wall_distance() -> float:
    """Largest wall distance in the domain [X_MIN, X_MAX] x [Z_MIN, Z_MAX]
    (attained on its boundary; checked on a dense boundary grid)."""
    n = 2001
    xs = np.linspace(X_MIN, X_MAX, n)
    zs = np.linspace(Z_MIN, Z_MAX, n)
    bx = np.concatenate([xs, xs, np.full(n, X_MIN), np.full(n, X_MAX)])
    bz = np.concatenate([np.full(n, Z_MIN), np.full(n, Z_MAX), zs, zs])
    d = wall_distance(torch.tensor(bx, dtype=torch.float64),
                      torch.tensor(bz, dtype=torch.float64))
    return float(d.max())


def eta_bl_feature(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Wall-normal stretched coordinate mapped to [-1, 1]:
    2 eta(d) / eta(d_max) - 1, eta(d) = log(1 + d/DELTA_BL) / log(1 + 1/DELTA_BL),
    d_max = the largest wall distance in the domain (for the current GEOMETRY)."""
    key = ("dmax", steady.GEOMETRY)
    if key not in _SEG_CACHE:
        _SEG_CACHE[key] = float(_eta_bl_unit(torch.tensor(_max_wall_distance())))
    e = _eta_bl_unit(wall_distance(x, z)) / _SEG_CACHE[key]
    return (2.0 * e - 1.0).clamp(max=1.0)


def scale_inputs(x, z, t):
    """x, z, t mapped linearly to [-1, 1] over the domain and [T_MIN, T_MAX]."""
    return (2.0 * (x - X_MIN) / (X_MAX - X_MIN) - 1.0,
            2.0 * (z - Z_MIN) / (Z_MAX - Z_MIN) - 1.0,
            2.0 * (t - T_MIN) / (T_MAX - T_MIN) - 1.0)


class UnsteadyPINN(nn.Module):
    """
    Inputs : [x, z, t, F+_n, DC_n]            (5 features, default)
             [x, z, eta_bl, t, F+_n, DC_n]    (6 features, bl_stretch)
    Output : [u, v, p]

    siren_init = False: Xavier-normal weights, zero biases, sin activations,
      x, z, t fed raw (x in [-1, 2.5], t in [0, 9]) — every run before the
      pilot/upgrades ablation.
    siren_init = True: Sitzmann et al. (2020) — x, z, t scaled to [-1, 1]
      (F+_n, DC_n already are); every layer is sin(omega0 (W h + b));
      first layer W ~ U(-1/fan_in, 1/fan_in), hidden and output
      W ~ U(-sqrt(6/fan_in)/omega0, +); biases keep PyTorch's default
      U(-1/sqrt(fan_in), +), as in the reference implementation.
    bl_stretch: appends eta_bl_feature(x, z); derivatives in x, z pass
      through the wall distance by autograd.
    The input transforms live inside forward(), so every caller keeps
    passing physical x, z, t and gets derivatives in physical coordinates.
    """

    def __init__(
        self,
        body_force: BurstBodyForce,
        n_hidden: int = 6,
        n_neurons: int = 160,
        siren_init: bool = False,
        omega0: float = 30.0,
        bl_stretch: bool = False,
    ):
        super().__init__()
        self.body_force = body_force
        self.config = {"n_hidden": n_hidden, "n_neurons": n_neurons,
                       "siren_init": bool(siren_init),
                       "omega0": float(omega0) if siren_init else None,
                       "bl_stretch": bool(bl_stretch),
                       "geometry": steady.GEOMETRY}
        self.siren_init = bool(siren_init)
        self.bl_stretch = bool(bl_stretch)
        n_in = 6 if bl_stretch else 5
        w = float(omega0) if siren_init else 1.0

        layers: list[nn.Module] = [nn.Linear(n_in, n_neurons), SinAct(w)]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(n_neurons, n_neurons), SinAct(w)]
        layers.append(nn.Linear(n_neurons, 3))
        self.net = nn.Sequential(*layers)

        linears = [m for m in self.net.modules() if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for i, m in enumerate(linears):
                if not siren_init:
                    nn.init.xavier_normal_(m.weight)
                    nn.init.zeros_(m.bias)
                else:
                    fan_in = m.weight.shape[1]
                    bound = (1.0 / fan_in if i == 0
                             else math.sqrt(6.0 / fan_in) / omega0)
                    m.weight.uniform_(-bound, bound)

    def features(self, x, z, t, F_n, DC_n):
        if self.siren_init:
            xs, zs, ts = scale_inputs(x, z, t)
        else:
            xs, zs, ts = x, z, t
        cols = [xs, zs]
        if self.bl_stretch:
            cols.append(eta_bl_feature(x, z))
        cols += [ts, F_n, DC_n]
        return torch.cat(cols, dim=1)

    def forward(self, x, z, t, F_n, DC_n):
        out = self.net(self.features(x, z, t, F_n, DC_n))
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

    def pde_residuals(
        self,
        x: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
        F_n: torch.Tensor, DC_n: torch.Tensor,
        F_plus: torch.Tensor, DC: torch.Tensor,
        Re_phys: float,
    ):
        u, v, p = self.forward(x, z, t, F_n, DC_n)

        def grad(y, wrt):
            return torch.autograd.grad(
                y, wrt, grad_outputs=torch.ones_like(y),
                create_graph=True, retain_graph=True,
            )[0]

        u_x = grad(u, x);  u_z = grad(u, z);  u_t = grad(u, t)
        v_x = grad(v, x);  v_z = grad(v, z);  v_t = grad(v, t)
        p_x = grad(p, x);  p_z = grad(p, z)
        u_xx = grad(u_x, x);  u_zz = grad(u_z, z)
        v_xx = grad(v_x, x);  v_zz = grad(v_z, z)

        fx, fz = self.body_force(x, z, t, F_plus, DC)
        inv_Re = 1.0 / Re_phys

        res_u = u_t + u * u_x + v * u_z + p_x - inv_Re * (u_xx + u_zz) - fx
        res_v = v_t + u * v_x + v * v_z + p_z - inv_Re * (v_xx + v_zz) - fz
        res_c = u_x + v_z
        return res_u, res_v, res_c


# ---------------------------------------------------------------------------
# Parameter ranges  (NS-DBD with XFLR5 data anchoring at DC=0)
# ---------------------------------------------------------------------------
F_PLUS_MIN, F_PLUS_MAX = 0.33, 3.0    # Floor is 1/(T_MAX - T_DEVELOPED)
                                       # = 1/(9 - 5.5) = 0.286, below which the
                                       # one-period averaging window can't fit
                                       # inside the fully-developed band. We use
                                       # F+_min = 0.33 (~15% margin) so every
                                       # search candidate averages over exactly
                                       # one full period entirely within
                                       # fully-developed flow — Mode 4 candidates
                                       # are compared on equal footing.
DC_MIN, DC_MAX         = 0.0, 0.10    # DC=0 included so PINN can be anchored
                                       # to XFLR5 no-actuator baseline at DC=0
T_MIN, T_MAX           = 0.0, 9.0     # extended from 7.0 — needed to keep all
                                       # F+ search candidates' one-period
                                       # averaging windows within the fully-
                                       # developed band [T_DEVELOPED, T_MAX].
                                       # At F+_min=0.33, period=3.03 — window
                                       # = [5.97, 9.0] = 3.03 of post-Wagner
                                       # convective time. ~28% more training
                                       # time than T_MAX=7 was, but eliminates
                                       # the F+-dependent transient-contamination
                                       # bias in Mode 4's grid search.
T_DEVELOPED            = 5.5          # Earliest time the flow is *fully
                                       # developed* (~95% of Wagner buildup
                                       # complete, wake shedding statistically
                                       # meaningful for separated cases). Both
                                       # inference time-averaging AND the DA
                                       # anchor sample inside [T_DEVELOPED,
                                       # T_MAX]. Single constant — no
                                       # transient/quasi-steady ambiguity.
                                       # NB: by Jones' approximation Wagner
                                       # buildup is Phi(11) = 0.888 at t=5.5,
                                       # 0.926 at t=9 (95% needs t ~ 13).

# ---------------------------------------------------------------------------
# Domain — chord-aligned, LE at x=0, TE at x=1. Upstream inflow, downstream
# outflow with room for the wake, far-field top/bottom far enough that a
# vortex-corrected target is accurate. (Old domain [0,1] x [-0.5,0.5] with
# undisturbed freestream at z=±0.45 penalised circulation; see CHANGES.md.)
# ---------------------------------------------------------------------------
X_MIN, X_MAX           = -1.0, 2.5
Z_MIN, Z_MAX           = -1.0, 1.0

# Stratified interior / initial-condition sampling (fractions of the total).
NEAR_BOX_X             = (-0.1, 1.2)   # near-body box
NEAR_BOX_Z             = (-0.25, 0.25)
WAKE_X0                = 1.0           # wake band starts at the TE
WAKE_HALF_WIDTH        = 0.15          # |z - z_wake(x)| < WAKE_HALF_WIDTH
WALL_LAYER             = 0.03          # wall-layer points: d = WALL_LAYER * u^2
                                       # along the outward normal, u ~ U(0,1)
                                       # (laminar BL ~0.007c at Re = 450k)
FRAC_WALL              = 0.15          # wall layer
FRAC_NEAR, FRAC_WAKE   = 0.35, 0.20    # remainder (0.30) uniform over domain

# Boundary-point split of the far-field budget, proportional to edge length:
# top + bottom 3.5 each, inflow 2, outflow 2 (total 11).
FRAC_BC_TOPBOT         = 7.0 / 11.0
FRAC_BC_INFLOW         = 2.0 / 11.0    # remainder (2/11) is outflow

# Far-field point vortex: bound circulation at the quarter chord on the
# camber line, clockwise, strength Gamma(t) = 0.5 * CL_ref * Phi(2t).
VORTEX_X0              = 0.25

# Wagner function, R. T. Jones approximation, s in semichords (s = 2t):
#   Phi(s) = 1 - WAGNER_A1 exp(-WAGNER_B1 s) - WAGNER_A2 exp(-WAGNER_B2 s)
WAGNER_A1, WAGNER_B1   = 0.165, 0.0455
WAGNER_A2, WAGNER_B2   = 0.335, 0.3

# Data anchor: weight of the lift term relative to the CDp term.
W_CL                   = 1.0

# Loss weights (loss_from_points defaults).
W_PDE                  = 2.0
W_BC                   = 1.0           # wall no-slip
W_FS                   = 1.0           # far field + outflow
W_IC                   = 1.0           # initial condition
W_ANCHOR               = 1.0           # XFLR5 Cd_p + lift anchor (ANCHOR = "xflr5")
W_DATA                 = max(W_BC, W_FS, W_IC)   # CFD interior data (ANCHOR = "cfd")

# Supervision source (pilot/cfd-anchor).
#   ANCHOR = "cfd"   : OpenFOAM interior data loss (baseline, DC = 0); no XFLR5
#                      term in the loss (XFLR5 kept for printed comparisons).
#   ANCHOR = "xflr5" : XFLR5 Cd_p + Wagner-ramped lift anchor (pre-CFD runs).
#   BC_SOURCE = "cfd"    : top / bottom / inflow Dirichlet (u, w, p) and outflow
#                          p from the OpenFOAM boundary lines.
#   BC_SOURCE = "vortex" : freestream + Wagner-ramped bound vortex.
ANCHOR                 = "cfd"
BC_SOURCE              = "cfd"
N_DATA                 = 4096          # CFD data rows per epoch
CFD_DIR                = os.path.join("anchor points", "cfd_data", "pinn_data")
CFD_CASES = {   # (Re, AoA) -> training files (baseline, DC = 0 only)
    (450_000, 5.0): {"fields": "cfd_450k_a5_fields_t0-9.npz",
                     "boundary": "cfd_450k_a5_boundary.npz",
                     "summary": os.path.join("cfd_validation", "base_450k_a5",
                                             "summary.json")},
}
VALIDATION_TAG         = "VALIDATION_ONLY"

# Monitoring of baseline (DC=0) lift and drag during training.
LIFT_CHECK_EVERY       = 2000          # Adam epochs
LIFT_CHECK_EVERY_LBFGS = 250           # L-BFGS iterations
LIFT_CHECK_N_T         = 8
LIFT_WARN_FRAC         = 0.3           # warn if Cl_p < 0.3 CL_ref ...
LIFT_WARN_AFTER        = 20_000        # ... after this many Adam epochs

# Checkpoint / results stem prefix. "da2_" = lifting domain + lift anchor;
# old "da_" checkpoints (non-lifting) are never loaded by this code.
CKPT_PREFIX            = "da2_"


def normalise_F(F: torch.Tensor) -> torch.Tensor:
    return 2.0 * (F - F_PLUS_MIN) / (F_PLUS_MAX - F_PLUS_MIN) - 1.0


def normalise_DC(DC: torch.Tensor) -> torch.Tensor:
    return 2.0 * (DC - DC_MIN) / (DC_MAX - DC_MIN) - 1.0


# ---------------------------------------------------------------------------
# Wagner function and far-field bound vortex
# ---------------------------------------------------------------------------
def wagner_phi(s):
    """Wagner's indicial lift function (R. T. Jones approximation).
    s = distance travelled in semichords (s = 2t for t in chords / U).
    Phi(0) = 0.5, Phi(inf) = 1. Accepts a float or a tensor."""
    exp = torch.exp if torch.is_tensor(s) else math.exp
    return 1.0 - WAGNER_A1 * exp(-WAGNER_B1 * s) - WAGNER_A2 * exp(-WAGNER_B2 * s)


VORTEX_Z0 = float(sd7080_camber(np.array([VORTEX_X0]))[0])
Z_TE      = float(sd7080_camber(np.array([1.0]))[0])


def vortex_gamma(t, CL_ref: float):
    """Bound circulation (units U c) after an impulsive start:
    Gamma(t) = 0.5 CL_ref Phi(2t)  (Kutta-Joukowski: CL = 2 Gamma / (U c))."""
    return 0.5 * CL_ref * wagner_phi(2.0 * t)


def vortex_induced(x, z, gamma):
    """Velocity induced by a CLOCKWISE point vortex of strength gamma at
    (VORTEX_X0, VORTEX_Z0):
        u = +gamma (z - z0) / (2 pi r^2),   v = -gamma (x - x0) / (2 pi r^2)
    so u > 0 above the vortex and v < 0 downstream of it (lifting sense)."""
    dx = x - VORTEX_X0
    dz = z - VORTEX_Z0
    k = gamma / (2.0 * math.pi * (dx * dx + dz * dz))
    return k * dz, -k * dx


def far_field_target(x, z, t, aoa_rad: float, CL_ref: float):
    """Far-field (u, v, p): freestream (cos a, sin a) plus the Wagner-ramped
    bound vortex. p = 0.5 (1 - |u|^2) (p non-dim by rho U^2, p_inf = 0)."""
    u_i, v_i = vortex_induced(x, z, vortex_gamma(t, CL_ref))
    u = math.cos(aoa_rad) + u_i
    v = math.sin(aoa_rad) + v_i
    return u, v, 0.5 * (1.0 - u * u - v * v)


def z_wake(x, aoa_rad: float):
    """Wake centreline: straight from the TE along the freestream direction."""
    return Z_TE + (x - 1.0) * math.tan(aoa_rad)


# ---------------------------------------------------------------------------
# OpenFOAM supervision: interior field data and boundary values
# (anchor points/cfd_data/pinn_data/README.md defines the files)
# ---------------------------------------------------------------------------
VALIDATION_FILES = (      # actuated OpenFOAM runs: evaluation only, never training
    "cfd_450k_a5_F1_DC005_fields_VALIDATION_ONLY.npz",
    "cfd_450k_a5_F1_DC010_fields_VALIDATION_ONLY.npz",
)


def assert_training_file(path: str):
    """Validation data must never enter training (by tag and by name)."""
    name = os.path.basename(path)
    assert VALIDATION_TAG not in name and name not in VALIDATION_FILES, (
        f"{path} is {VALIDATION_TAG} data and must never be used for training")


def _check_case(d, path, Re_phys, aoa_deg, dc=0.0):
    assert abs(float(d["re"]) - Re_phys) < 1.0, f"{path}: Re {float(d['re'])} != {Re_phys}"
    assert abs(float(d["aoa"]) - aoa_deg) < 1e-9, f"{path}: AoA {float(d['aoa'])} != {aoa_deg}"
    assert float(d["dc"]) == dc, f"{path}: DC {float(d['dc'])} != {dc}"


class CFDFields:
    """Baseline (DC = 0) OpenFOAM cell-centre (u, w, p) at the stored times,
    for the interior data loss. Rows whose (x, z) is inside the PINN aerofoil
    (current GEOMETRY) are dropped. sample(n) draws n rows uniformly from all
    (stored time, cell) pairs, no time interpolation, with DC = 0 and
    F+ ~ U(F_PLUS_MIN, F_PLUS_MAX) per row (the force is exactly 0 at DC = 0)."""

    def __init__(self, path: str, Re_phys: float, aoa_deg: float, device=DEVICE):
        assert_training_file(path)
        d = np.load(path)
        _check_case(d, path, Re_phys, aoa_deg, dc=0.0)
        x, z = d["x"], d["z"]
        inside = is_inside_airfoil(x, z)
        keep = ~inside
        self.path = path
        self.n_total = int(len(x))
        self.n_dropped = int(inside.sum())
        self.dropped_xz = np.stack([x[inside], z[inside]], axis=1)
        f32 = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
        self.x, self.z = f32(x[keep]), f32(z[keep])
        self.t = f32(d["t"])
        self.u, self.w, self.p = f32(d["u"][:, keep]), f32(d["w"][:, keep]), f32(d["p"][:, keep])
        self.region = d["region"][keep]
        self.n_times, self.n_cells = self.u.shape
        self.device = device

    def sample(self, n: int) -> dict:
        it = torch.randint(self.n_times, (n,), device=self.device)
        ic = torch.randint(self.n_cells, (n,), device=self.device)
        F = torch.empty(n, 1, device=self.device).uniform_(F_PLUS_MIN, F_PLUS_MAX)
        DC = torch.zeros(n, 1, device=self.device)
        c = lambda a: a.reshape(-1, 1)
        return {"x": c(self.x[ic]), "z": c(self.z[ic]), "t": c(self.t[it]),
                "F_n": normalise_F(F), "DC_n": normalise_DC(DC), "F": F, "DC": DC,
                "u": c(self.u[it, ic]), "w": c(self.w[it, ic]), "p": c(self.p[it, ic])}


class CFDBoundary:
    """OpenFOAM (u, w, p) on the four domain boundary lines, interpolated
    linearly in position along each line and linearly in time between the
    stored times (clamped outside them). Exact at stored (position, time)."""

    LINE_COORD = {"inflow": "z", "outflow": "z", "bottom": "x", "top": "x"}

    def __init__(self, path: str, Re_phys: float, aoa_deg: float, device=DEVICE):
        assert_training_file(path)
        d = np.load(path)
        _check_case(d, path, Re_phys, aoa_deg, dc=0.0)
        self.path = path
        f64 = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
        self.t = f64(d["t"])
        self.s, self.v = {}, {}
        for i, name in enumerate(d["line_names"]):
            name = str(name)
            m = d["line"] == i
            s = d[self.LINE_COORD[name]][m]
            o = np.argsort(s)
            self.s[name] = f64(s[o])
            self.v[name] = f64(np.stack([d["u"][:, m][:, o], d["w"][:, m][:, o],
                                         d["p"][:, m][:, o]], axis=-1))   # (T, n, 3)

    @staticmethod
    def _bracket(grid, q):
        i = (torch.searchsorted(grid, q.contiguous(), right=True) - 1).clamp(0, len(grid) - 2)
        f = ((q - grid[i]) / (grid[i + 1] - grid[i])).clamp(0.0, 1.0)
        return i, f

    def __call__(self, name: str, s: torch.Tensor, t: torch.Tensor):
        """(u, w, p), each shaped like s, at positions s along line `name`
        (z for inflow / outflow, x for top / bottom) and times t."""
        shape, dt = s.shape, s.dtype
        sq = s.reshape(-1).to(self.t.device, torch.float64)
        tq = t.reshape(-1).to(self.t.device, torch.float64)
        js, fs = self._bracket(self.s[name], sq)
        it, ft = self._bracket(self.t, tq)
        V = self.v[name]
        fs, ft = fs.unsqueeze(1), ft.unsqueeze(1)
        out = ((1 - ft) * ((1 - fs) * V[it, js] + fs * V[it, js + 1])
               + ft * ((1 - fs) * V[it + 1, js] + fs * V[it + 1, js + 1]))
        out = out.to(dt).to(s.device)
        return tuple(out[:, k].reshape(shape) for k in range(3))


@dataclass
class CFDSupervision:
    """What the CFD contributes to training: interior data (or None), boundary
    values (or None), and the CL used by the vortex BC when bc is None."""
    fields: "CFDFields | None" = None
    bc: "CFDBoundary | None" = None
    n_data: int = N_DATA
    cl_ref_vortex: float = 0.0


def cfd_reference(Re_phys: float, aoa_deg: float) -> dict | None:
    """Baseline CFD time averages over [5.5, 9] (summary.json), for printing."""
    case = CFD_CASES.get((int(round(Re_phys)), float(aoa_deg)))
    if case is None:
        return None
    path = os.path.join(CFD_DIR, case["summary"])
    if not os.path.exists(path):
        return None
    import json
    with open(path) as f:
        a = json.load(f)["average"]
    return {"CL": a["Cl_p"], "CDp": a["Cd_p"], "CDf": a["Cd_f"], "src": "CFD"}


def make_supervision(Re_phys: float, aoa_deg: float, anchor_mode: str = None,
                     bc_source: str = None, n_data: int = N_DATA):
    """(xflr5_anchor, cfd, ref) for a run.
    xflr5_anchor: {"CDp", "CL"} for the XFLR5 loss term, None with ANCHOR = "cfd".
    cfd: CFDSupervision or None (ANCHOR = "xflr5" and BC_SOURCE = "vortex").
    ref: {"CL", "CDp", "src"} for printed lift checks (CFD if available)."""
    anchor_mode = anchor_mode or ANCHOR
    bc_source = bc_source or BC_SOURCE
    assert anchor_mode in ("cfd", "xflr5") and bc_source in ("cfd", "vortex")
    xflr5 = None
    if anchor_mode == "xflr5":
        bl = xflr5_baseline(Re_phys, aoa_deg)
        xflr5 = {"CDp": bl["CDp"], "CL": bl["CL"]}
    cref = cfd_reference(Re_phys, aoa_deg)
    ref = cref or (dict(xflr5, src="XFLR5") if xflr5 else None)
    if anchor_mode == "xflr5" and bc_source == "vortex":
        return xflr5, None, ref
    case = CFD_CASES.get((int(round(Re_phys)), float(aoa_deg)))
    if case is None:
        raise FileNotFoundError(f"no CFD data for Re {Re_phys:.0f}, AoA {aoa_deg}")
    cfd = CFDSupervision(n_data=n_data)
    if anchor_mode == "cfd":
        cfd.fields = CFDFields(os.path.join(CFD_DIR, case["fields"]), Re_phys, aoa_deg)
    if bc_source == "cfd":
        cfd.bc = CFDBoundary(os.path.join(CFD_DIR, case["boundary"]), Re_phys, aoa_deg)
    else:
        # vortex BC without XFLR5: circulation from the CFD baseline lift
        cfd.cl_ref_vortex = xflr5["CL"] if xflr5 else cref["CL"]
    return xflr5, cfd, ref


# ---------------------------------------------------------------------------
# Collocation samplers
# ---------------------------------------------------------------------------
def _reject_inside(x, z):
    keep = ~torch.tensor(
        is_inside_airfoil(x.cpu().numpy().flatten(), z.cpu().numpy().flatten()),
        dtype=torch.bool,
    ).reshape(-1, 1)
    return x[keep[:, 0]], z[keep[:, 0]]


def _uniform(n: int, lo: float, hi: float) -> torch.Tensor:
    return torch.empty(n, 1).uniform_(lo, hi)


def _x_le_clustered(n: int) -> torch.Tensor:
    """x = 1 - cos(pi/2 * b), b ~ U(0, 1): full chord, clustered toward the LE."""
    return 1.0 - torch.cos(0.5 * math.pi * torch.rand(n, 1))


def _xz_wall_layer(n, aoa_rad):
    """Surface point (LE-clustered x, upper or lower surface with equal
    probability), stepped along the local outward normal by
    d = WALL_LAYER * u^2, u ~ U(0, 1): dense near the wall, thinning out to
    WALL_LAYER."""
    x = _x_le_clustered(n).numpy().ravel()
    upper = np.random.rand(n) < 0.5
    surf = np.where(upper, sd7080_upper(x), sd7080_lower(x))
    h = 1e-4
    slope = np.where(upper,
                     sd7080_upper(x + h) - sd7080_upper(x - h),
                     sd7080_lower(x + h) - sd7080_lower(x - h)) / (2 * h)
    # outward normal: upper (-z', 1), lower (z', -1), normalised
    sign = np.where(upper, 1.0, -1.0)
    norm = np.sqrt(1.0 + slope ** 2)
    nx, nz = -sign * slope / norm, sign / norm
    d = WALL_LAYER * np.random.rand(n) ** 2
    col = lambda a: torch.tensor(a, dtype=torch.float32).reshape(-1, 1)
    return col(x + d * nx), col(surf + d * nz)


def _xz_near(n, aoa_rad):
    return _uniform(n, *NEAR_BOX_X), _uniform(n, *NEAR_BOX_Z)


def _xz_wake(n, aoa_rad):
    x = _uniform(n, WAKE_X0, X_MAX)
    return x, z_wake(x, aoa_rad) + _uniform(n, -WAKE_HALF_WIDTH, WAKE_HALF_WIDTH)


def _xz_domain(n, aoa_rad):
    return _uniform(n, X_MIN, X_MAX), _uniform(n, Z_MIN, Z_MAX)


def _draw_outside(n: int, region, aoa_rad: float):
    """n points from `region`, rejecting those inside the airfoil."""
    collected, have = [torch.empty(0, 2)], 0
    while have < n:
        x, z = _reject_inside(*region(2 * (n - have), aoa_rad))
        collected.append(torch.cat([x, z], dim=1))
        have += x.shape[0]
    pts = torch.cat(collected, dim=0)[:n]
    return pts[:, 0:1], pts[:, 1:2]


def sample_xz(n: int, aoa_deg: float):
    """Stratified fluid points, in this order: FRAC_WALL in the wall layer,
    FRAC_NEAR in the near-body box, FRAC_WAKE in the wake band, the rest
    uniform over the whole domain."""
    aoa_rad = math.radians(aoa_deg)
    n_wall = int(round(FRAC_WALL * n))
    n_near = int(round(FRAC_NEAR * n))
    n_wake = int(round(FRAC_WAKE * n))
    parts = [_draw_outside(n_wall, _xz_wall_layer, aoa_rad),
             _draw_outside(n_near, _xz_near, aoa_rad),
             _draw_outside(n_wake, _xz_wake, aoa_rad),
             _draw_outside(n - n_wall - n_near - n_wake, _xz_domain, aoa_rad)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def _sample_params(n: int):
    """Random (t, F+, DC) across the trained ranges."""
    return (_uniform(n, T_MIN, T_MAX),
            _uniform(n, F_PLUS_MIN, F_PLUS_MAX),
            _uniform(n, DC_MIN, DC_MAX))


def sample_interior(n: int, aoa_deg: float):
    """Random (x, z, t, F+, DC) inside the fluid domain (stratified in x, z)."""
    x, z = sample_xz(n, aoa_deg)
    t, F, DC = _sample_params(n)

    x = x.to(DEVICE).requires_grad_(True)
    z = z.to(DEVICE).requires_grad_(True)
    t = t.to(DEVICE).requires_grad_(True)
    F = F.to(DEVICE)
    DC = DC.to(DEVICE)
    return x, z, t, normalise_F(F), normalise_DC(DC), F, DC


def sample_wall(n: int):
    """Random points on the upper/lower airfoil surface across time.
    x = 1 - cos(pi/2 * b), b ~ U(0, 1): full chord, clustered toward the LE."""
    half = n // 2
    x_up = _x_le_clustered(half)
    z_up = torch.tensor(sd7080_upper(x_up.numpy().flatten()),
                        dtype=torch.float32).reshape(-1, 1)
    z_up = z_up + 1e-4
    x_lo = _x_le_clustered(n - half)
    z_lo = torch.tensor(sd7080_lower(x_lo.numpy().flatten()),
                        dtype=torch.float32).reshape(-1, 1)
    z_lo = z_lo - 1e-4

    x = torch.cat([x_up, x_lo], dim=0).to(DEVICE)
    z = torch.cat([z_up, z_lo], dim=0).to(DEVICE)
    t, F, DC = (a.to(DEVICE) for a in _sample_params(n))
    return x, z, t, normalise_F(F), normalise_DC(DC)


def sample_boundary(n: int, aoa_deg: float, CL_ref: float,
                    bc_cfd: "CFDBoundary | None" = None) -> dict:
    """Far-field and outflow points across time, with their targets.

    n is split by edge length: FRAC_BC_TOPBOT on z = Z_MIN / Z_MAX,
    FRAC_BC_INFLOW on x = X_MIN, the rest on the outflow x = X_MAX.
      far field (top, bottom, inflow): (u, v, p) = far_field_target, or the
        OpenFOAM boundary values if bc_cfd is given (same for every F+, DC)
      outflow: du/dx = dv/dx = 0, plus p = far-field target (or the OpenFOAM
        outflow line) outside the wake band
    CL_ref = 0 gives the plain freestream (ignored with bc_cfd).
    """
    aoa_rad = math.radians(aoa_deg)
    n_tb  = int(round(FRAC_BC_TOPBOT * n))
    n_in  = int(round(FRAC_BC_INFLOW * n))
    n_out = n - n_tb - n_in
    n_top = n_tb // 2

    x_ff = torch.cat([_uniform(n_tb, X_MIN, X_MAX),
                      torch.full((n_in, 1), X_MIN)])
    z_ff = torch.cat([torch.full((n_top, 1), Z_MAX),
                      torch.full((n_tb - n_top, 1), Z_MIN),
                      _uniform(n_in, Z_MIN, Z_MAX)])
    t_ff, F_ff, DC_ff = _sample_params(n_tb + n_in)
    x_out = torch.full((n_out, 1), X_MAX)
    z_out = _uniform(n_out, Z_MIN, Z_MAX)
    t_out, F_out, DC_out = _sample_params(n_out)
    if bc_cfd is None:
        u_ff, v_ff, p_ff = far_field_target(x_ff, z_ff, t_ff, aoa_rad, CL_ref)
        _, _, p_out = far_field_target(x_out, z_out, t_out, aoa_rad, CL_ref)
    else:
        parts = [bc_cfd("top", x_ff[:n_top], t_ff[:n_top]),
                 bc_cfd("bottom", x_ff[n_top:n_tb], t_ff[n_top:n_tb]),
                 bc_cfd("inflow", z_ff[n_tb:], t_ff[n_tb:])]
        u_ff, v_ff, p_ff = (torch.cat([q[k].cpu() for q in parts]) for k in range(3))
        p_out = bc_cfd("outflow", z_out, t_out)[2].cpu()
    in_wake = (z_out - z_wake(x_out, aoa_rad)).abs() < WAKE_HALF_WIDTH

    bc = dict(
        x_ff=x_ff, z_ff=z_ff, t_ff=t_ff,
        F_ff=normalise_F(F_ff), DC_ff=normalise_DC(DC_ff),
        u_ff=u_ff, v_ff=v_ff, p_ff=p_ff,
        x_out=x_out, z_out=z_out, t_out=t_out,
        F_out=normalise_F(F_out), DC_out=normalise_DC(DC_out),
        p_out=p_out, keep_p_out=~in_wake[:, 0],
    )
    return {k: v.to(DEVICE) for k, v in bc.items()}


def sample_initial(n: int, aoa_deg: float):
    """t=0 points: enforce initial condition = freestream inflow (impulsive start).
    Same stratified (x, z) scheme as the interior."""
    x, z = sample_xz(n, aoa_deg)
    t  = torch.zeros(n, 1)
    F  = _uniform(n, F_PLUS_MIN, F_PLUS_MAX)
    DC = _uniform(n, DC_MIN, DC_MAX)
    return (
        x.to(DEVICE), z.to(DEVICE), t.to(DEVICE),
        normalise_F(F).to(DEVICE), normalise_DC(DC).to(DEVICE),
    )


def sample_points(n_colloc: int, aoa_deg: float, CL_ref: float,
                  int_mult: int = 1, rad: "RADSampler | None" = None,
                  cfd: "CFDSupervision | None" = None) -> dict:
    """One full set of collocation points (interior, wall, boundary, IC, and
    CFD data rows if cfd.fields is set). int_mult multiplies the interior
    count only. With an active RAD sampler, a share rad.frac of the interior
    points is drawn from its residual-weighted pool and the rest from the
    stratified sampler. cfd.bc replaces the vortex far-field targets."""
    pts = _sample_points(n_colloc, aoa_deg, CL_ref, int_mult, rad,
                         cfd.bc if cfd is not None else None)
    if cfd is not None and cfd.fields is not None:
        pts["data"] = cfd.fields.sample(cfd.n_data)
    return pts


def _sample_points(n_colloc, aoa_deg, CL_ref, int_mult, rad, bc_cfd):
    n_int = int_mult * n_colloc
    if rad is not None and rad.ready:
        n_rad = int(round(rad.frac * n_int))
        strat = sample_interior(n_int - n_rad, aoa_deg)
        drawn = rad.draw(n_rad)
        interior = tuple(torch.cat([a, b]) for a, b in zip(strat, drawn))
    else:
        interior = sample_interior(n_int, aoa_deg)
    return {
        "int":  interior,
        "wall": sample_wall(n_colloc),
        "bc":   sample_boundary(n_colloc, aoa_deg, CL_ref, bc_cfd),
        "ic":   sample_initial(n_colloc // 4, aoa_deg),
    }


# ---------------------------------------------------------------------------
# Training options for the pilot/upgrades ablation (defaults = old behaviour)
# ---------------------------------------------------------------------------
@dataclass
class TrainOpts:
    causal: bool = False          # causal time weighting of the PDE residual
    causal_eps: float = 1.0
    causal_chunks: int = 16
    rad: bool = False             # residual-based adaptive distribution (Wu et al.)
    rad_every: int = 1000
    rad_k: float = 1.0
    rad_c: float = 1.0
    rad_pool: int = 100_000
    rad_frac: float = 0.5
    int_mult: int = 1             # interior points = int_mult * n_colloc


def causal_pde_loss(sq: torch.Tensor, t: torch.Tensor, n_chunks: int, eps: float):
    """Causal weighting (Wang, Sankaran & Perdikaris): split [T_MIN, T_MAX]
    into n_chunks, L_k = mean of `sq` over the points with t in chunk k,
    loss = mean_k w_k L_k with w_k = exp(-eps sum_{j<k} L_j) (detached).
    Empty chunks contribute L_k = 0. Returns (loss, w)."""
    k = ((t.detach().reshape(-1) - T_MIN) / (T_MAX - T_MIN) * n_chunks).long()
    k = k.clamp(0, n_chunks - 1)
    sums = torch.zeros(n_chunks, device=sq.device, dtype=sq.dtype).index_add(
        0, k, sq.reshape(-1))
    counts = torch.bincount(k, minlength=n_chunks).clamp(min=1).to(sq.dtype)
    L = sums / counts
    with torch.no_grad():
        Ld = L.detach()
        w = torch.exp(-eps * (torch.cumsum(Ld, 0) - Ld))
    return (w * L).mean(), w


def pde_residual_magnitude(model, Re_phys, x, z, t, F, DC, chunk: int = 4096):
    """|r| = sqrt(r_x^2 + r_z^2 + r_c^2) per point (no graph kept), chunked.
    x, z, t, F, DC are physical-value (N, 1) tensors on DEVICE."""
    out = []
    with torch.enable_grad():
        for i in range(0, x.shape[0], chunk):
            sl = slice(i, i + chunk)
            xi = x[sl].detach().clone().requires_grad_(True)
            zi = z[sl].detach().clone().requires_grad_(True)
            ti = t[sl].detach().clone().requires_grad_(True)
            ru, rv, rc = model.pde_residuals(xi, zi, ti, normalise_F(F[sl]),
                                             normalise_DC(DC[sl]), F[sl], DC[sl],
                                             Re_phys)
            out.append(torch.sqrt(ru ** 2 + rv ** 2 + rc ** 2).detach())
            del ru, rv, rc, xi, zi, ti
    return torch.cat(out)


def region_of(x, z, aoa_rad):
    """0 = near-body box, 1 = wake band (x >= WAKE_X0, |z - z_wake| <
    WAKE_HALF_WIDTH, outside the box), 2 = rest of the domain."""
    near = ((x >= NEAR_BOX_X[0]) & (x <= NEAR_BOX_X[1])
            & (z >= NEAR_BOX_Z[0]) & (z <= NEAR_BOX_Z[1]))
    wake = (x >= WAKE_X0) & ((z - z_wake(x, aoa_rad)).abs() < WAKE_HALF_WIDTH) & ~near
    return torch.where(near, 0, torch.where(wake, 1, 2))


REGION_NAMES = ("near", "wake", "outer")


class RADSampler:
    """Residual-based adaptive distribution (Wu et al., CMAME 2023).
    refresh(): draw a pool of interior space-time points with the stratified
    sampler, evaluate |r| there and set p ~ |r|^k / mean(|r|^k) + c.
    draw(n): n pool points without replacement, with probability p."""

    def __init__(self, aoa_deg: float, opts: TrainOpts):
        self.aoa_deg = aoa_deg
        self.k, self.c = opts.rad_k, opts.rad_c
        self.n_pool, self.frac = opts.rad_pool, opts.rad_frac
        self.ready = False

    def set_pool(self, x, z, t, F, DC, r):
        """Pool (physical values, (N, 1) on DEVICE) and residual magnitudes."""
        self.x, self.z, self.t, self.F, self.DC = x, z, t, F, DC
        rk = r.reshape(-1) ** self.k
        p = rk / rk.mean().clamp(min=1e-30) + self.c
        self.p = p / p.sum()
        self.r = r.reshape(-1)
        self.ready = True

    def refresh(self, model, Re_phys: float) -> dict:
        x, z = sample_xz(self.n_pool, self.aoa_deg)
        t, F, DC = _sample_params(self.n_pool)
        x, z, t, F, DC = (a.to(DEVICE) for a in (x, z, t, F, DC))
        was_training = model.training
        model.eval()
        r = pde_residual_magnitude(model, Re_phys, x, z, t, F, DC)
        model.train(was_training)
        self.set_pool(x, z, t, F, DC, r)
        return self.region_shares()

    def draw(self, n: int):
        idx = torch.multinomial(self.p, n, replacement=False)
        x = self.x[idx].clone().requires_grad_(True)
        z = self.z[idx].clone().requires_grad_(True)
        t = self.t[idx].clone().requires_grad_(True)
        F, DC = self.F[idx], self.DC[idx]
        return x, z, t, normalise_F(F), normalise_DC(DC), F, DC

    def region_shares(self) -> dict:
        """Share of the RAD probability mass (= expected share of RAD points)
        in each region, the pool's own share (= the stratified sampler's), and
        the mean |r| per region."""
        reg = region_of(self.x, self.z, math.radians(self.aoa_deg)).reshape(-1)
        out = {"r_mean": float(self.r.mean()), "r_max": float(self.r.max())}
        for i, name in enumerate(REGION_NAMES):
            m = reg == i
            out[f"rad_share_{name}"] = float(self.p[m].sum())
            out[f"strat_share_{name}"] = float(m.float().mean())
            out[f"r_mean_{name}"] = float(self.r[m].mean()) if m.any() else float("nan")
        return out


# ---------------------------------------------------------------------------
# Data anchor — ties the network's no-actuator state to the XFLR5 polar
# ---------------------------------------------------------------------------
ANCHOR_N_T = 4     # time samples in [T_DEVELOPED, T_MAX] per anchor evaluation


def compute_data_anchor_loss(
    model: UnsteadyPINN,
    Re_phys: float,
    aoa_deg: float,
    xflr5_CDp: float,
    xflr5_CL: float,
    n_x: int = N_SURF,
    n_t: int = ANCHOR_N_T,
    bl_offset: float = 0.0,
) -> torch.Tensor:
    """At DC=0 (no actuator) the network's pressure drag must match XFLR5 CDp
    and its pressure lift must follow the Wagner-ramped XFLR5 CL:

        L = ((<Cd_p>_t - CDp) / CDp)^2
            + W_CL * < ((Cl_p(t) - CL Phi(2t)) / CL)^2 >_t

    CDp is a steady polar value, so it is matched by the time mean; the lift
    target varies with t, so it is matched sample by sample. The Wagner factor
    keeps the lift target consistent with the far-field vortex BC.

    Cp = 2 * p_PINN where p is the network's direct pressure output
    (non-dimensionalised by ρU²; gauge fixed by the far-field p BC). Valid
    in separated flow, unlike Bernoulli's Cp = 1 - |u|². Forces are in the
    wind axes (wind_axis_pressure_forces) on cosine-spaced stations over the
    full chord, with pressure read on the surface (bl_offset = 0).

    Time samples are drawn from the fully-developed window [T_DEVELOPED, T_MAX].
    """
    x_np, z_u_np, z_l_np, dz_u_np, dz_l_np = surface_stations(n_x)

    x_t  = torch.tensor(x_np, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    z_up = torch.tensor(z_u_np + bl_offset, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    z_lo = torch.tensor(z_l_np - bl_offset, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    dz_u = torch.tensor(dz_u_np, dtype=torch.float32, device=DEVICE)
    dz_l = torch.tensor(dz_l_np, dtype=torch.float32, device=DEVICE)

    # DC=0 ⇒ burst_waveform returns 0 (clean no-actuator). F+ is then irrelevant
    # to the body force; sample randomly to avoid biasing the network at any
    # particular F+ value.
    F_rand = torch.empty(n_x, 1, device=DEVICE).uniform_(F_PLUS_MIN, F_PLUS_MAX)
    F_rand_norm = normalise_F(F_rand)
    DC_zero_norm = normalise_DC(torch.zeros(n_x, 1, device=DEVICE))
    aoa_rad = math.radians(aoa_deg)

    t_samples = torch.linspace(T_DEVELOPED, T_MAX, n_t, device=DEVICE)
    cd_p_acc = torch.zeros((), device=DEVICE)
    cl_err2_acc = torch.zeros((), device=DEVICE)
    for t_val in t_samples:
        t_tensor = torch.full((n_x, 1), float(t_val), device=DEVICE)
        _, _, p_u = model(x_t, z_up, t_tensor, F_rand_norm, DC_zero_norm)
        _, _, p_l = model(x_t, z_lo, t_tensor, F_rand_norm, DC_zero_norm)
        cd_p, cl_p = wind_axis_pressure_forces(
            2.0 * p_u.squeeze(-1), 2.0 * p_l.squeeze(-1), x_t.squeeze(-1),
            dz_u, dz_l, aoa_rad, torch.trapezoid,
        )
        cd_p_acc = cd_p_acc + cd_p
        cl_target = xflr5_CL * wagner_phi(2.0 * float(t_val))
        cl_err2_acc = cl_err2_acc + ((cl_p - cl_target) / xflr5_CL) ** 2
    cd_p_pinn = cd_p_acc / n_t

    # Relative squared errors — scale-invariant so the anchor has equal pull
    # at low-CDp cruise anchors and high-CDp post-stall anchors.
    return (((cd_p_pinn - xflr5_CDp) / xflr5_CDp) ** 2
            + W_CL * cl_err2_acc / n_t)


# ---------------------------------------------------------------------------
# Loss — one function for Adam (fresh points) and L-BFGS (cached points)
# ---------------------------------------------------------------------------
def _grad(y, wrt):
    return torch.autograd.grad(y, wrt, grad_outputs=torch.ones_like(y),
                               create_graph=True, retain_graph=True)[0]


def loss_from_points(
    model: UnsteadyPINN,
    pts: dict,
    Re_phys: float,
    aoa_deg: float,
    anchor: dict | None = None,
    w_pde: float = W_PDE,
    w_bc: float = W_BC,
    w_fs: float = W_FS,
    w_ic: float = W_IC,
    w_anchor: float = W_ANCHOR,
    w_data: float = W_DATA,
    opts: TrainOpts | None = None,
    stats: dict | None = None,
) -> torch.Tensor:
    """Total loss on a set of collocation points from sample_points().
    anchor = {"CDp": ..., "CL": ...} from xflr5_baseline (the XFLR5 term), or None.
    pts["data"] (CFD rows, if present) adds
        w_data * mean[(u - u_cfd)^2 + (w - w_cfd)^2 + (p - p_cfd)^2].
    opts.causal applies causal time weighting to the PDE term only; the
    causal weights are put in stats["causal_w"] if stats is given. stats
    also receives every (unweighted) loss term, detached, under "L_<name>"."""
    aoa_rad = math.radians(aoa_deg)

    # PDE interior
    x_i_d, z_i_d, t_i_d, F_n, DC_n, F_p, DC_p = pts["int"]
    x_i = x_i_d.detach().clone().requires_grad_(True)
    z_i = z_i_d.detach().clone().requires_grad_(True)
    t_i = t_i_d.detach().clone().requires_grad_(True)
    res_u, res_v, res_c = model.pde_residuals(
        x_i, z_i, t_i, F_n, DC_n, F_p, DC_p, Re_phys,
    )
    le_w = 1.0 + 5.0 * torch.exp(-((x_i - 0.05) ** 2) / (2 * 0.03 ** 2))
    if opts is not None and opts.causal:
        sq = le_w * (res_u ** 2 + res_v ** 2 + res_c ** 2)
        loss_pde, w_causal = causal_pde_loss(sq, t_i, opts.causal_chunks,
                                             opts.causal_eps)
        if stats is not None:
            stats["causal_w"] = w_causal
    else:
        loss_pde = (le_w * res_u ** 2).mean() + \
                   (le_w * res_v ** 2).mean() + \
                   (le_w * res_c ** 2).mean()

    # Wall BC: no-slip
    x_w, z_w, t_w, F_w, DC_w = pts["wall"]
    u_w, v_w, _ = model(x_w, z_w, t_w, F_w, DC_w)
    loss_bc = (u_w ** 2).mean() + (v_w ** 2).mean()

    # Far field (top, bottom, inflow): freestream + Wagner-ramped bound vortex
    bc = pts["bc"]
    u_f, v_f, p_f = model(bc["x_ff"], bc["z_ff"], bc["t_ff"], bc["F_ff"], bc["DC_ff"])
    loss_fs = ((u_f - bc["u_ff"]) ** 2).mean() + \
              ((v_f - bc["v_ff"]) ** 2).mean() + \
              ((p_f - bc["p_ff"]) ** 2).mean()

    # Outflow: zero streamwise gradient; far-field pressure outside the wake
    x_o = bc["x_out"].detach().clone().requires_grad_(True)
    u_o, v_o, p_o = model(x_o, bc["z_out"], bc["t_out"], bc["F_out"], bc["DC_out"])
    keep = bc["keep_p_out"]
    loss_out = (_grad(u_o, x_o) ** 2).mean() + (_grad(v_o, x_o) ** 2).mean() + \
               ((p_o[keep] - bc["p_out"][keep]) ** 2).mean()

    # Initial condition: flow at t=0 starts at freestream
    x_0, z_0, t_0, F_0, DC_0 = pts["ic"]
    u_0, v_0, _ = model(x_0, z_0, t_0, F_0, DC_0)
    loss_ic = ((u_0 - math.cos(aoa_rad)) ** 2).mean() + \
              ((v_0 - math.sin(aoa_rad)) ** 2).mean()

    total = (w_pde * loss_pde + w_bc * loss_bc + w_fs * (loss_fs + loss_out)
             + w_ic * loss_ic)
    terms = {"pde": loss_pde, "wall": loss_bc, "farfield": loss_fs,
             "outflow": loss_out, "ic": loss_ic}

    if anchor is not None:
        loss_anchor = compute_data_anchor_loss(
            model, Re_phys, aoa_deg, anchor["CDp"], anchor["CL"])
        total = total + w_anchor * loss_anchor
        terms["xflr5"] = loss_anchor

    if "data" in pts:
        d = pts["data"]
        u_d, w_d, p_d = model(d["x"], d["z"], d["t"], d["F_n"], d["DC_n"])
        loss_data = ((u_d - d["u"]) ** 2 + (w_d - d["w"]) ** 2
                     + (p_d - d["p"]) ** 2).mean()
        total = total + w_data * loss_data
        terms["data"] = loss_data

    if stats is not None:
        for k, v in terms.items():
            stats[f"L_{k}"] = v.detach()
    return total


def compute_loss(
    model: UnsteadyPINN,
    Re_phys: float,
    aoa_deg: float,
    n_colloc: int = 2048,
    anchor: dict | None = None,
    opts: TrainOpts | None = None,
    rad: RADSampler | None = None,
    stats: dict | None = None,
    cfd: CFDSupervision | None = None,
) -> torch.Tensor:
    """Loss on freshly sampled points (Adam)."""
    int_mult = opts.int_mult if opts is not None else 1
    pts = sample_points(n_colloc, aoa_deg, vortex_cl(anchor, cfd),
                        int_mult=int_mult, rad=rad, cfd=cfd)
    return loss_from_points(model, pts, Re_phys, aoa_deg, anchor,
                            opts=opts, stats=stats)


def vortex_cl(anchor: dict | None, cfd: CFDSupervision | None) -> float:
    """CL of the far-field vortex BC (unused when cfd.bc is set)."""
    if cfd is not None:
        return 0.0 if cfd.bc is not None else cfd.cl_ref_vortex
    return anchor["CL"] if anchor is not None else 0.0


# ---------------------------------------------------------------------------
# Training instrumentation: phase timing, peak memory, loss/lift log
# ---------------------------------------------------------------------------
def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class PhaseTimer:
    """Cumulative wall-clock seconds and peak GPU memory per phase.

    state = {"adam_s": .., "adam_peak_mem_mb": .., "lbfgs_s": .., ...}.
    snapshot() goes into every checkpoint; a resumed run passes the
    checkpoint's "timing" back in, so totals survive start-stop training.
    Time after the last checkpoint of an interrupted session is not counted
    (training also restarts from that checkpoint).
    """

    def __init__(self, state: dict | None = None):
        self.state = dict(state or {})
        self.phase = None

    def start(self, phase: str):
        _cuda_sync()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.phase = phase
        self._base = self.state.get(f"{phase}_s", 0.0)
        self._t0 = time.perf_counter()

    def elapsed(self) -> float:
        """Cumulative seconds of the current phase, previous sessions included."""
        _cuda_sync()
        return self._base + time.perf_counter() - self._t0

    def snapshot(self) -> dict:
        st = dict(self.state)
        if self.phase is not None:
            st[f"{self.phase}_s"] = self.elapsed()
            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_allocated() / 2**20
                key = f"{self.phase}_peak_mem_mb"
                st[key] = max(st.get(key, 0.0), peak)
        return st

    def stop(self):
        self.state = self.snapshot()
        self.phase = None


class LossLog:
    """Append-only CSV: phase, step, loss, best, baseline Cl_p / Cd_p
    (filled on lift-check rows), cumulative phase seconds."""

    FIELDS = ["phase", "step", "loss", "best_loss", "Cl_p", "Cd_p", "phase_s"]

    def __init__(self, path: str | None):
        self.path = path
        if path and not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(self.FIELDS)

    def row(self, phase, step, loss, best, cl_p=None, cd_p=None, phase_s=None):
        if not self.path:
            return
        fmt = lambda v: "" if v is None else f"{v:.6e}"
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([phase, step, fmt(loss), fmt(best),
                                    fmt(cl_p), fmt(cd_p),
                                    "" if phase_s is None else f"{phase_s:.1f}"])


class TermLog:
    """Append-only CSV of the individual (unweighted) loss terms:
    phase, step, loss, then L_pde, L_wall, L_farfield, L_outflow, L_ic,
    L_xflr5, L_data (blank when a term is absent)."""

    TERMS = ["L_pde", "L_wall", "L_farfield", "L_outflow", "L_ic", "L_xflr5", "L_data"]

    def __init__(self, path: str | None):
        self.path = path
        if path and not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(["phase", "step", "loss"] + self.TERMS)

    @classmethod
    def fmt(cls, stats: dict) -> str:
        return " ".join(f"{k[2:]} {float(stats[k]):.3e}" for k in cls.TERMS if k in stats)

    def row(self, phase, step, loss, stats: dict):
        if not self.path:
            return
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(
                [phase, step, f"{loss:.6e}"]
                + [f"{float(stats[k]):.6e}" if k in stats else "" for k in self.TERMS])


def baseline_lift_check(model, Re_phys, aoa_deg, anchor, label: str, warn: bool):
    """Baseline (DC=0) Cl_p and Cd_p, printed and returned; warns (does not
    stop) if Cl_p < LIFT_WARN_FRAC * CL_ref and `warn` is set.
    anchor = reference {"CL", "CDp"[, "src"]} (src defaults to XFLR5), or None."""
    br = time_averaged_drag_breakdown(model, Re_phys, aoa_deg, F_plus=1.0,
                                      DC=0.0, n_t=LIFT_CHECK_N_T)
    model.train()
    cl, cd = br["Cl_p"], br["Cd_p"]
    ref = (f"  ({anchor.get('src', 'XFLR5')} CL {anchor['CL']:.3f}, "
           f"CDp {anchor['CDp']:.5f})" if anchor is not None else "")
    print(f"    lift check {label}: baseline Cl_p = {cl:+.4f}, Cd_p = {cd:+.6f}{ref}")
    if warn and anchor is not None and cl < LIFT_WARN_FRAC * anchor["CL"]:
        print(f"    [WARN] baseline Cl_p {cl:.3f} < {LIFT_WARN_FRAC} x CL_ref "
              f"({LIFT_WARN_FRAC * anchor['CL']:.3f}) — field is not lifting")
    return cl, cd


# ---------------------------------------------------------------------------
# Training (Adam + L-BFGS)
# ---------------------------------------------------------------------------
def _save_ckpt(path, step, model, loss, phase, timer):
    torch.save({"epoch": step, "model_state": model.state_dict(),
                "loss": loss, "phase": phase, "timing": timer.snapshot(),
                "config": model.config}, path)


def train_adam(
    model: UnsteadyPINN,
    Re_phys: float,
    aoa_deg: float,
    n_epochs: int = 80_000,
    lr: float = 5e-4,
    warmup_epochs: int = 5000,
    n_colloc: int = 3072,
    log_every: int = 500,
    checkpoint_path: str = "unsteady_ckpt.pt",
    initial_best_loss: float = float("inf"),
    start_epoch: int = 1,
    anchor: dict | None = None,
    timer: PhaseTimer | None = None,
    log: LossLog | None = None,
    cfd: CFDSupervision | None = None,
    ref: dict | None = None,
    terms_path: str | None = None,
):
    """anchor: XFLR5 loss term (None with ANCHOR = "cfd"); cfd: CFD data / BC;
    ref: reference printed by the lift checks (default: anchor)."""
    timer = timer or PhaseTimer()
    log = log or LossLog(None)
    ref = ref if ref is not None else anchor
    tlog = TermLog(terms_path)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, n_epochs - warmup_epochs), eta_min=1e-6,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs],
    )

    # Fast-forward LR schedule when resuming mid-run
    for _ in range(start_epoch - 1):
        scheduler.step()

    print(f"\n[Adam] {n_epochs} epochs, lr_peak={lr}, n_colloc={n_colloc}")
    if start_epoch > 1:
        print(f"  Resuming at ep {start_epoch} (LR fast-forwarded)")
    if initial_best_loss < float("inf"):
        print(f"  Resuming with initial best_loss = {initial_best_loss:.4e}")
    model.train()
    timer.start("adam")
    history = []
    best_loss = initial_best_loss
    last_save_ep = 0
    for ep in range(start_epoch, n_epochs + 1):
        optimizer.zero_grad()
        stats: dict = {}
        loss = compute_loss(model, Re_phys, aoa_deg, n_colloc=n_colloc,
                            anchor=anchor, stats=stats, cfd=cfd)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        loss_val = loss.item()
        history.append(loss_val)
        if math.isnan(loss_val):
            print(f"  [NaN at ep {ep}] aborting Adam — last good ckpt preserved")
            break
        check = ep % LIFT_CHECK_EVERY == 0 or ep == n_epochs
        if ep % log_every == 0 or check or ep == start_epoch:
            print(f"  Adam ep {ep:6d} | Loss: {loss_val:.4e} | "
                  f"Best: {best_loss:.4e} | LR: {optimizer.param_groups[0]['lr']:.2e}"
                  f" | {tlog.fmt(stats)}", flush=True)
            tlog.row("adam", ep, loss_val, stats)
            cl = cd = None
            if check:
                cl, cd = baseline_lift_check(model, Re_phys, aoa_deg, ref,
                                    f"Adam ep {ep}", warn=ep >= LIFT_WARN_AFTER)
            log.row("adam", ep, loss_val, best_loss, cl, cd, timer.elapsed())
        # Save on improvement (after warmup)
        if ep > warmup_epochs and loss_val < best_loss:
            best_loss = loss_val
            _save_ckpt(checkpoint_path, ep, model, loss_val, "adam", timer)
            last_save_ep = ep
    timer.stop()
    print(f"  Adam done. Best loss: {best_loss:.4e} (saved at ep {last_save_ep}); "
          f"phase time {timer.state['adam_s']:.0f} s")
    return history


def train_lbfgs(
    model: UnsteadyPINN,
    Re_phys: float,
    aoa_deg: float,
    n_iters: int = 3000,
    n_colloc: int = 6144,
    resample_every: int = 250,
    log_every: int = 50,
    checkpoint_path: str = "unsteady_ckpt.pt",
    initial_best_loss: float = float("inf"),
    start_iter: int = 1,
    anchor: dict | None = None,
    timer: PhaseTimer | None = None,
    log: LossLog | None = None,
    warn_lift: bool = True,
    cfd: CFDSupervision | None = None,
    ref: dict | None = None,
    terms_path: str | None = None,
):
    timer = timer or PhaseTimer()
    log = log or LossLog(None)
    ref = ref if ref is not None else anchor
    tlog = TermLog(terms_path)
    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=20, max_eval=25,
        tolerance_grad=1e-9, tolerance_change=1e-12,
        history_size=50, line_search_fn="strong_wolfe",
    )
    CL_bc = vortex_cl(anchor, cfd)
    cached = {}
    stats: dict = {}

    def resample():
        cached["pts"] = sample_points(n_colloc, aoa_deg, CL_bc, cfd=cfd)

    resample()
    last = [0.0]

    def closure():
        # Same loss as Adam (loss_from_points) on cached points: L-BFGS expects
        # a deterministic closure.
        optimizer.zero_grad()
        loss = loss_from_points(model, cached["pts"], Re_phys, aoa_deg, anchor,
                                stats=stats)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        last[0] = loss.item()
        return loss

    print(f"\n[L-BFGS] {n_iters} iters, n_colloc={n_colloc}, resample every {resample_every}")
    if start_iter > 1:
        print(f"  Resuming at iter {start_iter}")
    if initial_best_loss < float("inf"):
        print(f"  Resuming with initial best_loss = {initial_best_loss:.4e} (won't overwrite better checkpoint)")
    model.train()
    timer.start("lbfgs")
    history = []
    best_loss = initial_best_loss
    last_save_it = 0
    # Skip the first few iters after each resample (post-resample spike)
    cooldown = 5
    last_resample_it = max(0, ((start_iter - 1) // resample_every) * resample_every)
    for it in range(start_iter, n_iters + 1):
        if it % resample_every == 0:
            resample()
            last_resample_it = it
        optimizer.step(closure)
        history.append(last[0])
        if math.isnan(last[0]):
            print(f"  [NaN at it {it}] aborting L-BFGS — last good ckpt preserved "
                  f"(best loss {best_loss:.4e})")
            break
        check = it % LIFT_CHECK_EVERY_LBFGS == 0 or it == n_iters
        if it % log_every == 0 or check:
            print(f"  L-BFGS it {it:5d} | Loss: {last[0]:.4e} | Best: {best_loss:.4e}"
                  f" | {tlog.fmt(stats)}", flush=True)
            tlog.row("lbfgs", it, last[0], stats)
            cl = cd = None
            if check:
                cl, cd = baseline_lift_check(model, Re_phys, aoa_deg, ref,
                                    f"L-BFGS it {it}", warn=warn_lift)
            log.row("lbfgs", it, last[0], best_loss, cl, cd, timer.elapsed())
        # Save best, but ignore post-resample cooldown to avoid spike artifacts
        if (it - last_resample_it) >= cooldown and last[0] < best_loss:
            best_loss = last[0]
            _save_ckpt(checkpoint_path, it, model, last[0], "lbfgs", timer)
            last_save_it = it
    timer.stop()
    print(f"  L-BFGS done. Best loss: {best_loss:.4e} (saved at iter {last_save_it}); "
          f"phase time {timer.state['lbfgs_s']:.0f} s")
    return history


# ---------------------------------------------------------------------------
# Inference: time-averaged drag at given (F+, DC)
# Matches XFLR5 decomposition: Cd = Cd_p (pressure) + Cd_f (friction)
# ---------------------------------------------------------------------------
def _aero_at_time(
    model: UnsteadyPINN,
    Re_phys: float,
    F_plus: float, DC: float, t_val: float,
    aoa_deg: float,
    n_x: int = N_SURF,
    bl_offset: float = 0.0,
    n_offset_friction: float = 1.0e-3,
) -> tuple[float, float, float]:
    """Single-time-instant (Cd_p, Cd_f, Cl_p), all in the wind axes.

    Pressure : direct p from the network on the surface (z_wall ± bl_offset,
               default 0). Cp = 2 * p since p is non-dimensionalised by ρU²
               and freestream p is pinned to 0 by BC. Valid in separated flow
               (Bernoulli is not). Integrated on cosine-spaced stations over
               the full chord and projected onto the freestream direction.
    Friction : linear approx ∂u_t/∂n ≈ u_t(probe) * norm / n_offset_friction
               (no-slip ⇒ u_t = 0 at wall). Cf = (2/Re) ∂u_t/∂n.
               Both surfaces use LE→TE tangent t = (1, dz/dx)/norm; force
               on airfoil is Cf (1, dz/dx) dx, resolved along the freestream.
    Cl_p     : pressure lift, for checking the field against the XFLR5 CL.
    """
    x_pts, z_up, z_lo, dz_u, dz_l = surface_stations(n_x)
    aoa_rad = math.radians(aoa_deg)
    norm_u = np.sqrt(1.0 + dz_u ** 2)
    norm_l = np.sqrt(1.0 + dz_l ** 2)

    x_t  = torch.tensor(x_pts, dtype=torch.float32).reshape(-1, 1).to(DEVICE)
    t_t  = torch.full((n_x, 1), float(t_val), device=DEVICE)
    F_t  = normalise_F(torch.full((n_x, 1), F_plus, device=DEVICE))
    DC_t = normalise_DC(torch.full((n_x, 1), DC, device=DEVICE))

    def query(z_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_t = torch.tensor(z_arr, dtype=torch.float32).reshape(-1, 1).to(DEVICE)
        with torch.no_grad():
            u, v, p = model(x_t, z_t, t_t, F_t, DC_t)
        return (u.cpu().numpy().flatten(),
                v.cpu().numpy().flatten(),
                p.cpu().numpy().flatten())

    # Pressure: direct p from network (gauge-fixed by freestream p=0 BC)
    # Cp = 2 * p_nondim (p non-dim by ρU², freestream p_nondim = 0).
    _, _, p_u = query(z_up + bl_offset)
    _, _, p_l = query(z_lo - bl_offset)
    Cp_u = 2.0 * p_u
    Cp_l = 2.0 * p_l
    Cd_p, Cl_p = wind_axis_pressure_forces(
        Cp_u, Cp_l, x_pts, dz_u, dz_l, aoa_rad, np.trapezoid)
    Cd_p, Cl_p = float(Cd_p), float(Cl_p)

    # Friction: tangential velocity at near-wall probe / wall-normal distance
    u_uf, v_uf, _ = query(z_up + n_offset_friction)
    u_lf, v_lf, _ = query(z_lo - n_offset_friction)
    ut_u = (u_uf + v_uf * dz_u) / norm_u
    ut_l = (u_lf + v_lf * dz_l) / norm_l
    Cf_u = (2.0 / Re_phys) * ut_u * norm_u / n_offset_friction
    Cf_l = (2.0 / Re_phys) * ut_l * norm_l / n_offset_friction
    c, s = math.cos(aoa_rad), math.sin(aoa_rad)
    Cd_f = float(np.trapezoid(Cf_u * (c + dz_u * s), x_pts)
                 + np.trapezoid(Cf_l * (c + dz_l * s), x_pts))

    return Cd_p, Cd_f, Cl_p


def averaging_times(F_plus: float, n_t: int) -> np.ndarray:
    """n_t times over the last full burst period, [max(T_MAX - 1/F+,
    T_DEVELOPED), T_MAX]: one period entirely inside the fully-developed band."""
    # For F+ ≥ F_PLUS_MIN this evaluates to (T_MAX - period) ≥ T_DEVELOPED,
    # so the window is exactly one period within fully-developed flow.
    # The max() is defensive against pathological F+ < F_PLUS_MIN.
    window_start = max(T_MAX - 1.0 / F_plus, T_DEVELOPED)
    if window_start >= T_MAX - 1e-3:
        # Degenerate window — F+ below the floor. Shouldn't happen given the
        # search range; defensive fallback samples just the developed band.
        window_start = T_DEVELOPED
    return np.linspace(window_start, T_MAX, n_t)


def time_averaged_surface_cp(
    model: UnsteadyPINN, F_plus: float, DC: float,
    n_x: int = N_SURF, n_t: int = 64, ts=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-averaged surface Cp = 2p on the cosine stations, read on the
    surface, over the same window as time_averaged_drag_breakdown, or over
    the times ts if given. Returns (x, Cp_upper, Cp_lower)."""
    model.eval()
    x, z_u, z_l, _, _ = surface_stations(n_x)
    col = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    x_t, zu_t, zl_t = col(x), col(z_u), col(z_l)
    F_t  = normalise_F(torch.full((n_x, 1), F_plus, device=DEVICE))
    DC_t = normalise_DC(torch.full((n_x, 1), DC, device=DEVICE))
    cp_u, cp_l = np.zeros(n_x), np.zeros(n_x)
    t_samples = averaging_times(F_plus, n_t) if ts is None else np.asarray(ts)
    with torch.no_grad():
        for t_val in t_samples:
            t_t = torch.full((n_x, 1), float(t_val), device=DEVICE)
            cp_u += 2.0 * model(x_t, zu_t, t_t, F_t, DC_t)[2].cpu().numpy().ravel()
            cp_l += 2.0 * model(x_t, zl_t, t_t, F_t, DC_t)[2].cpu().numpy().ravel()
    return x, cp_u / len(t_samples), cp_l / len(t_samples)


def write_cp_outputs(model, Re_phys, aoa_deg, F_plus, br0, bl, csv_path, png_path):
    """Baseline (DC=0) time-averaged Cp(x) on both surfaces -> CSV and plot
    (-Cp up), with Cl_p and Cd_p against the reference bl = {"CL", "CDp",
    "src"} (src defaults to XFLR5) in the legend. Averaged over the
    compare_cfd.py times (71 snapshots, t = 5.5 .. 9.0), like br0."""
    ts = inference_times()
    src = bl.get("src", "XFLR5")
    x, cp_u, cp_l = time_averaged_surface_cp(model, F_plus, 0.0, ts=ts)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_c", "z_upper", "Cp_upper", "z_lower", "Cp_lower"])
        for row in zip(x, sd7080_upper(x), cp_u, sd7080_lower(x), cp_l):
            w.writerow([f"{v:.6e}" for v in row])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, -cp_u, color="#1f6fb4", lw=1.6, label="upper surface")
    ax.plot(x, -cp_l, color="#d0711c", lw=1.6, label="lower surface")
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.plot([], [], " ", label=f"Cl_p = {br0['Cl_p']:.3f}  ({src} Cl_p = {bl['CL']:.3f})")
    ax.plot([], [], " ", label=f"Cd_p = {br0['Cd_p']:.5f}  ({src} Cd_p = {bl['CDp']:.5f})")
    ax.set_xlabel("x/c")
    ax.set_ylabel("-Cp")
    ax.set_title(f"Baseline (DC = 0) surface pressure, Re = {Re_phys/1e3:.0f}k, "
                 f"AoA = {aoa_deg:g}°, time-averaged over {len(ts)} times in "
                 f"[{ts[0]:g}, {ts[-1]:g}]", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def time_averaged_drag_breakdown(
    model: UnsteadyPINN,
    Re_phys: float, aoa_deg: float,
    F_plus: float, DC: float,
    n_x: int = N_SURF, n_t: int = 64,
    bl_offset: float = 0.0,
) -> dict:
    """Per-component (pressure / friction / total) time-averaged Cd over the
    last full burst cycle, plus pressure lift Cl_p. Window is
    [max(T_MAX - period, T_DEVELOPED), T_MAX] so that every F+ candidate
    averages over exactly one full period entirely within the fully-developed
    band [T_DEVELOPED, T_MAX] — fair across all candidates in Mode 4's grid
    search. aoa_deg sets the wind-axis projection of the surface forces.
    """
    model.eval()
    t_samples = averaging_times(F_plus, n_t)
    cd_p_t = np.zeros(n_t)
    cd_f_t = np.zeros(n_t)
    cl_p_t = np.zeros(n_t)
    for k, t_val in enumerate(t_samples):
        cd_p, cd_f, cl_p = _aero_at_time(
            model, Re_phys, F_plus, DC, t_val, aoa_deg,
            n_x=n_x, bl_offset=bl_offset,
        )
        cd_p_t[k] = cd_p
        cd_f_t[k] = cd_f
        cl_p_t[k] = cl_p
    Cd_p_avg = float(cd_p_t.mean())
    Cd_f_avg = float(cd_f_t.mean())
    return {
        "Cd_p":     Cd_p_avg,
        "Cd_f":     Cd_f_avg,
        "Cd_total": Cd_p_avg + Cd_f_avg,
        "Cl_p":     float(cl_p_t.mean()),
        "Cd_p_t":   cd_p_t,
        "Cd_f_t":   cd_f_t,
        "t":        t_samples,
    }


def time_averaged_drag(
    model: UnsteadyPINN,
    Re_phys: float, aoa_deg: float,
    F_plus: float, DC: float,
    n_x: int = N_SURF, n_t: int = 64,
    bl_offset: float = 0.0,
) -> float:
    """Total Cd (pressure + friction), time-averaged. See breakdown helper."""
    return time_averaged_drag_breakdown(
        model, Re_phys, aoa_deg, F_plus, DC,
        n_x=n_x, n_t=n_t, bl_offset=bl_offset,
    )["Cd_total"]


def xflr5_baseline(Re_phys: float, aoa_deg: float) -> dict:
    """Mode 1 (no-actuator) drag baseline from XFLR5 polar at this (Re, AoA).

    Returns dict with CL / CDp / CDf / CD interpolated to aoa_deg.
    AoAs outside the polar range clamp to the nearest edge (np.interp default).
    Looks up Re by rounding to the nearest 50k bucket on disk.
    """
    Re_k = int(round(Re_phys / 1e3 / 50.0)) * 50
    xflr_path = f"xflr5_baselines/SD7080_Re{Re_k}k.txt"
    data    = np.loadtxt(xflr_path, skiprows=1)
    alphas  = data[:, 0]
    CLs     = data[:, 1]
    CDs     = data[:, 2]
    CDps    = data[:, 3]
    CL_x    = float(np.interp(aoa_deg, alphas, CLs))
    CD_x    = float(np.interp(aoa_deg, alphas, CDs))
    CDp_x   = float(np.interp(aoa_deg, alphas, CDps))
    in_range = bool(alphas.min() <= aoa_deg <= alphas.max())
    return {
        "CL":  CL_x,
        "CD":  CD_x,
        "CDp": CDp_x,
        "CDf": CD_x - CDp_x,
        "in_range": in_range,   # False ⇒ extrapolated (clamped), treat as warning
        "source_file": xflr_path,
        "source_Re_k": Re_k,
    }


def predictive_burst_search(
    model: UnsteadyPINN, Re_phys: float, aoa_deg: float,
    n_F: int = 12, n_DC: int = 8,
) -> tuple[float, float, float]:
    """Grid-search over (F+, DC) for minimum time-averaged drag.

    The Mode-3 setpoint (F+=1.0, DC=0.05) is explicitly added to the grid
    so that Mode 4 ≥ Mode 3 is guaranteed by construction (not by luck).
    """
    F_grid  = np.linspace(F_PLUS_MIN, F_PLUS_MAX, n_F)
    DC_grid = np.linspace(DC_MIN, DC_MAX, n_DC)
    candidates = [(float(F), float(DC)) for F in F_grid for DC in DC_grid]
    # Pin the Mode-3 reference point so the search space contains it.
    if (1.0, 0.05) not in candidates:
        candidates.append((1.0, 0.05))

    best = (np.inf, None, None)
    for F, DC in candidates:
        cd = time_averaged_drag(model, Re_phys, aoa_deg, F, DC)
        if cd < best[0]:
            best = (cd, F, DC)
    return best


# ---------------------------------------------------------------------------
# Entry point — trains ONE anchor (Re, AoA) per invocation
# ---------------------------------------------------------------------------
# Edit these to train each anchor point in your matrix.
# Matrix: Re in {150k, 250k, 350k, 450k} x AoA in {0, 5, 10, 15} deg.
ANCHOR_RE  = 1.5e5
ANCHOR_AOA = 0.0    # degrees

# Output directory for per-anchor checkpoints + results files.
ANCHOR_DIR = "anchor points"
os.makedirs(ANCHOR_DIR, exist_ok=True)

# NS-DBD-tagged path — distinct from the old AC-DBD checkpoints so the
# trained weights of the wrong body-force model can't be silently loaded.
CHECKPOINT_PATH = os.path.join(
    ANCHOR_DIR,
    f"unsteady_nsdbd_Re{int(ANCHOR_RE/1e3)}k_AoA{int(ANCHOR_AOA):+d}_ckpt.pt",
)


def smoke_test():
    """Inference-only smoke test on the existing checkpoint.

    Compares burst Cd (pressure + friction) against XFLR5 Mode-1 baseline
    at the same Re, AoA. Run with:  py unsteady_pinn.py --smoke
    """
    print("=== Smoke test (inference only) ===")
    print(f"Anchor: Re = {ANCHOR_RE:.0f}, AoA = {ANCHOR_AOA}°")

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"No checkpoint at {CHECKPOINT_PATH} — train first.")
        return

    bf    = BurstBodyForce(anchor_Re=ANCHOR_RE)
    model = UnsteadyPINN(body_force=bf).to(DEVICE)
    ckpt  = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded ckpt: phase={ckpt.get('phase')}, "
          f"epoch={ckpt.get('epoch')}, loss={float(ckpt.get('loss')):.4e}")

    # 1) No-slip BC residual at the wall — friction estimate is only meaningful
    #    if u, v ≈ 0 at z_wall ± 1e-4 (else BL is undertrained near the wall).
    x_chk = np.linspace(0.1, 0.9, 32)
    z_up  = sd7080_upper(x_chk) + 1.0e-4
    z_lo  = sd7080_lower(x_chk) - 1.0e-4
    n2    = 2 * len(x_chk)
    x_t   = torch.tensor(np.concatenate([x_chk, x_chk]),
                         dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    z_t   = torch.tensor(np.concatenate([z_up, z_lo]),
                         dtype=torch.float32, device=DEVICE).reshape(-1, 1)
    # Mode-3 probe values (literature-optimum regime): F+ = 1.0, DC = 5%
    F_PROBE  = 1.0
    DC_PROBE = 0.05
    t_t   = torch.full((n2, 1), 1.5, device=DEVICE)
    F_t   = normalise_F(torch.full((n2, 1), F_PROBE, device=DEVICE))
    DC_t  = normalise_DC(torch.full((n2, 1), DC_PROBE, device=DEVICE))
    with torch.no_grad():
        u_w, v_w, _ = model(x_t, z_t, t_t, F_t, DC_t)
    u_max = float(u_w.abs().max())
    v_max = float(v_w.abs().max())
    print(f"\nNo-slip residual at wall ±1e-4 "
          f"(probe at F+={F_PROBE}, DC={DC_PROBE*100:.0f}%, t=1.5):")
    print(f"  max |u| = {u_max:.4f}   max |v| = {v_max:.4f}")
    if u_max > 0.1 or v_max > 0.1:
        print("  [WARN] wall BC poorly satisfied -- friction estimate unreliable")

    # 2) Burst Cd with the new pressure + friction formula
    br = time_averaged_drag_breakdown(
        model, ANCHOR_RE, ANCHOR_AOA, F_plus=F_PROBE, DC=DC_PROBE,
    )
    print(f"\nBurst (F+={F_PROBE}, DC={DC_PROBE*100:.0f}%) — PINN-Unsteady:")
    print(f"  Cd_p (pressure) = {br['Cd_p']:+.6f}")
    print(f"  Cd_f (friction) = {br['Cd_f']:+.6f}")
    print(f"  Cd_total        = {br['Cd_total']:+.6f}")

    # 3) XFLR5 Mode-1 baseline at this Re, AoA (no actuator, 2D, total+pressure)
    xflr_path = f"xflr5_baselines/SD7080_Re{int(ANCHOR_RE/1e3)}k.txt"
    data   = np.loadtxt(xflr_path, skiprows=1)
    alphas = data[:, 0]
    CDs    = data[:, 2]
    CDps   = data[:, 3]
    CD_x   = float(np.interp(ANCHOR_AOA, alphas, CDs))
    CDp_x  = float(np.interp(ANCHOR_AOA, alphas, CDps))
    CDf_x  = CD_x - CDp_x
    print(f"\nXFLR5 Mode-1 baseline (no actuator) at Re={int(ANCHOR_RE/1e3)}k, "
          f"AoA={ANCHOR_AOA}°:")
    print(f"  CDp = {CDp_x:.6f}")
    print(f"  CDf = {CDf_x:.6f}")
    print(f"  CD  = {CD_x:.6f}")

    delta = br["Cd_total"] - CD_x
    pct   = 100.0 * delta / CD_x
    print(f"\nVerdict: burst {br['Cd_total']:.4f}  vs  baseline {CD_x:.4f}  "
          f"(delta {delta:+.4f}, {pct:+.1f}%)")
    if br["Cd_total"] < CD_x:
        print("  [PASS] Burst Cd IS lower than XFLR5 baseline.")
    else:
        print("  [FAIL] Burst Cd is NOT lower than baseline.")


# ---------------------------------------------------------------------------
# Full anchor matrix — used by `--matrix` mode to run sequentially.
# Edit to reorder, subset, or extend. Order = training order.
# ---------------------------------------------------------------------------
ANCHOR_MATRIX: list[tuple[float, float]] = [
    # Data-anchored matrix — 4 Re × 2 AoA = 8 anchors, all exact XFOIL data
    # points. Re spans the HALE envelope.
    # AoA chosen as 5° (cruise, attached) and 8° (incipient separation,
    # pre-CL_max). 8° kept instead of 11° because XFOIL convergence near and
    # past CL_max is unreliable — the DA anchor target needs to be trustworthy.
    # 8° still has separation physics (pressure recovery struggling), just
    # without crossing into post-stall regime where XFOIL is flaky.
    (1.5e5, 5.0),    # cruise, Re=150k (highest non-dim authority)
    (1.5e5, 8.0),    # incipient separation, Re=150k
    (2.5e5, 5.0),    # cruise, Re=250k
    (2.5e5, 8.0),    # incipient separation, Re=250k
    (3.5e5, 5.0),    # cruise, Re=350k
    (3.5e5, 8.0),    # incipient separation, Re=350k
    (4.5e5, 5.0),    # cruise, Re=450k (lowest non-dim authority — Phase 2 edge)
    (4.5e5, 8.0),    # incipient separation, Re=450k
]


def anchor_stem(Re_phys: float, aoa_deg: float, prefix: str = CKPT_PREFIX) -> str:
    return f"{prefix}Re{int(Re_phys/1e3)}k_AoA{int(aoa_deg):+d}"


def load_model(Re_phys: float, aoa_deg: float, prefix: str = CKPT_PREFIX,
               anchor_dir: str = ANCHOR_DIR):
    """Load the trained anchor checkpoint {prefix}Re..k_AoA.._ckpt.pt.
    Returns (model, ckpt_path), or (None, None) if it does not exist.

    The network is rebuilt from the checkpoint's "config" (architecture,
    init, BL feature) and steady.GEOMETRY is SET to the geometry it was
    trained with — "linear" for checkpoints without a config (all runs
    before the pilot/upgrades ablation)."""
    ckpt_path = os.path.join(anchor_dir,
                             f"{anchor_stem(Re_phys, aoa_deg, prefix)}_ckpt.pt")
    if not os.path.exists(ckpt_path):
        return None, None
    ckpt  = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = model_from_config(ckpt.get("config"), Re_phys)
    model.load_state_dict(ckpt["model_state"])
    return model, ckpt_path


def model_from_config(cfg: dict | None, Re_phys: float) -> UnsteadyPINN:
    """UnsteadyPINN for a checkpoint config (None = pre-ablation checkpoint),
    with steady.GEOMETRY set to the config's geometry."""
    cfg = dict(cfg or {})
    steady.GEOMETRY = cfg.get("geometry", "linear")
    return UnsteadyPINN(
        body_force=BurstBodyForce(anchor_Re=Re_phys),
        n_hidden=cfg.get("n_hidden", 6), n_neurons=cfg.get("n_neurons", 160),
        siren_init=cfg.get("siren_init", False),
        omega0=cfg.get("omega0") or 30.0,
        bl_stretch=cfg.get("bl_stretch", False),
    ).to(DEVICE)


def cli_prefix(argv: list[str]) -> str:
    """--prefix PREFIX for the analysis scripts (default CKPT_PREFIX)."""
    return argv[argv.index("--prefix") + 1] if "--prefix" in argv else CKPT_PREFIX


def _median_latency_ms(fn, n_rep: int = 200, n_warm: int = 20) -> float:
    for _ in range(n_warm):
        fn()
    times = []
    for _ in range(n_rep):
        _cuda_sync()
        t0 = time.perf_counter()
        fn()
        _cuda_sync()
        times.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(times))


def inference_latency(model: UnsteadyPINN, Re_phys: float, aoa_deg: float) -> dict:
    """Forward-pass latency (median of 200 synchronized calls after warm-up)
    for a batch of 1 and of 16,384 points, plus one time_averaged_drag call
    (64 times x N_SURF stations, as Mode 3/4 evaluate it)."""
    model.eval()
    out = {}
    for n in (1, 16_384):
        x, z = sample_xz(n, aoa_deg)
        t, F, DC = _sample_params(n)
        args = (x.to(DEVICE), z.to(DEVICE), t.to(DEVICE),
                normalise_F(F).to(DEVICE), normalise_DC(DC).to(DEVICE))

        def fwd():
            with torch.no_grad():
                model(*args)
        out[f"latency_batch{n}_ms"] = _median_latency_ms(fwd)
    _cuda_sync()
    t0 = time.perf_counter()
    time_averaged_drag(model, Re_phys, aoa_deg, 1.0, 0.05)
    _cuda_sync()
    out["time_averaged_drag_call_s"] = time.perf_counter() - t0
    return out


def inference_times() -> np.ndarray:
    """The compare_cfd.py averaging times (t = 5.5, 5.55, ..., 9.0)."""
    import compare_cfd
    return compare_cfd.T_AVG


def inference_forces(model, Re_phys, aoa_deg, F_plus, DC) -> dict:
    """Cl_p, Cd_p, Cd_f, Cd_total with the compare_cfd.py definitions (wind
    axes, 256 cosine stations per side, mean over the 71 compare_cfd times),
    so the training printout and compare_cfd.py report the same numbers."""
    import compare_cfd
    r = compare_cfd.surface_forces(model, F_plus, DC, aoa_deg=aoa_deg, Re=Re_phys)
    return {"Cl_p": r["Cl_p"], "Cd_p": r["Cd_p"], "Cd_f": r["Cd_f"],
            "Cd_total": r["Cd_p+Cd_f"]}


def _pct(ref: float, val: float) -> float:
    return 100.0 * (ref - val) / ref if abs(ref) > 1e-10 else float("nan")


def _run_compare(model, Re_phys, aoa_deg, out_dir, prefix, phase: str):
    """compare_cfd.py on the in-memory model (end of Adam / end of L-BFGS),
    if this (Re, AoA) has CFD validation data. Writes <tag>_compare[_adam].json
    and .png, tag = the prefix up to its first "_" (cfd1_450k_a5_ -> cfd1).
    Never stops training on an error."""
    if (int(round(Re_phys)), float(aoa_deg)) not in CFD_CASES:
        return
    try:
        import compare_cfd
        tag = prefix.split("_")[0] or prefix
        name = f"{tag}_compare" + ("" if phase == "final" else f"_{phase}")
        compare_cfd.run(model, Re_phys, aoa_deg, os.path.join(out_dir, name),
                        label=f"{prefix} end of {phase}")
        model.train()
    except Exception as e:      # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[WARN] compare_cfd failed at end of {phase}: {e}")


def train_one_anchor(
    Re_phys: float, aoa_deg: float,
    prefix: str = CKPT_PREFIX,
    out_dir: str = ANCHOR_DIR,
    n_adam: int = 80_000,
    n_lbfgs: int = 3000,
) -> bool:
    """Train one (Re, AoA) anchor end-to-end: Adam, L-BFGS, Mode 3/4 inference,
    write results.txt, loss CSV and timing CSV. Resume-safe via checkpoint file
    (training time and peak memory resume from it too). Skips entirely if the
    results.txt already exists (anchor previously completed).

    Returns True on success (results.txt written), False on detected failure.
    """
    # Prefix keeps generations apart: "da_" (non-lifting, superseded) vs "da2_"
    stem = anchor_stem(Re_phys, aoa_deg, prefix)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path    = os.path.join(out_dir, f"{stem}_ckpt.pt")
    results_path = os.path.join(out_dir, f"{stem}_results.txt")
    loss_path    = os.path.join(out_dir, f"{stem}_loss.csv")
    terms_path   = os.path.join(out_dir, f"{stem}_terms.csv")
    timing_path  = os.path.join(out_dir, f"{stem}_timing.csv")
    cp_csv_path  = os.path.join(out_dir, f"{stem}_cp.csv")
    cp_png_path  = os.path.join(out_dir, f"{stem}_cp.png")

    if os.path.exists(results_path):
        print(f"[skip] {results_path} exists — anchor already done")
        return True

    # XFLR5 polar at this (Re, AoA). ANCHOR = "xflr5": CDp and CL anchor the
    # DC=0 state. ANCHOR = "cfd": printed comparisons only.
    try:
        bl = xflr5_baseline(Re_phys, aoa_deg)
        if not bl["in_range"]:
            print(f"[WARN] AoA={aoa_deg}° is outside XFLR5 polar range — "
                  f"using clamped baseline (CDp={bl['CDp']:.5f}, CL={bl['CL']:.3f})")
    except Exception as e:
        print(f"[FAIL] could not look up XFLR5 baseline: {e}")
        return False
    anchor, cfd, ref = make_supervision(Re_phys, aoa_deg)

    print(f"\n{'=' * 70}")
    print(f"[ANCHOR] Re = {Re_phys:.0f},  AoA = {aoa_deg}°,  geometry {steady.GEOMETRY}")
    print(f"  ckpt          : {ckpt_path}")
    print(f"  results       : {results_path}")
    print(f"  ANCHOR        : {ANCHOR}   BC_SOURCE: {BC_SOURCE}")
    if anchor is not None:
        print(f"  XFLR5 anchor  : CDp = {bl['CDp']:.5f}, CL = {bl['CL']:.4f}  (DC=0 target)")
    else:
        print(f"  XFLR5 (print only): CDp = {bl['CDp']:.5f}, CL = {bl['CL']:.4f}")
    if cfd is not None and cfd.fields is not None:
        f = cfd.fields
        print(f"  CFD data      : {f.path}\n"
              f"                  {f.n_cells} cells x {f.n_times} times "
              f"({f.n_dropped} of {f.n_total} cells dropped: inside the PINN aerofoil); "
              f"N_DATA {cfd.n_data}/epoch, W_DATA = {W_DATA}")
    if cfd is not None and cfd.bc is not None:
        print(f"  CFD boundary  : {cfd.bc.path}")
    if ref is not None:
        print(f"  reference     : {ref.get('src')} Cl_p {ref['CL']:.4f}, Cd_p {ref['CDp']:.5f}")
    print(f"  loss weights  : pde {W_PDE}, wall {W_BC}, far field/outflow {W_FS}, "
          f"IC {W_IC}, data {W_DATA}, XFLR5 {W_ANCHOR if anchor else 'off'}")
    print(f"  domain        : x [{X_MIN}, {X_MAX}], z [{Z_MIN}, {Z_MAX}]")
    print(f"{'=' * 70}")

    bf    = BurstBodyForce(anchor_Re=Re_phys)
    model = UnsteadyPINN(body_force=bf).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Params: {n_params:,}  config {model.config}")
    print(f"Air (ISA 20 km): rho = {RHO_AIR} kg/m^3, nu = {NU_AIR:.4e} m^2/s; "
          f"U_inf = {Re_phys * NU_AIR / CHORD_M:.2f} m/s")
    print(f"Body force: {AMP_MAX_NS} mN/m peak per actuator -> A_nd = {bf.A_nd:.3f}")
    print(f"Parametric: F+ in [{F_PLUS_MIN}, {F_PLUS_MAX}], "
          f"DC in [{DC_MIN}, {DC_MAX}]")
    print(f"Time domain: t in [{T_MIN}, {T_MAX}]")

    # Resume if checkpoint exists
    start_phase = "adam"
    resume_best_loss = float("inf")
    resume_iter = 1
    timer = PhaseTimer()
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_phase = "lbfgs" if ckpt.get("phase") == "lbfgs" else "adam_resume"
        resume_best_loss = float(ckpt["loss"])
        resume_iter = int(ckpt.get("epoch", 0)) + 1
        timer = PhaseTimer(ckpt.get("timing"))
        print(f"Resumed from ckpt (phase: {ckpt.get('phase')}, "
              f"epoch: {ckpt['epoch']}, loss: {resume_best_loss:.4e}, "
              f"timing so far: {timer.state})")
    log = LossLog(loss_path)

    if start_phase != "lbfgs":
        adam_start = resume_iter if start_phase == "adam_resume" else 1
        train_adam(model, Re_phys, aoa_deg,
                   n_epochs=n_adam,
                   checkpoint_path=ckpt_path,
                   initial_best_loss=resume_best_loss,
                   start_epoch=adam_start,
                   anchor=anchor, timer=timer, log=log,
                   cfd=cfd, ref=ref, terms_path=terms_path)
        # Reload best Adam checkpoint so L-BFGS polishes the BEST Adam state,
        # not the LAST in-memory state. Without this, late-Adam drift means
        # L-BFGS starts from a worse-than-best model and its first qualifying
        # save overwrites the better Adam checkpoint on disk. (The in-memory
        # timer is kept: it holds the full Adam time.)
        if os.path.exists(ckpt_path):
            adam_best_ckpt = torch.load(ckpt_path, map_location=DEVICE,
                                         weights_only=False)
            model.load_state_dict(adam_best_ckpt["model_state"])
            adam_best_loss = float(adam_best_ckpt.get("loss", float("nan")))
            print(f"  Reloaded best-Adam ckpt (loss {adam_best_loss:.4e}) "
                  f"into model for L-BFGS phase.")
            _run_compare(model, Re_phys, aoa_deg, out_dir, prefix, "adam")
        # Loss values may not be directly comparable across phases (fresh
        # sampling in Adam vs cached sampling in L-BFGS), so reset best_loss
        # to inf; cooldown handles initial volatility on the L-BFGS side.
        resume_best_loss = float("inf")
        resume_iter = 1

    lbfgs_start = resume_iter if start_phase == "lbfgs" else 1
    train_lbfgs(model, Re_phys, aoa_deg,
                n_iters=n_lbfgs,
                checkpoint_path=ckpt_path,
                initial_best_loss=resume_best_loss,
                start_iter=lbfgs_start,
                anchor=anchor, timer=timer, log=log,
                warn_lift=n_adam >= LIFT_WARN_AFTER,
                cfd=cfd, ref=ref, terms_path=terms_path)

    # NaN / failure check on the saved best loss
    if not os.path.exists(ckpt_path):
        print(f"[FAIL] No checkpoint saved at {ckpt_path}")
        return False
    final_ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    final_loss = float(final_ckpt.get("loss", float("nan")))
    if math.isnan(final_loss):
        print(f"[FAIL] Final saved loss = NaN — training failed")
        return False
    model.load_state_dict(final_ckpt["model_state"])
    _run_compare(model, Re_phys, aoa_deg, out_dir, prefix, "final")

    # ----- Inference: baseline, Mode 3, Mode 4, latency -----
    timer.start("inference")
    # Reference for the printout: the data the run is anchored to (CFD with
    # ANCHOR = "cfd"); XFLR5 only when it is the anchor or nothing else exists.
    pref = dict(bl, src="XFLR5") if anchor is not None or ref is None else ref
    anchor_txt = ("XFLR5 drag/lift anchor" if anchor is not None
                  else f"{ANCHOR.upper()} data anchor")
    print(f"\n=== Inference (NS-DBD, {anchor_txt}; surface forces as compare_cfd.py: "
          f"71 times t = 5.5..9.0, wind axes) ===")
    # Mode 3 set at F+=1 (literature-optimum regime), DC=5% (mid-range).
    F_RANDOM, DC_RANDOM = 1.0, 0.05
    br0 = inference_forces(model, Re_phys, aoa_deg, F_RANDOM, 0.0)
    print(f"Baseline (DC=0, F+={F_RANDOM})        : Cd_p={br0['Cd_p']:+.6f}  "
          f"Cd_f={br0['Cd_f']:+.6f}  Cl_p={br0['Cl_p']:+.4f}  "
          f"({pref['src']} Cd_p={pref['CDp']:.5f}, Cl_p={pref['CL']:.4f})")
    write_cp_outputs(model, Re_phys, aoa_deg, F_RANDOM, br0, pref, cp_csv_path, cp_png_path)
    print(f"Baseline Cp(x) -> {cp_csv_path}, {cp_png_path}")

    br3 = inference_forces(model, Re_phys, aoa_deg, F_RANDOM, DC_RANDOM)
    print(f"Mode 3 random burst    (F+={F_RANDOM}, DC={DC_RANDOM*100:.0f}%) : "
          f"Cd_p={br3['Cd_p']:+.6f}  Cd_f={br3['Cd_f']:+.6f}  "
          f"Cd={br3['Cd_total']:+.6f}  Cl_p={br3['Cl_p']:+.4f}")

    _cuda_sync()
    t_search = time.perf_counter()
    _, F_opt, DC_opt = predictive_burst_search(model, Re_phys, aoa_deg)
    _cuda_sync()
    search_s = time.perf_counter() - t_search
    br4 = inference_forces(model, Re_phys, aoa_deg, F_opt, DC_opt)
    print(f"Mode 4 predictive burst (F+={F_opt:.2f}, DC={DC_opt*100:.1f}%) : "
          f"Cd_p={br4['Cd_p']:+.6f}  Cd_f={br4['Cd_f']:+.6f}  "
          f"Cd={br4['Cd_total']:+.6f}  Cl_p={br4['Cl_p']:+.4f}")
    # Mode 4's own no-actuator reference: same F+ input and averaging window
    br0_4 = (br0 if abs(F_opt - F_RANDOM) < 1e-9 else
             inference_forces(model, Re_phys, aoa_deg, F_opt, 0.0))

    improvement = _pct(br3["Cd_total"], br4["Cd_total"])
    own3 = _pct(br0["Cd_p"], br3["Cd_p"])
    own4 = _pct(br0_4["Cd_p"], br4["Cd_p"])
    x3 = _pct(bl["CDp"], br3["Cd_p"])
    x4 = _pct(bl["CDp"], br4["Cd_p"])
    r3 = _pct(pref["CDp"], br3["Cd_p"])
    r4 = _pct(pref["CDp"], br4["Cd_p"])
    print(f"Predictive vs random improvement (Cd total): {improvement:.2f}%")
    print(f"Cd_p reduction vs network's own DC=0: Mode 3 = {own3:+.2f}%, Mode 4 = {own4:+.2f}%")
    if pref["src"] != "XFLR5":
        print(f"Cd_p reduction vs {pref['src']} baseline Cd_p : Mode 3 = {r3:+.2f}%, "
              f"Mode 4 = {r4:+.2f}%")
    print(f"(comparison only) Cd_p reduction vs XFLR5 CDp: Mode 3 = {x3:+.2f}%, "
          f"Mode 4 = {x4:+.2f}%")

    lat = inference_latency(model, Re_phys, aoa_deg)
    timer.stop()
    tm = timer.state
    timing = {
        "adam_s":                    tm.get("adam_s", float("nan")),
        "lbfgs_s":                   tm.get("lbfgs_s", float("nan")),
        "inference_s":               tm.get("inference_s", float("nan")),
        "adam_peak_mem_mb":          tm.get("adam_peak_mem_mb", float("nan")),
        "lbfgs_peak_mem_mb":         tm.get("lbfgs_peak_mem_mb", float("nan")),
        "inference_peak_mem_mb":     tm.get("inference_peak_mem_mb", float("nan")),
        "latency_batch1_ms":         lat["latency_batch1_ms"],
        "latency_batch16384_ms":     lat["latency_batch16384_ms"],
        "time_averaged_drag_call_s": lat["time_averaged_drag_call_s"],
        "predictive_burst_search_s": search_s,
    }
    for k, v in timing.items():
        print(f"  {k:28s} {v:.4g}")

    with open(results_path, "w") as f:
        f.write(f"anchor_Re: {Re_phys}\n")
        f.write(f"anchor_AoA: {aoa_deg}\n")
        f.write(f"body_force: NS-DBD (AMP_MAX_NS={AMP_MAX_NS} mN/m, "
                f"sharpness=0.005)\n")
        f.write(f"air: ISA 20 km (rho={RHO_AIR} kg/m^3, nu={NU_AIR:.5e} m^2/s, "
                f"U_inf={Re_phys * NU_AIR / CHORD_M:.3f} m/s)\n")
        f.write(f"A_nd: {bf.A_nd:.4f}\n")
        f.write(f"F_plus_range: [{F_PLUS_MIN}, {F_PLUS_MAX}]\n")
        f.write(f"DC_range: [{DC_MIN}, {DC_MAX}]\n")
        f.write(f"domain: x [{X_MIN}, {X_MAX}], z [{Z_MIN}, {Z_MAX}]\n")
        f.write(f"final_loss: {final_loss:.6e}\n")
        f.write("# All Cd_p / Cl_p are wind-axis pressure forces, time-averaged "
                "over the 71 compare_cfd.py times t = 5.5..9.0 (Mode 4's search "
                "objective still uses one burst period)\n")
        f.write(f"reference_src: {pref['src']}\n")
        f.write(f"CL_ref: {pref['CL']:.6f}\n")
        f.write(f"CDp_ref: {pref['CDp']:.8f}\n")
        f.write("\n# Baseline (network, DC=0)\n")
        f.write(f"baseline_F_plus: {F_RANDOM}\n")
        f.write(f"baseline_Cd_p: {br0['Cd_p']:.8f}\n")
        f.write(f"baseline_Cd_f: {br0['Cd_f']:.8f}\n")
        f.write(f"baseline_Cl_p: {br0['Cl_p']:.6f}\n")
        f.write(f"baseline_Cl_p_over_CL_ref: {br0['Cl_p'] / pref['CL']:.4f}\n")
        f.write(f"baseline_Cd_p_over_CDp_ref: {br0['Cd_p'] / pref['CDp']:.4f}\n")
        f.write("\n# Mode 3 (random burst)\n")
        f.write(f"mode3_F_plus: {F_RANDOM}\n")
        f.write(f"mode3_DC: {DC_RANDOM}\n")
        f.write(f"mode3_Cd_p: {br3['Cd_p']:.8f}\n")
        f.write(f"mode3_Cd_f: {br3['Cd_f']:.8f}\n")
        f.write(f"mode3_Cd_total: {br3['Cd_total']:.8f}\n")
        f.write(f"mode3_Cl_p: {br3['Cl_p']:.6f}\n")
        f.write("\n# Mode 4 (predictive burst)\n")
        f.write(f"mode4_F_plus_opt: {F_opt:.4f}\n")
        f.write(f"mode4_DC_opt: {DC_opt:.4f}\n")
        f.write(f"mode4_Cd_p: {br4['Cd_p']:.8f}\n")
        f.write(f"mode4_Cd_f: {br4['Cd_f']:.8f}\n")
        f.write(f"mode4_Cd_total: {br4['Cd_total']:.8f}\n")
        f.write(f"mode4_Cl_p: {br4['Cl_p']:.6f}\n")
        f.write(f"mode4_baseline_Cd_p_same_F: {br0_4['Cd_p']:.8f}\n")
        f.write(f"mode4_vs_mode3_improvement_pct: {improvement:.4f}\n")
        f.write("\n# Pressure-drag reduction vs the network's OWN DC=0 Cd_p "
                "(same F+ input and averaging window)\n")
        f.write(f"mode3_vs_own_baseline_pct_Cd_p: {own3:.4f}\n")
        f.write(f"mode4_vs_own_baseline_pct_Cd_p: {own4:.4f}\n")
        if pref["src"] != "XFLR5":
            f.write(f"\n# Pressure-drag reduction vs the {pref['src']} baseline Cd_p\n")
            f.write(f"mode3_vs_ref_pct_Cd_p: {r3:.4f}\n")
            f.write(f"mode4_vs_ref_pct_Cd_p: {r4:.4f}\n")
        f.write("\n# Mode 1 (XFLR5, no actuator; comparison only unless ANCHOR = xflr5)\n")
        f.write(f"mode1_source: {bl['source_file']}\n")
        f.write(f"mode1_in_range: {bl['in_range']}\n")
        f.write(f"mode1_CL: {bl['CL']:.6f}\n")
        f.write(f"mode1_CDp: {bl['CDp']:.8f}\n")
        f.write(f"mode1_CDf: {bl['CDf']:.8f}\n")
        f.write(f"mode1_CD:  {bl['CD']:.8f}\n")
        f.write("\n# Pressure-drag reduction vs XFLR5 CDp (network burst Cd_p "
                "against the XFLR5 number; mixes two models)\n")
        f.write(f"mode3_vs_xflr5_pct_Cd_p: {x3:.4f}\n")
        f.write(f"mode4_vs_xflr5_pct_Cd_p: {x4:.4f}\n")
        f.write("\n# Timing (cumulative across resumed sessions; "
                "latency = median of 200 synchronized calls)\n")
        for k, v in timing.items():
            f.write(f"{k}: {v:.6g}\n")
    with open(timing_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in timing.items():
            w.writerow([k, f"{v:.6g}"])
    print(f"Results saved -> {results_path}")
    print(f"Timing saved  -> {timing_path}")
    return True


def _cli_anchor(argv: list[str]) -> tuple[float, float] | None:
    """--anchor RE AOA  (e.g. --anchor 450000 5)"""
    if "--anchor" not in argv:
        return None
    i = argv.index("--anchor")
    return float(argv[i + 1]), float(argv[i + 2])


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        smoke_test()
        sys.exit(0)

    if "--matrix" in sys.argv:
        print(f"Training matrix of {len(ANCHOR_MATRIX)} anchors")
        summary: list[tuple[float, float, bool]] = []
        for i, (Re, AoA) in enumerate(ANCHOR_MATRIX):
            print(f"\n>>> [{i+1}/{len(ANCHOR_MATRIX)}] Anchor "
                  f"Re={Re:.0f}, AoA={AoA}°")
            ok = train_one_anchor(Re, AoA)
            summary.append((Re, AoA, ok))
            if not ok:
                print(f"[WARN] Anchor {i+1} failed — continuing to next")
        print("\n" + "=" * 70)
        print("=== MATRIX SUMMARY ===")
        print("=" * 70)
        for Re, AoA, ok in summary:
            status = "OK" if ok else "FAIL/SKIP"
            print(f"  Re={Re:>7.0f}, AoA={AoA:>5.1f}°  :  {status}")
        sys.exit(0)

    # Single anchor: --anchor RE AOA, else module-level ANCHOR_RE / ANCHOR_AOA
    # [--prefix PREFIX] [--dir OUT_DIR]
    Re, AoA = _cli_anchor(sys.argv) or (ANCHOR_RE, ANCHOR_AOA)
    out = sys.argv[sys.argv.index("--dir") + 1] if "--dir" in sys.argv else ANCHOR_DIR
    train_one_anchor(Re, AoA, prefix=cli_prefix(sys.argv), out_dir=out)
