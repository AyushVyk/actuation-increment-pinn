"""
2D Steady-State Navier-Stokes PINN for HALE-class UAV (SD7080 airfoil)
with 8 distributed AC-DBD plasma actuators (Gaussian body force, asymmetric).

Steady-state incompressible N-S (non-dim, normalised by rho*U^2 and chord):
  Momentum (x): u*du/dx + v*du/dz = -dp/dx + (1/Re)*(d2u/dx2 + d2u/dz2) + fx
  Momentum (z): u*dv/dx + v*dv/dz = -dp/dz + (1/Re)*(d2v/dx2 + d2v/dz2) + fz
  Continuity:   du/dx + dv/dz = 0

Body force: asymmetric Gaussian above each electrode edge.
  amp_phys is the integrated thrust per unit span [mN/m] — the standard
  experimental metric for DBD actuators (AC-DBD: 10-100 mN/m).
  Internally: F_peak [N/m^3] = (amp_phys * 1e-3) / A_eff where A_eff is
  the (x,z) footprint area of the unit-peak Gaussian.

Input:  [x, z, Re, AoA, amp]  (5 features — amplitude is parametric)
Output: [u, v, p]

Actuator positions: x = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
Airfoil: SD7080 (9.2% thickness, cambered)
"""

import os
import torch
import torch.nn as nn
import numpy as np
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ---------------------------------------------------------------------------
# SD7080 airfoil geometry (UIUC coordinates, chord-normalised)
# ---------------------------------------------------------------------------

# Upper surface: TE ->LE (x decreasing)
_SD7080_UPPER_X = np.array([
    1.00000, 0.99671, 0.98701, 0.97133, 0.95018, 0.92413, 0.89372,
    0.85943, 0.82169, 0.78084, 0.73720, 0.69117, 0.64326, 0.59402,
    0.54399, 0.49371, 0.44370, 0.39448, 0.34656, 0.30040, 0.25644,
    0.21509, 0.17670, 0.14157, 0.10996, 0.08210, 0.05814, 0.03821,
    0.02237, 0.01068, 0.00322, 0.00003,
])
_SD7080_UPPER_Z = np.array([
    0.00000, 0.00037, 0.00162, 0.00395, 0.00743, 0.01195, 0.01728,
    0.02313, 0.02919, 0.03519, 0.04097, 0.04647, 0.05163, 0.05635,
    0.06052, 0.06404, 0.06680, 0.06871, 0.06969, 0.06966, 0.06858,
    0.06641, 0.06312, 0.05875, 0.05334, 0.04699, 0.03983, 0.03203,
    0.02383, 0.01558, 0.00763, 0.00061,
])

# Lower surface: LE ->TE (x increasing)
_SD7080_LOWER_X = np.array([
    0.00003, 0.00216, 0.01016, 0.02347, 0.04198, 0.06549, 0.09383,
    0.12676, 0.16397, 0.20508, 0.24962, 0.29710, 0.34700, 0.39877,
    0.45183, 0.50559, 0.55945, 0.61281, 0.66505, 0.71557, 0.76376,
    0.80900, 0.85068, 0.88820, 0.92104, 0.94871, 0.97079, 0.98689,
    0.99671, 1.00001,
])
_SD7080_LOWER_Z = np.array([
    0.00061, -0.00492, -0.00948, -0.01354, -0.01694, -0.01962, -0.02156,
    -0.02279, -0.02337, -0.02338, -0.02289, -0.02194, -0.02059, -0.01891,
    -0.01696, -0.01480, -0.01250, -0.01015, -0.00783, -0.00564, -0.00366,
    -0.00201, -0.00072, 0.00017, 0.00069, 0.00087, 0.00076, 0.00047,
    0.00015, -0.00000,
])

# Sort both surfaces by x for interpolation
_upper_sort = np.argsort(_SD7080_UPPER_X)
SD7080_UPPER_X = _SD7080_UPPER_X[_upper_sort]
SD7080_UPPER_Z = _SD7080_UPPER_Z[_upper_sort]

_lower_sort = np.argsort(_SD7080_LOWER_X)
SD7080_LOWER_X = _SD7080_LOWER_X[_lower_sort]
SD7080_LOWER_Z = _SD7080_LOWER_Z[_lower_sort]


# Surface representation. "linear": straight segments between the 62 UIUC
# points (all runs before the pilot/upgrades ablation; leaves an 18.7 deg kink
# at x/c = 0.003, on the suction peak). "smooth": a parametric cubic spline
# through the same points (scipy splprep, s = 0, k = 3) on the contour
# upper TE -> LE -> lower TE, evaluated densely and then interpolated
# linearly in x like the linear version. Read at call time, so setting
# GEOMETRY switches every caller (sampling, surface stations, actuators,
# wall distance).
GEOMETRY = "smooth"
N_DENSE_SIDE = 400        # cosine-clustered points per side (plus the UIUC knots)


def _build_smooth_geometry(n_side: int = N_DENSE_SIDE):
    """Dense smooth surface. The split between the two sides is the spline's
    own leading edge (minimum x), which lies a hair past the UIUC LE point,
    so x is strictly increasing on each side. Each side's parameter set is
    a cosine-clustered grid (dense at LE and TE) merged with the knots of
    the UIUC points on that side, so np.interp returns those points exactly.
    Returns dict with x_u, z_u, x_l, z_l (x increasing), the closed-contour
    arrays cx, cz (upper TE -> LE -> lower TE) and the spline (tck, u)."""
    from scipy.interpolate import splprep, splev
    from scipy.optimize import minimize_scalar

    cx = np.concatenate([_SD7080_UPPER_X, _SD7080_LOWER_X[1:]])   # LE listed once
    cz = np.concatenate([_SD7080_UPPER_Z, _SD7080_LOWER_Z[1:]])
    tck, u = splprep([cx, cz], s=0, k=3)
    i_le = len(_SD7080_UPPER_X) - 1
    res = minimize_scalar(lambda p: float(splev(p, tck)[0]),
                          bounds=(u[i_le - 1], u[i_le + 1]), method="bounded",
                          options={"xatol": 1e-14})
    u_le = float(res.x)
    s = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n_side)))
    p_up = np.unique(np.concatenate([u_le * s, u[u < u_le]]))
    p_lo = np.unique(np.concatenate([u_le + (1.0 - u_le) * s, u[u > u_le]]))
    xu, zu = (np.asarray(a) for a in splev(p_up, tck))
    xl, zl = (np.asarray(a) for a in splev(p_lo, tck))
    xu, zu = xu[::-1], zu[::-1]                       # LE -> TE
    assert np.all(np.diff(xu) > 0) and np.all(np.diff(xl) > 0), "side not monotone in x"
    return {"x_u": xu, "z_u": zu, "x_l": xl, "z_l": zl,
            "cx": np.concatenate([xu[::-1], xl[1:]]),
            "cz": np.concatenate([zu[::-1], zl[1:]]),
            "tck": tck, "u": u, "u_le": u_le}


SMOOTH = _build_smooth_geometry()


def sd7080_upper(x: np.ndarray) -> np.ndarray:
    """Upper surface z(x) for the SD7080 (GEOMETRY selects smooth / linear)."""
    if GEOMETRY == "smooth":
        return np.interp(x, SMOOTH["x_u"], SMOOTH["z_u"])
    return np.interp(x, SD7080_UPPER_X, SD7080_UPPER_Z)


def sd7080_lower(x: np.ndarray) -> np.ndarray:
    """Lower surface z(x) for the SD7080 (GEOMETRY selects smooth / linear)."""
    if GEOMETRY == "smooth":
        return np.interp(x, SMOOTH["x_l"], SMOOTH["z_l"])
    return np.interp(x, SD7080_LOWER_X, SD7080_LOWER_Z)


def airfoil_polyline() -> tuple[np.ndarray, np.ndarray]:
    """Closed contour (upper TE -> LE -> lower TE -> back to upper TE) of the
    surface the code actually uses: sd7080_upper / lower are linear in x
    between these vertices, so this polyline IS the surface."""
    if GEOMETRY == "smooth":
        cx, cz = SMOOTH["cx"], SMOOTH["cz"]
    else:
        cx = np.concatenate([_SD7080_UPPER_X, _SD7080_LOWER_X[1:]])
        cz = np.concatenate([_SD7080_UPPER_Z, _SD7080_LOWER_Z[1:]])
    return np.append(cx, cx[0]), np.append(cz, cz[0])


def sd7080_camber(x: np.ndarray) -> np.ndarray:
    """Mean camber line z(x)."""
    return 0.5 * (sd7080_upper(x) + sd7080_lower(x))


def sd7080_thickness(x: np.ndarray) -> np.ndarray:
    """Half-thickness t(x) = (upper - lower) / 2."""
    return 0.5 * (sd7080_upper(x) - sd7080_lower(x))


def is_inside_airfoil(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Return boolean mask: True where (x,z) is inside the SD7080."""
    return (z < sd7080_upper(x)) & (z > sd7080_lower(x))


# ---------------------------------------------------------------------------
# Surface integration: pressure resolved along the freestream
# (shared with unsteady_pinn.py)
# ---------------------------------------------------------------------------
# Cosine-spaced stations over the full chord. Tested against an inviscid
# vortex-panel solution on the SD7080 (true pressure drag ~0): 64 stations
# leave errors of -0.013 (5 deg) / -0.040 (8 deg); 256 converge to < 0.002
# on the linear geometry. The smooth geometry has a round nose (slope ~
# x^-1/2) and needs more: 256 stations give Cd_p errors of -0.0010 (5 deg)
# / -0.0029 (8 deg), 512 give -0.0004 / -0.0004 (converged; 1024 the same).
N_SURF = 512


def surface_stations(n_x: int = N_SURF):
    """Chord stations x in [0, 1], clustered at both ends by cosine spacing,
    with surface ordinates and slopes.

    The full chord matters: the leading-edge suction peak acts on the steep
    nose, and truncating it (e.g. x >= 0.005) drops the suction force and
    adds +0.012 (5 deg) to +0.053 (8 deg) of spurious pressure drag.
    """
    beta = np.linspace(0.0, math.pi, n_x)
    x = 0.5 * (1.0 - np.cos(beta))
    z_u, z_l = sd7080_upper(x), sd7080_lower(x)
    return x, z_u, z_l, np.gradient(z_u, x), np.gradient(z_l, x)


def wind_axis_pressure_forces(Cp_u, Cp_l, x, dz_u, dz_l, aoa_rad: float, trapz):
    """Pressure drag and lift in the wind axes.

    The coordinates are chord-aligned while the freestream is inclined at the
    angle of attack (u = cos a, v = sin a), so the chordwise force is NOT the
    drag. With +x downstream along the chord and +z up:
        Ca = int (Cp_u dz_u/dx - Cp_l dz_l/dx) dx     chordwise (axial)
        Cn = int (Cp_l - Cp_u) dx                      normal
        Cd_p = Ca cos a + Cn sin a,   Cl_p = Cn cos a - Ca sin a
    At 5-8 deg, Ca and Cn sin a are each ~10-20x larger than Cd_p and nearly
    cancel, so the projection cannot be skipped.
    `trapz` is np.trapezoid (inference) or torch.trapezoid (training loss).
    Returns (Cd_p, Cl_p).
    """
    Ca = trapz(Cp_u * dz_u - Cp_l * dz_l, x)
    Cn = trapz(Cp_l - Cp_u, x)
    c, s = math.cos(aoa_rad), math.sin(aoa_rad)
    return Ca * c + Cn * s, Cn * c - Ca * s


# ---------------------------------------------------------------------------
# Plasma actuator body force — 8 distributed actuators
# ---------------------------------------------------------------------------

ACTUATOR_POSITIONS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]

# Physical constants (chord-normalised geometry)
# Sea-level air: the steady model (hale_sd7080) was trained with these.
RHO_AIR = 1.225        # kg/m^3
NU_AIR  = 1.5e-5       # m^2/s
CHORD_M = 1.0          # m
# ISA 20 km: the paper's HALE cruise case, used by the unsteady model.
RHO_ISA20 = 0.08891                  # kg/m^3
MU_ISA20  = 1.4216e-5                # Pa s
NU_ISA20  = MU_ISA20 / RHO_ISA20     # m^2/s (1.5989e-4)

# Amplitude is integrated thrust per unit span [mN/m].
# AC-DBD typical sustained operation: 30-50 mN/m (HALE-realistic power budget).
AMP_MAX = 50.0


class MultiPlasmaActuators:
    """
    8 distributed DBD plasma actuators with asymmetric Gaussian body force.

    Each actuator imposes a body force above the electrode edge:
      - Wall-normal profile: Gaussian with half-width z_reach
      - Chordwise profile:   asymmetric Gaussian (sigma upstream,
                             downstream_influence downstream of x0)
      - Force direction:     tangent to local surface, pointing downstream

    Amplitude convention: amp_phys is the integrated thrust per unit span
    in mN/m (standard experimental metric for DBD actuators). Inside this
    class it's converted to peak body force density (N/m^3) using the
    analytical footprint area of the unit-peak Gaussian, then to
    non-dimensional units using rho*U^2/chord at the per-sample Re.

    Parameters
    ----------
    positions            : chordwise x-locations of electrode edges
    sigma                : chordwise half-width upstream (15 mm = 0.015c)
    z_reach              : wall-normal half-width (3.5 mm = 0.0035c)
    downstream_influence : chordwise half-width downstream (60 mm = 0.06c)
    decay_rate           : exponential amplitude decay per actuator downstream
    rho, nu              : air density [kg/m^3] and kinematic viscosity [m^2/s]
                           for the thrust -> non-dimensional conversion
                           (U_inf = Re nu / c). Defaults are sea level, which
                           the steady model was trained with; the unsteady
                           model passes ISA 20 km.
    """

    def __init__(
        self,
        positions: list[float] = ACTUATOR_POSITIONS,
        sigma: float = 0.015,
        z_reach: float = 0.0035,
        downstream_influence: float = 0.06,
        decay_rate: float = 0.15,
        rho: float = RHO_AIR,
        nu: float = NU_AIR,
    ):
        self.positions            = positions
        self.sigma                = sigma
        self.z_reach              = z_reach
        self.downstream_influence = downstream_influence
        self.decay_rate           = decay_rate
        self.rho                  = rho
        self.nu                   = nu

        # Footprint area A_eff [m^2] of unit-peak Gaussian profile:
        #   ∫_0^∞ exp(-z^2/(2 z_reach^2)) dz       = z_reach * sqrt(π/2)
        #   ∫_-∞^0 exp(-x^2/(2 sigma^2))  dx        = sigma   * sqrt(π/2)
        #   ∫_0^∞  exp(-x^2/(2 down^2))   dx        = down    * sqrt(π/2)
        # Total: (sigma + down) * z_reach * (π/2)
        self.A_eff = (sigma + downstream_influence) * z_reach * (math.pi / 2.0)

    def amp_nondim(self, amp_phys, Re_phys):
        """Peak non-dimensional body force A_nd for a thrust amp_phys [mN/m]
        at Reynolds number Re_phys (floats or tensors):
            F_peak [N/m^3] = (amp_phys * 1e-3) / A_eff
            A_nd           = F_peak / (rho * U_inf^2 / c),  U_inf = Re nu / c
        Same physical force across all Re; A_nd scales as 1/U^2."""
        F_peak = (amp_phys * 1e-3) / self.A_eff
        U_inf  = Re_phys * self.nu / CHORD_M
        return F_peak / (self.rho * U_inf ** 2 / CHORD_M)

    def __call__(
        self, x: torch.Tensor, z: torch.Tensor,
        amp_phys: torch.Tensor, Re_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        amp_phys : (N,1) tensor of integrated thrust per unit span in mN/m.
        Re_phys  : (N,1) tensor of physical Reynolds numbers.

        Conversion: see amp_nondim().
        """
        amp_nondim = self.amp_nondim(amp_phys, Re_phys)

        fx = torch.zeros_like(x)
        fz = torch.zeros_like(x)

        # Precompute surface height and slope at each actuator position
        pos_arr      = np.array(self.positions)
        surf_heights = sd7080_upper(pos_arr)
        dx_eps       = 0.001
        surf_slopes  = (
            sd7080_upper(pos_arr + dx_eps) - sd7080_upper(pos_arr - dx_eps)
        ) / (2 * dx_eps)

        for i, x0 in enumerate(self.positions):
            decay_i = math.exp(-self.decay_rate * i)
            z_surf  = surf_heights[i]
            dzdx    = surf_slopes[i]

            # Unit tangent along surface (downstream direction)
            tang_mag = math.sqrt(1.0 + dzdx ** 2)
            tx       = 1.0 / tang_mag
            tz       = dzdx / tang_mag

            # Wall-normal Gaussian above the surface
            dz     = z - z_surf
            z_prof = torch.exp(-(dz ** 2) / (2 * self.z_reach ** 2))
            z_prof = z_prof * torch.sigmoid(dz / 0.001)   # smooth wall mask

            # Asymmetric chordwise Gaussian
            sigma_eff = torch.where(
                x <= x0,
                torch.full_like(x, self.sigma),
                torch.full_like(x, self.downstream_influence),
            )
            chordwise = torch.exp(-((x - x0) ** 2) / (2 * sigma_eff ** 2))

            force_mag = amp_nondim * decay_i * chordwise * z_prof
            fx = fx + force_mag * tx
            fz = fz + force_mag * tz

        return fx, fz


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------
class SinActivation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


class NSPINN(nn.Module):
    """
    Steady-state PINN for 2-D incompressible Navier-Stokes.

    Architecture
    ------------
    Input  : [x, z, Re, AoA, amp]  – 5 features
    Hidden : 6 x 160, sin activation
    Output : [u, v, p]
    """

    def __init__(
        self,
        body_force: MultiPlasmaActuators | None = None,
        n_hidden: int = 6,
        n_neurons: int = 160,
    ):
        super().__init__()
        self.body_force = body_force if body_force is not None else MultiPlasmaActuators()

        layers: list[nn.Module] = [nn.Linear(5, n_neurons), SinActivation()]
        for _ in range(n_hidden - 1):
            layers += [nn.Linear(n_neurons, n_neurons), SinActivation()]
        layers.append(nn.Linear(n_neurons, 3))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor, z: torch.Tensor,
        Re_n: torch.Tensor, aoa_n: torch.Tensor,
        amp_n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, z, Re_n, aoa_n, amp_n], dim=1)
        out = self.net(inp)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

    def pde_residuals(
        self,
        x: torch.Tensor, z: torch.Tensor,
        Re_n: torch.Tensor, aoa_n: torch.Tensor,
        amp_n: torch.Tensor,
        Re_phys: torch.Tensor, amp_phys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Steady-state N-S residuals.
        Re_n, aoa_n, amp_n : normalised inputs for the network
        Re_phys            : physical Re (1e5–5e5) for viscosity 1/Re
        amp_phys           : physical amplitude for body force
        """
        u, v, p = self.forward(x, z, Re_n, aoa_n, amp_n)

        def grad(y, wrt):
            return torch.autograd.grad(
                y, wrt, grad_outputs=torch.ones_like(y),
                create_graph=True, retain_graph=True,
            )[0]

        u_x = grad(u, x);  u_z = grad(u, z)
        v_x = grad(v, x);  v_z = grad(v, z)
        p_x = grad(p, x);  p_z = grad(p, z)

        u_xx = grad(u_x, x);  u_zz = grad(u_z, z)
        v_xx = grad(v_x, x);  v_zz = grad(v_z, z)

        # Body force uses physical amplitude [N/m^3] and physical Re for scaling
        fx, fz = self.body_force(x, z, amp_phys, Re_phys)

        # Viscosity uses physical Re (not normalised)
        inv_Re = 1.0 / Re_phys

        res_u = u * u_x + v * u_z + p_x - inv_Re * (u_xx + u_zz) - fx
        res_v = u * v_x + v * v_z + p_z - inv_Re * (v_xx + v_zz) - fz
        res_c = u_x + v_z

        return res_u, res_v, res_c


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------
RE_MIN, RE_MAX = 1e5, 5e5
AOA_MIN_DEG, AOA_MAX_DEG = -10.0, 15.0


def normalise_Re(Re_raw: torch.Tensor) -> torch.Tensor:
    return 2.0 * (Re_raw - RE_MIN) / (RE_MAX - RE_MIN) - 1.0


def normalise_AoA(aoa_deg: torch.Tensor) -> torch.Tensor:
    aoa_rad = aoa_deg * math.pi / 180.0
    lo = AOA_MIN_DEG * math.pi / 180.0
    hi = AOA_MAX_DEG * math.pi / 180.0
    return 2.0 * (aoa_rad - lo) / (hi - lo) - 1.0


def normalise_amp(amp_raw: torch.Tensor) -> torch.Tensor:
    """amp in [0, AMP_MAX] N/m^3 -> [0, 1].  Baseline (amp=0) maps to 0."""
    return amp_raw / AMP_MAX


# ---------------------------------------------------------------------------
# Collocation point samplers
# ---------------------------------------------------------------------------

def _reject_inside_airfoil(x_t: torch.Tensor, z_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove points that fall inside the SD7080 airfoil."""
    x_np = x_t.numpy().flatten()
    z_np = z_t.numpy().flatten()
    inside = is_inside_airfoil(x_np, z_np)
    keep = ~inside
    return x_t[keep].reshape(-1, 1), z_t[keep].reshape(-1, 1)


def sample_interior(
    n: int,
    x_range=(0.0, 1.0), z_range=(-0.5, 0.5),
    Re_range=(RE_MIN, RE_MAX), aoa_range=(AOA_MIN_DEG, AOA_MAX_DEG),
    amp_range=(0.0, AMP_MAX),
    actuator_positions: list[float] = ACTUATOR_POSITIONS,
) -> tuple:
    """
    Stratified sampling around the SD7080 airfoil.
      30% uniform random across the full domain (outside airfoil)
      40% near-wall: sampled close to upper and lower airfoil surfaces
      30% split across 8 actuator regions on the upper surface
    All points get a random amplitude from amp_range.
    Returns: x, z, Re_n, aoa_n, amp_n, Re_phys, amp_phys
    """
    n_act  = len(actuator_positions)
    n_bulk = int(0.30 * n)
    n_wall = int(0.40 * n)
    n_per  = (n - n_bulk - n_wall) // n_act
    n_bulk += (n - n_bulk - n_wall) - n_per * n_act

    def _make_params(count):
        return (
            torch.empty(count, 1).uniform_(*Re_range),
            torch.empty(count, 1).uniform_(*aoa_range),
            torch.empty(count, 1).uniform_(*amp_range),
        )

    # --- Bulk: uniform in domain, reject inside airfoil ---
    # Over-sample to account for rejection
    n_oversample = int(n_bulk * 1.5)
    x_bulk = torch.empty(n_oversample, 1).uniform_(*x_range)
    z_bulk = torch.empty(n_oversample, 1).uniform_(*z_range)
    x_bulk, z_bulk = _reject_inside_airfoil(x_bulk, z_bulk)
    x_bulk, z_bulk = x_bulk[:n_bulk], z_bulk[:n_bulk]
    # Pad if rejection removed too many
    while x_bulk.shape[0] < n_bulk:
        extra_x = torch.empty(n_bulk, 1).uniform_(*x_range)
        extra_z = torch.empty(n_bulk, 1).uniform_(*z_range)
        extra_x, extra_z = _reject_inside_airfoil(extra_x, extra_z)
        x_bulk = torch.cat([x_bulk, extra_x])[:n_bulk]
        z_bulk = torch.cat([z_bulk, extra_z])[:n_bulk]

    Re_bulk, aoa_bulk, amp_bulk = _make_params(n_bulk)

    # --- Near-wall: points close to the airfoil surface ---
    n_upper = n_wall // 2
    n_lower = n_wall - n_upper

    # Upper surface: sample x, compute surface z, add small offset above
    x_near_up = torch.empty(n_upper, 1).uniform_(0.005, 0.995)
    z_surf_up = torch.tensor(sd7080_upper(x_near_up.numpy().flatten()),
                             dtype=torch.float32).reshape(-1, 1)
    z_near_up = z_surf_up + torch.empty(n_upper, 1).uniform_(0.001, 0.03)
    Re_nup, aoa_nup, amp_nup = _make_params(n_upper)

    # Lower surface: sample x, compute surface z, add small offset below
    x_near_lo = torch.empty(n_lower, 1).uniform_(0.005, 0.995)
    z_surf_lo = torch.tensor(sd7080_lower(x_near_lo.numpy().flatten()),
                             dtype=torch.float32).reshape(-1, 1)
    z_near_lo = z_surf_lo - torch.empty(n_lower, 1).uniform_(0.001, 0.03)
    Re_nlo, aoa_nlo, amp_nlo = _make_params(n_lower)

    # --- Actuator regions: near upper surface around each actuator ---
    x_parts, z_parts, Re_parts, aoa_parts, amp_parts = [], [], [], [], []
    for x0 in actuator_positions:
        x_act = torch.empty(n_per, 1).uniform_(
            max(0.005, x0 - 0.05), min(0.995, x0 + 0.05))
        z_surf = torch.tensor(sd7080_upper(x_act.numpy().flatten()),
                              dtype=torch.float32).reshape(-1, 1)
        z_act = z_surf + torch.empty(n_per, 1).uniform_(0.0005, 0.015)
        Re_a, aoa_a, amp_a = _make_params(n_per)
        x_parts.append(x_act)
        z_parts.append(z_act)
        Re_parts.append(Re_a)
        aoa_parts.append(aoa_a)
        amp_parts.append(amp_a)

    # --- Concatenate all ---
    x   = torch.cat([x_bulk, x_near_up, x_near_lo] + x_parts, dim=0)
    z   = torch.cat([z_bulk, z_near_up, z_near_lo] + z_parts, dim=0)
    Re  = torch.cat([Re_bulk, Re_nup, Re_nlo] + Re_parts, dim=0)
    aoa = torch.cat([aoa_bulk, aoa_nup, aoa_nlo] + aoa_parts, dim=0)
    amp = torch.cat([amp_bulk, amp_nup, amp_nlo] + amp_parts, dim=0)

    idx = torch.randperm(x.shape[0])
    x, z, Re, aoa, amp = x[idx], z[idx], Re[idx], aoa[idx], amp[idx]

    Re_phys  = Re.clone()
    amp_phys = amp.clone()
    Re_n     = normalise_Re(Re)
    aoa_n    = normalise_AoA(aoa)
    amp_n    = normalise_amp(amp)

    for t in (x, z, Re_n, aoa_n, amp_n):
        t.requires_grad_(True)

    return (x.to(DEVICE), z.to(DEVICE), Re_n.to(DEVICE), aoa_n.to(DEVICE),
            amp_n.to(DEVICE), Re_phys.to(DEVICE), amp_phys.to(DEVICE))


def sample_wall(
    n: int, x_range=(0.005, 0.995),
    Re_range=(RE_MIN, RE_MAX), aoa_range=(AOA_MIN_DEG, AOA_MAX_DEG),
    amp_range=(0.0, AMP_MAX),
) -> tuple:
    """
    No-slip wall on the SD7080 airfoil surface.
    Half the points on upper surface, half on lower surface.
    Returns x, z, Re_n, aoa_n, amp_n.
    """
    n_upper = n // 2
    n_lower = n - n_upper

    x_up = torch.empty(n_upper, 1).uniform_(*x_range)
    z_up = torch.tensor(sd7080_upper(x_up.numpy().flatten()),
                        dtype=torch.float32).reshape(-1, 1)

    x_lo = torch.empty(n_lower, 1).uniform_(*x_range)
    z_lo = torch.tensor(sd7080_lower(x_lo.numpy().flatten()),
                        dtype=torch.float32).reshape(-1, 1)

    x   = torch.cat([x_up, x_lo], dim=0)
    z   = torch.cat([z_up, z_lo], dim=0)
    Re  = torch.empty(n, 1).uniform_(*Re_range)
    aoa = torch.empty(n, 1).uniform_(*aoa_range)
    amp = torch.empty(n, 1).uniform_(*amp_range)
    return (x.to(DEVICE), z.to(DEVICE),
            normalise_Re(Re).to(DEVICE),
            normalise_AoA(aoa).to(DEVICE),
            normalise_amp(amp).to(DEVICE))


def sample_freestream(
    n: int, x_range=(0.0, 1.0),
    z_top: float = 0.5, z_bot: float = -0.5,
    Re_range=(RE_MIN, RE_MAX), aoa_range=(AOA_MIN_DEG, AOA_MAX_DEG),
    amp_range=(0.0, AMP_MAX),
) -> tuple:
    """
    Far-field BCs: top (z=z_top) and bottom (z=z_bot) only.
    No inlet/outlet BCs — x=0 and x=1 are at the airfoil LE/TE,
    not far-field. The PDE + wall + top/bottom suffice.
    Returns x, z, Re_n, aoa_n, amp_n, aoa_rad.
    """
    n_top = n // 2
    n_bot = n - n_top

    # Top boundary
    x_t = torch.empty(n_top, 1).uniform_(*x_range)
    z_t = torch.full((n_top, 1), z_top)

    # Bottom boundary
    x_b = torch.empty(n_bot, 1).uniform_(*x_range)
    z_b = torch.full((n_bot, 1), z_bot)

    x   = torch.cat([x_t, x_b], dim=0)
    z   = torch.cat([z_t, z_b], dim=0)
    Re  = torch.empty(n, 1).uniform_(*Re_range)
    aoa = torch.empty(n, 1).uniform_(*aoa_range)
    amp = torch.empty(n, 1).uniform_(*amp_range)
    aoa_rad = (aoa * math.pi / 180.0).to(DEVICE)
    return (x.to(DEVICE), z.to(DEVICE),
            normalise_Re(Re).to(DEVICE),
            normalise_AoA(aoa).to(DEVICE),
            normalise_amp(amp).to(DEVICE),
            aoa_rad)


# ---------------------------------------------------------------------------
# XFOIL/XFLR5 baseline data loader (hybrid supervision)
# ---------------------------------------------------------------------------

def _load_xflr5_dir(folder: str = "xflr5_baselines") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all SD7080_Re*.txt files. Each row: alpha [deg], CL, CD, CDp, Cm.
    Returns (Re_arr, alpha_arr, CDp_arr) flattened across all files.
    """
    folder_abs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), folder)  # repo root
    if not os.path.isdir(folder_abs):
        return np.array([]), np.array([]), np.array([])

    Re_list, alpha_list, CDp_list = [], [], []
    for fname in sorted(os.listdir(folder_abs)):
        if not (fname.startswith("SD7080_Re") and fname.endswith(".txt")):
            continue
        # parse Re from filename: SD7080_Re300k.txt -> 300000
        re_token = fname.split("_Re")[1].split(".")[0]   # "300k"
        Re_val = float(re_token.rstrip("k")) * 1e3
        path = os.path.join(folder_abs, fname)
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    alpha = float(parts[0])
                    CDp   = float(parts[3])
                except ValueError:
                    continue
                if RE_MIN <= Re_val <= RE_MAX and AOA_MIN_DEG <= alpha <= AOA_MAX_DEG:
                    Re_list.append(Re_val)
                    alpha_list.append(alpha)
                    CDp_list.append(CDp)
    return np.array(Re_list), np.array(alpha_list), np.array(CDp_list)


# Cache the XFOIL data once at import
_XFLR5_RE, _XFLR5_AOA, _XFLR5_CDP = _load_xflr5_dir()
print(f"XFLR5 baseline data: {len(_XFLR5_CDP)} (Re, AoA, CDp) tuples loaded")


def _pinn_cd_no_actuator(model, Re_phys: float, aoa_deg: float,
                          n_x: int = N_SURF, bl_offset: float = 0.02) -> torch.Tensor:
    """Differentiable Cd computation at amp=0, used for the supervised data loss.

    Wind-axis pressure drag over the full chord (see wind_axis_pressure_forces).
    Cp still comes from Bernoulli at the BL edge, so the bl_offset stays.
    """
    x_np, z_u_wall, z_l_wall, dz_u_dx, dz_l_dx = surface_stations(n_x)
    z_u_np = z_u_wall + bl_offset
    z_l_np = z_l_wall - bl_offset

    x   = torch.tensor(x_np, dtype=torch.float32).reshape(-1, 1).to(DEVICE)
    z_u = torch.tensor(z_u_np, dtype=torch.float32).reshape(-1, 1).to(DEVICE)
    z_l = torch.tensor(z_l_np, dtype=torch.float32).reshape(-1, 1).to(DEVICE)
    Re_n  = normalise_Re(torch.full((n_x, 1), Re_phys, dtype=torch.float32)).to(DEVICE)
    aoa_n = normalise_AoA(torch.full((n_x, 1), aoa_deg, dtype=torch.float32)).to(DEVICE)
    amp_n = normalise_amp(torch.zeros((n_x, 1), dtype=torch.float32)).to(DEVICE)

    u_u, v_u, _ = model(x, z_u, Re_n, aoa_n, amp_n)
    Cp_u = 1.0 - (u_u ** 2 + v_u ** 2).squeeze()
    u_l, v_l, _ = model(x, z_l, Re_n, aoa_n, amp_n)
    Cp_l = 1.0 - (u_l ** 2 + v_l ** 2).squeeze()

    dz_u = torch.tensor(dz_u_dx, dtype=torch.float32).to(DEVICE)
    dz_l = torch.tensor(dz_l_dx, dtype=torch.float32).to(DEVICE)
    dx = torch.tensor(x_np, dtype=torch.float32).to(DEVICE)
    # Trapezoidal rule (autograd-safe)
    cd_p, _ = wind_axis_pressure_forces(Cp_u, Cp_l, dx, dz_u, dz_l,
                                        math.radians(aoa_deg), torch.trapezoid)
    return cd_p


def xflr5_data_loss(model: NSPINN, n_samples: int = 16) -> torch.Tensor:
    """
    Supervised loss: PINN's predicted Cd at amp=0 must match XFLR5 CDp
    at sampled (Re, AoA) points from the loaded baseline data.
    """
    if len(_XFLR5_CDP) == 0:
        return torch.tensor(0.0, device=DEVICE)
    idx = np.random.choice(len(_XFLR5_CDP), size=min(n_samples, len(_XFLR5_CDP)),
                           replace=False)
    loss = torch.tensor(0.0, device=DEVICE)
    for i in idx:
        Cd_pred = _pinn_cd_no_actuator(model, float(_XFLR5_RE[i]), float(_XFLR5_AOA[i]))
        Cd_true = torch.tensor(float(_XFLR5_CDP[i]), device=DEVICE)
        loss = loss + (Cd_pred - Cd_true) ** 2
    return loss / max(1, len(idx))


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def re_curriculum(epoch: int) -> float:
    """Curriculum: start training at high Re (easy), expand to low Re (hard).
    Compressed schedule — network learns each regime faster than expected."""
    if epoch < 5_000:
        return 4.0e5
    if epoch < 15_000:
        return 3.0e5
    if epoch < 30_000:
        return 2.0e5
    return RE_MIN


def compute_loss(
    model: NSPINN,
    n_colloc: int = 2048,
    w_pde: float = 1.0,
    w_bc: float = 1.0,
    w_fs: float = 1.0,
    w_pref: float = 1.0,
    w_psmooth: float = 0.5,
    w_data: float = 10.0,        # supervised XFLR5 anchor — heavy weight
    re_min_curr: float = RE_MIN,
) -> torch.Tensor:
    re_range = (re_min_curr, RE_MAX)
    # --- PDE interior (with LE curvature weighting) ---
    x_i, z_i, Re_i, aoa_i, amp_i, Re_phys_i, amp_phys_i = sample_interior(
        n_colloc, Re_range=re_range,
    )
    res_u, res_v, res_c = model.pde_residuals(
        x_i, z_i, Re_i, aoa_i, amp_i, Re_phys_i, amp_phys_i,
    )
    # Weight PDE residuals more heavily near leading edge (high curvature)
    le_weight = 1.0 + 5.0 * torch.exp(-((x_i - 0.05) ** 2) / (2 * 0.03 ** 2))
    # Re-conditioning weight: body force scales as 1/U^2 ~ (RE_MIN/Re)^2.
    # Multiply residuals by (Re/RE_MIN)^2 so samples at all Re contribute
    # comparably to the gradient — fixes optimizer pulling toward low-Re only.
    re_weight = (Re_phys_i / RE_MIN) ** 2
    pde_weight = le_weight * re_weight
    loss_pde = (pde_weight * res_u ** 2).mean() + \
               (pde_weight * res_v ** 2).mean() + \
               (pde_weight * res_c ** 2).mean()

    # --- Wall BC: u=0, v=0 (for all amplitudes) ---
    x_w, z_w, Re_w, aoa_w, amp_w = sample_wall(n_colloc, Re_range=re_range)
    u_w, v_w, _ = model(x_w, z_w, Re_w, aoa_w, amp_w)
    loss_bc = (u_w ** 2).mean() + (v_w ** 2).mean()

    # --- Freestream BC: u=cos(AoA), v=sin(AoA), p=0 ---
    x_f, z_f, Re_f, aoa_f, amp_f, aoa_f_rad = sample_freestream(
        n_colloc, Re_range=re_range,
    )
    u_f, v_f, p_f = model(x_f, z_f, Re_f, aoa_f, amp_f)
    loss_fs = ((u_f - torch.cos(aoa_f_rad)) ** 2).mean() + \
              ((v_f - torch.sin(aoa_f_rad)) ** 2).mean() + \
              (p_f ** 2).mean()

    # --- Pressure anchor: p=0 at true far-field only ---
    # Only at z-levels far from the airfoil where p ~ p_inf
    n_pref = 256
    x_pr = torch.empty(n_pref, 1).uniform_(0.0, 1.0)
    z_levels = [0.40, 0.45, 0.50, -0.40, -0.45, -0.50]
    z_pr = torch.tensor(
        [z_levels[i % len(z_levels)] for i in range(n_pref)],
        dtype=torch.float32,
    ).reshape(-1, 1)
    Re_pr = torch.empty(n_pref, 1).uniform_(re_min_curr, RE_MAX)
    aoa_pr = torch.empty(n_pref, 1).uniform_(AOA_MIN_DEG, AOA_MAX_DEG)
    amp_pr = torch.empty(n_pref, 1).uniform_(0.0, AMP_MAX)
    _, _, p_ref = model(
        x_pr.to(DEVICE), z_pr.to(DEVICE),
        normalise_Re(Re_pr).to(DEVICE),
        normalise_AoA(aoa_pr).to(DEVICE),
        normalise_amp(amp_pr).to(DEVICE),
    )
    loss_pref = (p_ref ** 2).mean()

    # --- Surface pressure smoothness: penalise d2p/dx2 on both surfaces ---
    # Kills pressure oscillations on the curved surface
    n_surf = 64  # per surface (128 total)
    loss_psmooth = torch.tensor(0.0, device=DEVICE)

    for surf_func in [sd7080_upper, sd7080_lower]:
        x_s = torch.empty(n_surf, 1).uniform_(0.01, 0.99).to(DEVICE)
        x_s.requires_grad_(True)
        z_s_np = surf_func(x_s.detach().cpu().numpy().flatten())
        z_s = torch.tensor(z_s_np, dtype=torch.float32).reshape(-1, 1).to(DEVICE)
        Re_s = torch.empty(n_surf, 1).uniform_(re_min_curr, RE_MAX)
        aoa_s = torch.empty(n_surf, 1).uniform_(AOA_MIN_DEG, AOA_MAX_DEG)
        amp_s = torch.empty(n_surf, 1).uniform_(0.0, AMP_MAX)
        _, _, p_s = model(
            x_s, z_s,
            normalise_Re(Re_s).to(DEVICE),
            normalise_AoA(aoa_s).to(DEVICE),
            normalise_amp(amp_s).to(DEVICE),
        )
        dp_dx = torch.autograd.grad(
            p_s, x_s, grad_outputs=torch.ones_like(p_s),
            create_graph=True, retain_graph=True,
        )[0]
        d2p_dx2 = torch.autograd.grad(
            dp_dx, x_s, grad_outputs=torch.ones_like(dp_dx),
            create_graph=True, retain_graph=True,
        )[0]
        loss_psmooth = loss_psmooth + (d2p_dx2 ** 2).mean()

    # Supervised XFLR5 baseline anchor — forces correct absolute Cd + AoA shape
    loss_data = xflr5_data_loss(model, n_samples=12)

    return (w_pde * loss_pde + w_bc * loss_bc + w_fs * loss_fs +
            w_pref * loss_pref + w_psmooth * loss_psmooth +
            w_data * loss_data)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    model: NSPINN,
    n_epochs: int = 50_000,
    start_epoch: int = 0,
    lr: float = 5e-5,
    n_colloc: int = 2048,
    w_pde: float = 1.0,
    w_bc: float = 1.0,
    w_fs: float = 1.0,
    warmup_epochs: int = 5000,
    log_every: int = 500,
    checkpoint_every: int = 5000,
    checkpoint_path: str = "hale_pinn_8actuators_ckpt.pt",
    loss_log_path: str = "hale_pinn_loss.csv",
    optimizer_state: dict | None = None,
    scheduler_state: dict | None = None,
) -> list[float]:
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

    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    if scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)

    history: list[float] = []
    remaining = n_epochs - start_epoch
    if remaining <= 0:
        print("Training already complete.")
        return history

    log_file = open(loss_log_path, "a")
    if start_epoch == 0:
        log_file.write("epoch,loss,lr\n")

    print(f"Training epochs {start_epoch + 1} ->{n_epochs}  ({remaining} remaining)")
    model.train()

    prev_re_min_curr = -1.0
    for epoch in range(start_epoch + 1, n_epochs + 1):
        re_min_curr = re_curriculum(epoch)
        if re_min_curr != prev_re_min_curr:
            print(f"  [curriculum] epoch {epoch}: Re range = "
                  f"[{re_min_curr:.0f}, {RE_MAX:.0f}]")
            prev_re_min_curr = re_min_curr

        optimizer.zero_grad()
        loss = compute_loss(model, n_colloc=n_colloc,
                            w_pde=w_pde, w_bc=w_bc, w_fs=w_fs,
                            re_min_curr=re_min_curr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        loss_val   = loss.item()
        current_lr = optimizer.param_groups[0]["lr"]
        history.append(loss_val)

        log_file.write(f"{epoch},{loss_val:.8e},{current_lr:.6e}\n")

        if epoch % log_every == 0:
            log_file.flush()
            print(f"Epoch {epoch:6d} | Loss: {loss_val:.6e} | LR: {current_lr:.2e}")

        if epoch % checkpoint_every == 0:
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "loss": loss_val,
            }, checkpoint_path)
            print(f"  -> Checkpoint saved at epoch {epoch}")

    if n_epochs % checkpoint_every != 0:
        torch.save({
            "epoch": n_epochs,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "loss": history[-1] if history else 0.0,
        }, checkpoint_path)
        print(f"  -> Final Adam checkpoint saved at epoch {n_epochs}")

    log_file.close()
    return history


def train_lbfgs(
    model: NSPINN,
    n_iters: int = 5000,
    n_colloc: int = 8192,
    w_pde: float = 2.0,
    w_bc: float = 1.0,
    w_fs: float = 1.0,
    log_every: int = 50,
    checkpoint_every: int = 500,
    resample_every: int = 250,
    checkpoint_path: str = "hale_sd7080_ckpt.pt",
    loss_log_path: str = "hale_pinn_loss.csv",
    base_epoch: int = 200_000,
) -> list[float]:
    """
    L-BFGS fine-tuning phase. Polishes the basin Adam landed in.

    L-BFGS is a deterministic optimizer that builds a Hessian approximation
    from gradient history — it requires a *fixed* loss function. We pre-sample
    the collocation points and reuse them across L-BFGS iterations, refreshing
    every `resample_every` iters to avoid overfitting any single point cloud.
    """
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,
        max_eval=25,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    history: list[float] = []
    log_file = open(loss_log_path, "a")

    print(f"\n[L-BFGS] Starting fine-tuning: {n_iters} iterations, "
          f"n_colloc={n_colloc}, resample every {resample_every}")
    model.train()

    # Pre-sample fixed collocation set (refreshed every resample_every iters)
    cached: dict = {}

    def resample_points():
        re_range = (RE_MIN, RE_MAX)
        x_i, z_i, Re_i, aoa_i, amp_i, Re_phys_i, amp_phys_i = sample_interior(
            n_colloc, Re_range=re_range,
        )
        x_w, z_w, Re_w, aoa_w, amp_w = sample_wall(n_colloc, Re_range=re_range)
        x_f, z_f, Re_f, aoa_f, amp_f, aoa_f_rad = sample_freestream(
            n_colloc, Re_range=re_range,
        )
        # Pre-detach but keep autograd-required tensors fresh per closure call
        cached["interior"] = (x_i.detach(), z_i.detach(), Re_i, aoa_i, amp_i,
                              Re_phys_i, amp_phys_i)
        cached["wall"] = (x_w, z_w, Re_w, aoa_w, amp_w)
        cached["freestream"] = (x_f, z_f, Re_f, aoa_f, amp_f, aoa_f_rad)

    resample_points()

    last_loss = [0.0]

    def closure():
        optimizer.zero_grad()

        # PDE residuals (need fresh requires_grad tensors built from cached coords)
        x_i_d, z_i_d, Re_i, aoa_i, amp_i, Re_phys_i, amp_phys_i = cached["interior"]
        x_i = x_i_d.clone().requires_grad_(True)
        z_i = z_i_d.clone().requires_grad_(True)
        res_u, res_v, res_c = model.pde_residuals(
            x_i, z_i, Re_i, aoa_i, amp_i, Re_phys_i, amp_phys_i,
        )
        le_weight = 1.0 + 5.0 * torch.exp(-((x_i - 0.05) ** 2) / (2 * 0.03 ** 2))
        re_weight = (Re_phys_i / RE_MIN) ** 2
        pde_weight = le_weight * re_weight
        loss_pde = (pde_weight * res_u ** 2).mean() + \
                   (pde_weight * res_v ** 2).mean() + \
                   (pde_weight * res_c ** 2).mean()

        # Wall BC
        x_w, z_w, Re_w, aoa_w, amp_w = cached["wall"]
        u_w, v_w, _ = model(x_w, z_w, Re_w, aoa_w, amp_w)
        loss_bc = (u_w ** 2).mean() + (v_w ** 2).mean()

        # Freestream BC
        x_f, z_f, Re_f, aoa_f, amp_f, aoa_f_rad = cached["freestream"]
        u_f, v_f, p_f = model(x_f, z_f, Re_f, aoa_f, amp_f)
        loss_fs = ((u_f - torch.cos(aoa_f_rad)) ** 2).mean() + \
                  ((v_f - torch.sin(aoa_f_rad)) ** 2).mean() + \
                  (p_f ** 2).mean()

        loss = w_pde * loss_pde + w_bc * loss_bc + w_fs * loss_fs
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        last_loss[0] = loss.item()
        return loss

    for it in range(1, n_iters + 1):
        if it % resample_every == 0:
            resample_points()
        optimizer.step(closure)
        loss_val = last_loss[0]
        history.append(loss_val)
        log_file.write(f"{base_epoch + it},{loss_val:.8e},lbfgs\n")

        if it % log_every == 0:
            log_file.flush()
            print(f"L-BFGS iter {it:5d} | Loss: {loss_val:.6e}")

        if it % checkpoint_every == 0:
            torch.save({
                "epoch": base_epoch + it,
                "model_state": model.state_dict(),
                "loss": loss_val,
                "phase": "lbfgs",
            }, checkpoint_path)
            print(f"  -> L-BFGS checkpoint saved at iter {it}")

    torch.save({
        "epoch": base_epoch + n_iters,
        "model_state": model.state_dict(),
        "loss": history[-1] if history else 0.0,
        "phase": "lbfgs",
    }, checkpoint_path)
    print(f"  -> Final L-BFGS checkpoint saved")

    log_file.close()
    return history


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict(
    model: NSPINN,
    x: np.ndarray, z: np.ndarray,
    Re: float, aoa_deg: float,
    amp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Steady-state inference with a specific actuator amplitude.
    """
    model.eval()
    n = len(x)
    with torch.no_grad():
        x_t   = torch.tensor(x,  dtype=torch.float32).reshape(-1, 1).to(DEVICE)
        z_t   = torch.tensor(z,  dtype=torch.float32).reshape(-1, 1).to(DEVICE)
        Re_t  = normalise_Re(torch.full((n, 1), Re, dtype=torch.float32)).to(DEVICE)
        aoa_t = normalise_AoA(torch.full((n, 1), aoa_deg, dtype=torch.float32)).to(DEVICE)
        amp_t = normalise_amp(torch.full((n, 1), amp, dtype=torch.float32)).to(DEVICE)
        u, v, p = model(x_t, z_t, Re_t, aoa_t, amp_t)
    return u.cpu().numpy().flatten(), v.cpu().numpy().flatten(), p.cpu().numpy().flatten()


# ---------------------------------------------------------------------------
# Drag coefficient
# ---------------------------------------------------------------------------

def compute_drag_coefficient(
    model: NSPINN,
    Re: float,
    aoa_deg: float,
    amp: float = 0.0,
    n_points: int = 512,
    bl_offset: float = 0.02,
) -> float:
    """
    Pressure drag via Cp derived from velocity at the BL edge.

    Instead of using the PINN's raw pressure (which has gauge ambiguity),
    compute Cp from the velocity field just outside the boundary layer
    using Bernoulli: Cp = 1 - (u^2 + v^2) / V_inf^2.

    The velocity field is constrained by PDE + BCs and is much more
    accurate than raw pressure. Pressure is approximately constant
    across the BL (standard BL assumption), so Cp at the edge = Cp at wall.

    Drag = pressure force resolved along the freestream, integrated over the
    full chord on cosine-spaced stations (see wind_axis_pressure_forces).
    """
    x_pts, z_upper, z_lower, dz_upper_dx, dz_lower_dx = surface_stations(n_points)

    # Upper surface: sample velocity just above the surface
    z_upper_edge = z_upper + bl_offset
    u_up, v_up, _ = predict(model, x_pts, z_upper_edge,
                            Re=Re, aoa_deg=aoa_deg, amp=amp)
    Cp_upper = 1.0 - (u_up ** 2 + v_up ** 2)

    # Lower surface: sample velocity just below the surface
    z_lower_edge = z_lower - bl_offset
    u_lo, v_lo, _ = predict(model, x_pts, z_lower_edge,
                            Re=Re, aoa_deg=aoa_deg, amp=amp)
    Cp_lower = 1.0 - (u_lo ** 2 + v_lo ** 2)

    cd_p, _ = wind_axis_pressure_forces(Cp_upper, Cp_lower, x_pts,
                                        dz_upper_dx, dz_lower_dx,
                                        math.radians(aoa_deg), np.trapezoid)
    return float(cd_p)


# ---------------------------------------------------------------------------
# Actuator power
# ---------------------------------------------------------------------------

def actuator_power(
    duty_cycle: float,
    voltage: float, current: float,
    frequency: float, electrode_length: float,
) -> float:
    """Average power (W) = V × I × duty_cycle × electrode_length."""
    _ = frequency
    return voltage * current * duty_cycle * electrode_length


# ---------------------------------------------------------------------------
# Performance sweep — now queries different amplitudes at inference
# ---------------------------------------------------------------------------

def performance_sweep(
    model: NSPINN,
    Re: float = 3e5,
    aoa_deg: float = 5.0,
    duty_cycle_max: float = 0.30,
    n_steps: int = 10,
    amp_max: float = AMP_MAX,
    voltage: float = 5000.0,
    current: float = 0.05,
    frequency: float = 5000.0,
    electrode_length: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sweeps actuator amplitude from 0 ->amp_max × duty_cycle_max.
    Now the amplitude is a network input, so different amplitudes
    produce genuinely different flow predictions.
    """
    duty_cycles = np.linspace(0.0, duty_cycle_max, n_steps)
    cd_values   = np.empty(n_steps)
    power_watts = np.empty(n_steps)

    cd_baseline = compute_drag_coefficient(model, Re=Re, aoa_deg=aoa_deg, amp=0.0)
    print(f"Baseline Cd (amp=0): {cd_baseline:.6f}")

    for i, dc in enumerate(duty_cycles):
        amp_val = dc * amp_max
        cd_values[i]   = compute_drag_coefficient(model, Re=Re, aoa_deg=aoa_deg, amp=amp_val)
        power_watts[i] = actuator_power(dc, voltage, current, frequency, electrode_length)
        print(f"  DC={dc*100:5.1f}%  amp={amp_val:.4f}  Cd={cd_values[i]:.6f}  P={power_watts[i]:.2f} W")

    drag_reduction_pct = (
        100.0 * (cd_baseline - cd_values) / abs(cd_baseline)
        if abs(cd_baseline) > 1e-10
        else np.zeros(n_steps)
    )
    return duty_cycles, drag_reduction_pct, power_watts


# ---------------------------------------------------------------------------
# Performance plot
# ---------------------------------------------------------------------------

def plot_performance(
    duty_cycles: np.ndarray,
    drag_reduction_pct: np.ndarray,
    power_watts: np.ndarray,
    save_path: str = "hale_pinn_performance.png",
) -> None:
    duty_pct = duty_cycles * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("HALE UAV (SD7080) — 8-Actuator Plasma Performance (Re=300k, AoA=5°)",
                 fontsize=13, fontweight="bold")

    ax1 = axes[0]
    ax1.plot(duty_pct, drag_reduction_pct, "o-", color="#1f77b4",
             linewidth=2, markersize=6, label="Drag reduction")
    ax1.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax1.set_xlabel("Duty Cycle (%)", fontsize=11)
    ax1.set_ylabel("Drag Reduction (%)", fontsize=11)
    ax1.set_title("Drag Reduction vs Duty Cycle", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=10)

    ax2 = axes[1]
    ax2.plot(power_watts, drag_reduction_pct, "s-", color="#d62728",
             linewidth=2, markersize=6, label="Drag reduction")
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    for pw, dr, dc in zip(power_watts, drag_reduction_pct, duty_pct):
        if dc > 0:
            ax2.annotate(f"{dc:.0f}%", xy=(pw, dr), xytext=(4, 4),
                         textcoords="offset points", fontsize=8, color="#555555")
    ax2.set_xlabel("Actuator Power (W)", fontsize=11)
    ax2.set_ylabel("Drag Reduction (%)", fontsize=11)
    ax2.set_title("Drag Reduction vs Power Consumption", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved ->{save_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
CHECKPOINT_PATH = "hale_sd7080_ckpt.pt"
LOSS_LOG_PATH   = "hale_sd7080_loss.csv"
TARGET_EPOCHS   = 160_000     # Adam phase
LBFGS_ITERS     = 5000        # L-BFGS fine-tuning phase

if __name__ == "__main__":
    actuator = MultiPlasmaActuators(
        positions=ACTUATOR_POSITIONS,
        sigma=0.015,
        z_reach=0.0035,
        downstream_influence=0.06,
        decay_rate=0.15,
    )
    model = NSPINN(body_force=actuator).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Actuators: {len(ACTUATOR_POSITIONS)} at x = {ACTUATOR_POSITIONS}")
    print(f"Amplitude range: [0, {AMP_MAX}]")

    start_epoch     = 0
    optimizer_state = None
    scheduler_state = None

    if os.path.exists(CHECKPOINT_PATH):
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_epoch     = ckpt["epoch"]
        optimizer_state = ckpt.get("optimizer_state")
        scheduler_state = ckpt.get("scheduler_state")
        print(f"Resumed from checkpoint -- epoch {start_epoch}/{TARGET_EPOCHS}")
    else:
        print("No checkpoint found -- starting from scratch.")

    history = train(
        model,
        n_epochs=TARGET_EPOCHS,
        start_epoch=start_epoch,
        lr=5e-4,                 # aggressive: standard PINN range
        n_colloc=4096,
        w_pde=2.0,
        w_bc=1.0,
        w_fs=1.0,
        warmup_epochs=10000,     # shorter warmup, higher peak
        log_every=500,
        checkpoint_every=5000,
        checkpoint_path=CHECKPOINT_PATH,
        loss_log_path=LOSS_LOG_PATH,
        optimizer_state=optimizer_state,
        scheduler_state=scheduler_state,
    )

    # --- L-BFGS fine-tuning phase ---
    history_lbfgs = train_lbfgs(
        model,
        n_iters=LBFGS_ITERS,
        n_colloc=8192,
        w_pde=2.0,
        w_bc=1.0,
        w_fs=1.0,
        log_every=50,
        checkpoint_every=500,
        checkpoint_path=CHECKPOINT_PATH,
        loss_log_path=LOSS_LOG_PATH,
        base_epoch=TARGET_EPOCHS,
    )
    history = history + history_lbfgs

    # --- Inference test: amp=0 vs amp=0.03 ---
    print("\n--- Inference test (Re=300k, AoA=5deg) ---")
    xx = np.linspace(0.0, 1.0, 64)
    zz = np.linspace(-0.5, 0.5, 64)
    X, Z = np.meshgrid(xx, zz)
    for test_amp in [0.0, 0.01, 0.03]:
        u, v, p = predict(model, X.flatten(), Z.flatten(), Re=3e5, aoa_deg=5.0, amp=test_amp)
        print(f"  amp={test_amp:.2f}  u=[{u.min():.4f}, {u.max():.4f}]  "
              f"v=[{v.min():.4f}, {v.max():.4f}]  p=[{p.min():.4f}, {p.max():.4f}]")

    final_loss = history[-1] if history else float("nan")
    print(f"\nFinal loss: {final_loss:.6e}")

    with open("hale_sd7080_final_loss.txt", "w") as f:
        f.write(f"adam_epochs: {TARGET_EPOCHS}\n")
        f.write(f"lbfgs_iters: {LBFGS_ITERS}\n")
        f.write(f"final_loss: {final_loss:.8e}\n")
        f.write(f"airfoil: SD7080\n")
        f.write(f"n_actuators: {len(ACTUATOR_POSITIONS)}\n")
        f.write(f"amp_range: [0, {AMP_MAX}] mN/m\n")
        f.write(f"sigma: 0.015, z_reach: 0.0035, downstream: 0.06\n")

    torch.save({
        "epoch": TARGET_EPOCHS,
        "model_state": model.state_dict(),
        "actuator_positions": ACTUATOR_POSITIONS,
        "amp_max": AMP_MAX,
        "airfoil": "SD7080",
        "final_loss": final_loss,
    }, "hale_sd7080.pt")
    print("Model saved ->hale_sd7080.pt")

    # --- Performance sweep ---
    print("\nPerformance sweep ...")
    duty_cycles, drag_reduction_pct, power_watts = performance_sweep(
        model, Re=3e5, aoa_deg=5.0,
        duty_cycle_max=0.30, n_steps=10, amp_max=AMP_MAX,
        voltage=5000.0, current=0.05, frequency=5000.0, electrode_length=0.5,
    )
    plot_performance(duty_cycles, drag_reduction_pct, power_watts)
