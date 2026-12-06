"""
wind_axis_pressure_forces against an inviscid panel solution on the SD7080:
true pressure drag is 0 (d'Alembert) and the lift is known from the
circulation. Run:  py -m pytest tests -s
"""
import math
import numpy as np
import pytest

import unsteady_pinn as up
from panel import solve

# The PINN geometry (sd7080_upper/lower) is piecewise-linear between the UIUC
# points, so panels are placed on those segments, each split into K_SUB equal
# panels: the panel body is then exactly the PINN body. K_SUB = 16 (960 panels)
# converges the panel drag to |CD| < 2e-4 and CL to 0.1% of K_SUB = 32.
# (Cosine-spaced panels on this geometry put micron-long panels at the LE
# and become ill-conditioned above ~400 per side.)
K_SUB = 16
# Smooth geometry (default since pilot/upgrades): panels on the spline itself,
# uniform in the spline parameter, N_SMOOTH per side (800 per side: panel CL
# within 0.1% of the 858-node dense contour, |CD_panel| < 3e-4).
N_SMOOTH = 800


def sd7080_nodes(k: int = K_SUB):
    """TE -> lower -> LE -> upper -> TE on the UIUC segments, k panels each."""
    st = up.steady

    def split(x, z):
        f = np.linspace(0.0, 1.0, k, endpoint=False)
        xs = [x[i] + f * (x[i + 1] - x[i]) for i in range(len(x) - 1)] + [x[-1:]]
        zs = [z[i] + f * (z[i + 1] - z[i]) for i in range(len(z) - 1)] + [z[-1:]]
        return np.concatenate(xs), np.concatenate(zs)

    xl, zl = split(st.SD7080_LOWER_X[::-1], st.SD7080_LOWER_Z[::-1])   # TE -> LE
    xu, zu = split(st.SD7080_UPPER_X, st.SD7080_UPPER_Z)               # LE -> TE
    return np.concatenate([xl, xu[1:]]), np.concatenate([zl, zu[1:]])  # LE shared


def smooth_nodes(n: int = N_SMOOTH):
    """TE -> lower -> LE -> upper -> TE on the smooth spline, n panels per side."""
    from scipy.interpolate import splev
    G = up.steady.SMOOTH
    p = np.concatenate([np.linspace(1.0, G["u_le"], n + 1),
                        np.linspace(G["u_le"], 0.0, n + 1)[1:]])
    x, z = splev(p, G["tck"])
    return np.asarray(x), np.asarray(z)


def nodes(geometry: str):
    return sd7080_nodes() if geometry == "linear" else smooth_nodes()


def split_surfaces(sol, geometry: str = "linear"):
    """Control points on the upper / lower surface, each sorted by x."""
    n_lower = ((len(up.steady.SD7080_LOWER_X) - 1) * K_SUB if geometry == "linear"
               else N_SMOOTH)
    upper = np.arange(len(sol["x"])) >= n_lower
    return ((sol["x"][upper], sol["Cp"][upper]),
            (sol["x"][~upper][::-1], sol["Cp"][~upper][::-1]))


@pytest.fixture
def geometry(request):
    old = up.steady.GEOMETRY
    up.steady.GEOMETRY = request.param
    yield request.param
    up.steady.GEOMETRY = old


@pytest.mark.parametrize("geometry", ["linear", "smooth"], indirect=True)
@pytest.mark.parametrize("aoa_deg", [5.0, 8.0])
def test_panel_forces_through_wind_axis_projection(aoa_deg, geometry):
    sol = solve(*nodes(geometry), aoa_deg)
    (xu, cpu), (xl, cpl) = split_surfaces(sol, geometry)
    xs, _, _, dzu, dzl = up.surface_stations()
    Cp_u = np.interp(xs, xu, cpu)
    Cp_l = np.interp(xs, xl, cpl)
    cd, cl = up.wind_axis_pressure_forces(Cp_u, Cp_l, xs, dzu, dzl,
                                          math.radians(aoa_deg), np.trapezoid)
    rel = (cl - sol["CL_kj"]) / sol["CL_kj"]
    print(f"\n  AoA {aoa_deg:.0f} deg: panel CL (Kutta-Joukowski) = {sol['CL_kj']:.4f}, "
          f"panel CL (Cp on panels) = {sol['CL_panel']:.4f}, "
          f"panel CD = {sol['CD_panel']:+.5f}")
    print(f"  wind_axis_pressure_forces on {len(xs)} stations: "
          f"Cl_p = {cl:.4f} ({100 * rel:+.2f}% vs KJ), Cd_p = {cd:+.5f}")
    assert abs(cd) < 0.002
    assert abs(rel) < 0.02


@pytest.mark.parametrize("geometry", ["linear"], indirect=True)
def test_old_chordwise_metric_is_not_drag(geometry):
    """The pre-patch quantity (-Ca, x in [0.005, 0.995]) is ~CL sin(a), not 0."""
    sol = solve(*sd7080_nodes(), 5.0)
    (xu, cpu), (xl, cpl) = split_surfaces(sol)
    xo = np.linspace(0.005, 0.995, 256)
    Cp_u = np.interp(xo, xu, cpu)
    Cp_l = np.interp(xo, xl, cpl)
    old = (np.trapezoid(-Cp_u * np.gradient(up.sd7080_upper(xo), xo), xo)
           + np.trapezoid(Cp_l * np.gradient(up.sd7080_lower(xo), xo), xo))
    print(f"\n  old metric at 5 deg = {old:+.4f}  (CL sin a = "
          f"{sol['CL_kj'] * math.sin(math.radians(5)):.4f})")
    assert old > 0.03
