"""
Inviscid reference solution: Hess-Smith panel method (constant-strength
source per panel + one constant vortex strength on all panels, Kutta
condition on the two trailing-edge panels).

Panels run TE -> lower surface -> LE -> upper surface -> TE (clockwise), so
the left normal of each panel points out of the body. Vortex strength is
positive clockwise, i.e. positive for positive lift: CL = 2 * gamma * perimeter
(Kutta-Joukowski, U = c = 1).
"""
import math
import numpy as np


def _panel_velocity(px, pz, x1, z1, x2, z2, self_mask):
    """Velocity at points (px, pz) [M,1] induced by panels (x1,z1)->(x2,z2)
    [1,N] with unit source strength (us, ws) and unit clockwise vortex
    strength (uv, wv), in global axes. Arrays are [M, N]."""
    L  = np.hypot(x2 - x1, z2 - z1)
    tx, tz = (x2 - x1) / L, (z2 - z1) / L          # panel tangent
    nx, nz = -tz, tx                               # left normal (outward)
    dx, dz = px - x1, pz - z1
    xl = dx * tx + dz * tz                         # local coordinates
    zl = dx * nx + dz * nz
    zl = np.where(self_mask, 0.0, zl)              # control point on its own panel
    r1sq = xl ** 2 + zl ** 2
    r2sq = (xl - L) ** 2 + zl ** 2
    th1 = np.arctan2(zl, xl)
    th2 = np.arctan2(zl, xl - L)
    dth = np.where(self_mask, math.pi, th2 - th1)  # outer-side limit on own panel
    lnr = np.log(r1sq / r2sq)

    # local velocities: source u' = ln(r1^2/r2^2)/4pi, w' = dth/2pi
    #                   vortex u' = dth/2pi,           w' = -ln(r1^2/r2^2)/4pi
    us_l, ws_l = lnr / (4 * math.pi), dth / (2 * math.pi)
    uv_l, wv_l = dth / (2 * math.pi), -lnr / (4 * math.pi)
    to_g = lambda ul, wl: (ul * tx + wl * nx, ul * tz + wl * nz)
    return to_g(us_l, ws_l), to_g(uv_l, wv_l)


def solve(x_nodes, z_nodes, aoa_deg: float):
    """Nodes ordered TE -> lower -> LE -> upper -> TE (closed). Returns
    dict with control-point x and Cp (in node order), CL from Kutta-Joukowski,
    and CL / CD from integrating Cp over the panels."""
    a = math.radians(aoa_deg)
    x1, z1, x2, z2 = x_nodes[:-1], z_nodes[:-1], x_nodes[1:], z_nodes[1:]
    n = len(x1)
    L = np.hypot(x2 - x1, z2 - z1)
    tx, tz = (x2 - x1) / L, (z2 - z1) / L
    nx, nz = -tz, tx
    xc, zc = 0.5 * (x1 + x2), 0.5 * (z1 + z2)

    self_mask = np.eye(n, dtype=bool)
    (us, ws), (uv, wv) = _panel_velocity(xc[:, None], zc[:, None],
                                         x1[None], z1[None], x2[None], z2[None],
                                         self_mask)
    An = us * nx[:, None] + ws * nz[:, None]       # normal vel. from sources
    Bn = (uv * nx[:, None] + wv * nz[:, None]).sum(axis=1)
    At = us * tx[:, None] + ws * tz[:, None]       # tangential vel. from sources
    Bt = (uv * tx[:, None] + wv * tz[:, None]).sum(axis=1)

    ua, wa = math.cos(a), math.sin(a)
    M = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    M[:n, :n], M[:n, n] = An, Bn
    rhs[:n] = -(ua * nx + wa * nz)
    # Kutta: tangential velocities on the first (lower TE) and last (upper TE)
    # panels are equal and opposite in the panel direction
    M[n, :n] = At[0] + At[-1]
    M[n, n] = Bt[0] + Bt[-1]
    rhs[n] = -((ua * tx[0] + wa * tz[0]) + (ua * tx[-1] + wa * tz[-1]))
    sol = np.linalg.solve(M, rhs)
    sigma, gamma = sol[:n], sol[n]

    Vt = At @ sigma + gamma * Bt + ua * tx + wa * tz
    Cp = 1.0 - Vt ** 2
    # pressure force on the body: -Cp n L; lift = component normal to freestream
    Fx, Fz = -(Cp * nx * L).sum(), -(Cp * nz * L).sum()
    return {
        "x": xc, "Cp": Cp,
        "CL_kj": 2.0 * gamma * L.sum(),
        "CL_panel": Fz * math.cos(a) - Fx * math.sin(a),
        "CD_panel": Fx * math.cos(a) + Fz * math.sin(a),
    }
