"""Far-field vortex BC, Wagner function and samplers. Run:  py -m pytest tests -s"""
import math
import numpy as np
import torch

import unsteady_pinn as up


def test_vortex_speed_and_signs():
    gamma = 0.4155
    for th in np.linspace(0, 2 * math.pi, 13):
        x = up.VORTEX_X0 + math.cos(th)
        z = up.VORTEX_Z0 + math.sin(th)
        u, v = up.vortex_induced(x, z, gamma)
        assert math.isclose(math.hypot(u, v), gamma / (2 * math.pi), rel_tol=1e-12)
    u_above, _ = up.vortex_induced(up.VORTEX_X0, up.VORTEX_Z0 + 1.0, gamma)
    _, v_down = up.vortex_induced(up.VORTEX_X0 + 1.0, up.VORTEX_Z0, gamma)
    print(f"\n  |u| at r=1 = gamma/(2 pi) = {gamma / (2 * math.pi):.5f}; "
          f"u above = {u_above:+.5f}, v downstream = {v_down:+.5f}")
    assert u_above > 0 and v_down < 0


def test_far_field_target_without_lift_is_freestream():
    a = math.radians(5.0)
    x, z, t = torch.rand(8, 1), torch.rand(8, 1), torch.rand(8, 1) * 9
    u, v, p = up.far_field_target(x, z, t, a, 0.0)
    assert torch.allclose(u, torch.full_like(u, math.cos(a)))
    assert torch.allclose(v, torch.full_like(v, math.sin(a)))
    assert torch.allclose(p, torch.zeros_like(p), atol=1e-7)


def test_wagner():
    phi0, phi11 = up.wagner_phi(0.0), up.wagner_phi(11.0)
    print(f"\n  Phi(0) = {phi0:.4f}, Phi(11) = {phi11:.4f} (t = 5.5), "
          f"Phi(18) = {up.wagner_phi(18.0):.4f} (t = 9)")
    assert math.isclose(phi0, 0.5, abs_tol=1e-12)
    assert 0.88 < phi11 < 0.89
    s = torch.tensor([0.0, 11.0, 18.0])
    assert torch.allclose(up.wagner_phi(s),
                          torch.tensor([up.wagner_phi(float(v)) for v in s]))


def test_stratified_sampler():
    n = 20_000
    x, z = up.sample_xz(n, 5.0)
    xn, zn = x.numpy().ravel(), z.numpy().ravel()
    assert len(xn) == n
    assert not up.is_inside_airfoil(xn, zn).any()
    assert (xn >= up.X_MIN).all() and (xn <= up.X_MAX).all()
    assert (zn >= up.Z_MIN).all() and (zn <= up.Z_MAX).all()
    n_wall = int(round(up.FRAC_WALL * n))
    n_near = int(round(up.FRAC_NEAR * n))
    n_wake = int(round(up.FRAC_WAKE * n))
    sl = np.s_[n_wall:n_wall + n_near]
    near = (xn[sl] >= -0.1) & (xn[sl] <= 1.2) & (np.abs(zn[sl]) <= 0.25)
    sl = np.s_[n_wall + n_near:n_wall + n_near + n_wake]
    wake = np.abs(zn[sl] - up.z_wake(xn[sl], math.radians(5.0)))
    assert near.all() and (wake < up.WAKE_HALF_WIDTH).all()


def _distance_to_surface(x, z):
    """Distance from points to the SD7080 polyline (dense surface sampling)."""
    xs = 0.5 * (1 - np.cos(np.linspace(0, math.pi, 4000)))
    sx = np.concatenate([xs, xs])
    sz = np.concatenate([up.sd7080_upper(xs), up.sd7080_lower(xs)])
    d = np.empty(len(x))
    for i in range(0, len(x), 500):
        dx = x[i:i + 500, None] - sx[None]
        dz = z[i:i + 500, None] - sz[None]
        d[i:i + 500] = np.sqrt(dx ** 2 + dz ** 2).min(axis=1)
    return d


def test_wall_layer():
    n = 20_000
    x, z = up._draw_outside(n, up._xz_wall_layer, math.radians(5.0))
    xn, zn = x.numpy().ravel(), z.numpy().ravel()
    d = _distance_to_surface(xn, zn)
    # d = WALL_LAYER u^2: median WALL_LAYER / 4, 50% within 0.0075c, max WALL_LAYER
    frac_in_bl = (d < 0.007).mean()
    print(f"\n  wall layer: median distance {np.median(d):.5f}c "
          f"(expected {up.WALL_LAYER / 4:.5f}), max {d.max():.5f}c, "
          f"{100 * frac_in_bl:.0f}% within 0.007c; "
          f"{100 * (zn > up.sd7080_upper(xn)).mean():.0f}% above the upper surface")
    assert d.max() < up.WALL_LAYER + 1e-3
    assert abs(np.median(d) - up.WALL_LAYER / 4) < 0.0015
    assert 0.40 < (zn > up.sd7080_upper(xn)).mean() < 0.60


def test_body_force_authority_isa20():
    """A_nd at ISA 20 km for 500 mN/m peak thrust, against the paper's values."""
    expected = {1.5e5: 23.71, 2.5e5: 8.54, 3.5e5: 4.35, 4.5e5: 2.63}
    print()
    for Re, ref in expected.items():
        a_nd = up.BurstBodyForce(anchor_Re=Re).A_nd
        print(f"  Re {Re/1e3:.0f}k: A_nd = {a_nd:.3f}  (expected {ref}, "
              f"{100 * (a_nd / ref - 1):+.2f}%)")
        assert abs(a_nd / ref - 1) < 0.005
    sea = up.BurstBodyForce(4.5e5, rho=up.steady.RHO_AIR, nu=up.steady.NU_AIR).A_nd
    print(f"  sea level at 450k: A_nd = {sea:.2f} ({sea / expected[4.5e5]:.2f}x)")
    assert abs(sea / expected[4.5e5] - 8.25) < 0.05


def test_wall_sampler_full_chord_le_clustered():
    x, z, *_ = up.sample_wall(20_000)
    xn = x.cpu().numpy().ravel()
    assert xn.min() >= 0.0 and xn.max() <= 1.0
    # x = 1 - cos(pi b / 2): median 1 - cos(pi/4) = 0.293, 10% of points below 0.0123
    assert abs(np.median(xn) - (1 - math.cos(math.pi / 4))) < 0.02
    assert xn.min() < 1e-3


def test_boundary_budget_and_targets():
    n = 6144
    bc = up.sample_boundary(n, 5.0, 0.831)
    n_ff, n_out = len(bc["x_ff"]), len(bc["x_out"])
    assert n_ff + n_out == n
    x_ff, z_ff = bc["x_ff"].cpu().numpy().ravel(), bc["z_ff"].cpu().numpy().ravel()
    on_edge = (np.isclose(z_ff, up.Z_MIN) | np.isclose(z_ff, up.Z_MAX)
               | np.isclose(x_ff, up.X_MIN))
    assert on_edge.all()
    assert np.allclose(bc["x_out"].cpu().numpy(), up.X_MAX)
    frac_wake = 1 - bc["keep_p_out"].float().mean().item()
    print(f"\n  BC split: far field {n_ff}, outflow {n_out} "
          f"({100 * frac_wake:.1f}% of outflow in wake band, no p target)")
    # top boundary above the vortex: u > cos a
    top = np.isclose(z_ff, up.Z_MAX)
    assert (bc["u_ff"].cpu().numpy().ravel()[top] > math.cos(math.radians(5))).all()
