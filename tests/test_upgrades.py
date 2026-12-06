"""Ablation round-2 upgrades: smooth geometry, SIREN init, causal weights,
wall distance / BL feature, RAD sampling.  Run:  py -m pytest tests -s"""
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import splev

import unsteady_pinn as up

s = up.steady


def _turning_deg(cx, cz):
    d = np.stack([np.diff(cx), np.diff(cz)], 1)
    a = np.arctan2(d[:, 1], d[:, 0])
    return np.degrees(np.abs((np.diff(a) + math.pi) % (2 * math.pi) - math.pi))


# ---------------------------------------------------------------------------
# 0. Geometry
# ---------------------------------------------------------------------------
def test_smooth_geometry():
    assert s.GEOMETRY == "smooth"
    G = s.SMOOTH
    ux, uz = s._SD7080_UPPER_X, s._SD7080_UPPER_Z
    lx, lz = s._SD7080_LOWER_X, s._SD7080_LOWER_Z
    # The spline passes through all 62 UIUC points (the LE point is listed on
    # both surfaces and is one knot).
    cx, cz = np.concatenate([ux, lx[1:]]), np.concatenate([uz, lz[1:]])
    sx, sz = splev(G["u"], G["tck"])
    err_curve = max(np.abs(sx - cx).max(), np.abs(sz - cz).max())
    # Through sd7080_upper / sd7080_lower: the spline's own LE (min x) is a
    # hair past the UIUC LE point, so that point belongs to the upper side;
    # the other 61 are reproduced on their own side.
    err_u = np.abs(s.sd7080_upper(ux) - uz).max()
    err_l = np.abs(s.sd7080_lower(lx[1:]) - lz[1:]).max()
    le_lower = s.sd7080_lower(lx[:1])[0] - lz[0]
    turn = _turning_deg(G["cx"], G["cz"])
    k = int(turn.argmax())
    s.GEOMETRY = "linear"
    try:
        px, pz = s.airfoil_polyline()
        tl = _turning_deg(px[:-1], pz[:-1])
        k03 = int(np.argmin(np.abs(px[1:-2] - 0.00322)))
        kink_003 = tl[k03]
    finally:
        s.GEOMETRY = "smooth"
    print(f"\n  smooth: {len(G['cx'])} contour points; spline through UIUC points to "
          f"{err_curve:.1e}; sd7080_upper {err_u:.1e} (32 pts), sd7080_lower {err_l:.1e} "
          f"(29 pts); spline LE x = {G['x_u'][0]:.3e} (UIUC LE 3.0e-5), lower(3e-5) - "
          f"0.00061 = {le_lower:+.2e}")
    print(f"  max turning angle between dense segments {turn.max():.2f} deg at x = "
          f"{G['cx'][k + 1]:.4f}  (linear: {kink_003:.1f} deg at x = 0.00322)")
    assert err_curve < 1e-12 and err_u < 1e-12 and err_l < 1e-12
    assert G["x_u"][0] < ux[-1]
    assert turn.max() < 5.0


def test_geometry_switch_and_loader_default():
    s.GEOMETRY = "linear"
    try:
        assert s.sd7080_upper(np.array([0.5]))[0] == np.interp(0.5, s.SD7080_UPPER_X, s.SD7080_UPPER_Z)
    finally:
        s.GEOMETRY = "smooth"
    up.model_from_config(None, 450e3)          # pre-ablation checkpoint -> linear
    try:
        assert s.GEOMETRY == "linear"
    finally:
        s.GEOMETRY = "smooth"


# ---------------------------------------------------------------------------
# 1. SIREN initialisation and input scaling
# ---------------------------------------------------------------------------
def test_siren_init_statistics():
    torch.manual_seed(0)
    for omega0 in (30.0, 10.0):
        m = up.UnsteadyPINN(up.BurstBodyForce(450e3), siren_init=True, omega0=omega0)
        lins = [l for l in m.net if isinstance(l, nn.Linear)]
        acts = [l for l in m.net if isinstance(l, up.SinAct)]
        assert all(a.omega == omega0 for a in acts) and len(acts) == len(lins) - 1
        for i, l in enumerate(lins):
            fan_in = l.weight.shape[1]
            bound = 1.0 / fan_in if i == 0 else math.sqrt(6.0 / fan_in) / omega0
            W = l.weight.detach()
            assert W.abs().max() <= bound
            assert W.abs().max() > 0.95 * bound                 # fills the range
            assert abs(W.std().item() / (bound / math.sqrt(3)) - 1) < 0.1   # uniform
            assert l.bias.abs().max() <= 1.0 / math.sqrt(fan_in)       # PyTorch default
        # pre-activations omega0 (W h + b) stay O(1) through the depth
        h = torch.empty(20000, 5).uniform_(-1, 1)
        stds = []
        with torch.no_grad():
            for l, a in zip(lins[:-1], acts):
                z = omega0 * l(h)
                stds.append(z.std().item())
                h = torch.sin(z)
        print(f"\n  SIREN omega0 = {omega0:g}: first W bound 1/5, hidden "
              f"{math.sqrt(6 / 160) / omega0:.2e}; pre-activation std by layer "
              + " ".join(f"{v:.2f}" for v in stds))
        assert all(0.3 < v < 3.0 for v in stds[1:])
    xav = up.UnsteadyPINN(up.BurstBodyForce(450e3))
    assert all(float(l.bias.abs().max()) == 0.0 for l in xav.net if isinstance(l, nn.Linear))


def test_inputs_in_unit_box():
    m = up.UnsteadyPINN(up.BurstBodyForce(450e3), siren_init=True, bl_stretch=True)
    X = torch.tensor([up.X_MIN, up.X_MAX, up.X_MIN, up.X_MAX, 0.0, 1.0]).reshape(-1, 1)
    Z = torch.tensor([up.Z_MIN, up.Z_MAX, up.Z_MAX, up.Z_MIN, 0.0, 0.0]).reshape(-1, 1)
    T = torch.tensor([up.T_MIN, up.T_MAX, 0.0, 9.0, 4.5, 4.5]).reshape(-1, 1)
    F = torch.tensor([up.F_PLUS_MIN, up.F_PLUS_MAX] * 3).reshape(-1, 1)
    D = torch.tensor([up.DC_MIN, up.DC_MAX] * 3).reshape(-1, 1)
    f = m.features(X, Z, T, up.normalise_F(F), up.normalise_DC(D))
    assert f.shape[1] == 6
    assert float(f.abs().max()) <= 1.0 + 1e-6
    assert torch.allclose(f[:2, [0, 1, 3, 4, 5]].abs(), torch.ones(2, 5))


# ---------------------------------------------------------------------------
# 2. Causal weights
# ---------------------------------------------------------------------------
def test_causal_weights():
    torch.manual_seed(0)
    t = torch.rand(4000, 1) * up.T_MAX
    sq = (0.1 + torch.rand(4000, 1)).requires_grad_(True)
    loss, w = up.causal_pde_loss(sq * 1.0, t, 16, 1.0)
    assert w.shape == (16,) and not w.requires_grad and w.grad_fn is None
    assert float(w[0]) == 1.0
    assert bool((w[1:] <= w[:-1]).all())
    loss.backward()
    # d loss / d sq_i = w_k / (16 n_k): the weights pass no gradient
    k = (t[:, 0] / up.T_MAX * 16).long().clamp(0, 15)
    n_k = torch.bincount(k, minlength=16).float()
    expect = (w[k] / (16 * n_k[k])).reshape(-1, 1)
    assert torch.allclose(sq.grad, expect, rtol=1e-5, atol=1e-9)
    print(f"\n  causal w (eps 1, L ~ 0.6 per chunk): " + " ".join(f"{v:.2g}" for v in w))


# ---------------------------------------------------------------------------
# 3. Wall distance and eta_bl
# ---------------------------------------------------------------------------
def _brute_distance(px, pz, cx, cz):
    ax, az = cx[:-1], cz[:-1]
    bx, bz = np.diff(cx), np.diff(cz)
    l2 = bx * bx + bz * bz
    keep = l2 > 0
    ax, az, bx, bz, l2 = ax[keep], az[keep], bx[keep], bz[keep], l2[keep]
    out = np.empty(len(px))
    for i, (x, z) in enumerate(zip(px, pz)):
        sproj = np.clip(((x - ax) * bx + (z - az) * bz) / l2, 0, 1)
        out[i] = np.sqrt(((x - ax - sproj * bx) ** 2 + (z - az - sproj * bz) ** 2).min())
    return out


def test_wall_distance_matches_bruteforce():
    rng = np.random.default_rng(0)
    px = np.concatenate([rng.uniform(up.X_MIN, up.X_MAX, 800), rng.uniform(-0.02, 1.02, 200)])
    pz = np.concatenate([rng.uniform(up.Z_MIN, up.Z_MAX, 800), rng.uniform(-0.05, 0.1, 200)])
    ref = _brute_distance(px, pz, *s.airfoil_polyline())
    d64 = up.wall_distance(torch.tensor(px).reshape(-1, 1), torch.tensor(pz).reshape(-1, 1),
                           chunk=128).numpy().ravel()
    d32 = up.wall_distance(torch.tensor(px, dtype=torch.float32).reshape(-1, 1),
                           torch.tensor(pz, dtype=torch.float32).reshape(-1, 1)).numpy().ravel()
    # |grad d| = 1 (distance function), via autograd
    X = torch.tensor(px[:200]).reshape(-1, 1).requires_grad_(True)
    Z = torch.tensor(pz[:200]).reshape(-1, 1).requires_grad_(True)
    d = up.wall_distance(X, Z)
    gx, gz = torch.autograd.grad(d.sum(), [X, Z])
    gnorm = torch.sqrt(gx ** 2 + gz ** 2)
    print(f"\n  wall distance vs brute force (1000 pts): float64 {np.abs(d64 - ref).max():.1e}, "
          f"float32 {np.abs(d32 - ref).max():.1e}; | |grad d| - 1 | max "
          f"{float((gnorm - 1).abs().max()):.1e}")
    assert np.abs(d64 - ref).max() < 1e-6 and np.abs(d32 - ref).max() < 1e-6
    assert float((gnorm - 1).abs().max()) < 1e-9


def test_eta_bl_range():
    torch.manual_seed(0)
    x, z = up.sample_xz(20000, 5.0)
    cx = torch.tensor([up.X_MIN, up.X_MAX, up.X_MIN, up.X_MAX]).reshape(-1, 1)
    cz = torch.tensor([up.Z_MIN, up.Z_MIN, up.Z_MAX, up.Z_MAX]).reshape(-1, 1)
    xw = torch.linspace(float(s.SMOOTH["x_u"][0]), 1, 101).reshape(-1, 1)   # on the surface
    zw = torch.tensor(s.sd7080_upper(xw.numpy().ravel()), dtype=torch.float32).reshape(-1, 1)
    e = up.eta_bl_feature(torch.cat([x, cx, xw]), torch.cat([z, cz, zw]))
    print(f"\n  eta_bl over 20,000 samples + corners + wall: [{float(e.min()):+.4f}, "
          f"{float(e.max()):+.4f}]; wall {float(e[-101:].abs().add(-1).abs().max()):.1e} from -1; "
          f"d_max = {up._max_wall_distance():.4f}")
    assert float(e.min()) >= -1.0 and float(e.max()) <= 1.0
    assert float(e[-101:].max()) < -0.99


# ---------------------------------------------------------------------------
# 4. RAD
# ---------------------------------------------------------------------------
def test_rad_resampling():
    torch.manual_seed(0)
    dev = up.DEVICE
    n = 100_000
    x = torch.empty(n, 1, device=dev).uniform_(up.X_MIN, up.X_MAX)
    z = torch.empty(n, 1, device=dev).uniform_(up.Z_MIN, up.Z_MAX)
    t = torch.empty(n, 1, device=dev).uniform_(up.T_MIN, up.T_MAX)
    F = torch.empty(n, 1, device=dev).uniform_(up.F_PLUS_MIN, up.F_PLUS_MAX)
    DC = torch.empty(n, 1, device=dev).uniform_(up.DC_MIN, up.DC_MAX)
    r = 0.01 + 10.0 * torch.exp(-((x - 0.5) ** 2 + z ** 2) / 0.02)   # hot spot
    rad = up.RADSampler(5.0, up.TrainOpts(rad=True))
    rad.set_pool(x, z, t, F, DC, r)
    out = rad.draw(1536)
    assert len(out) == 7 and all(a.shape == (1536, 1) for a in out)
    assert out[0].requires_grad and out[1].requires_grad and out[2].requires_grad
    hot = r.reshape(-1) > 1.0
    pool_hot = float(hot.float().mean())
    expect = float(rad.p[hot].sum())
    idx = torch.multinomial(rad.p, 20000, replacement=True)       # the distribution itself
    frac_p = float(hot[idx].float().mean())
    xd, zd = out[0].detach(), out[1].detach()                     # one actual RAD draw
    frac_draw = float((0.01 + 10.0 * torch.exp(-((xd - 0.5) ** 2 + zd ** 2) / 0.02) > 1.0)
                      .float().mean())
    print(f"\n  RAD: hot spot (r > 1) is {100 * pool_hot:.1f}% of the pool; p puts "
          f"{100 * expect:.1f}% of the mass there (sampled {100 * frac_p:.1f}%); one draw of "
          f"1536 without replacement: {100 * frac_draw:.1f}%")
    assert abs(frac_p - expect) < 0.02
    assert frac_draw > 5 * pool_hot
    # sample_points: int_mult x n_colloc interior points, half of them from RAD
    pts = up.sample_points(512, 5.0, 0.83, int_mult=3, rad=rad)
    assert pts["int"][0].shape[0] == 3 * 512 and pts["wall"][0].shape[0] == 512
    sh = rad.region_shares()
    assert abs(sum(sh[f"rad_share_{k}"] for k in up.REGION_NAMES) - 1) < 1e-5
