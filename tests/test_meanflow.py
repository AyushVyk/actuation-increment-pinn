"""Mean-flow PINN (pilot/meanflow): held-out guard, force, metrics."""
import json
import math
import os

import numpy as np
import pytest
import torch

import unsteady_pinn as up
import meanflow as mf

DATA = mf.DATA_DEFAULT
have_data = pytest.mark.skipif(not os.path.exists(DATA), reason="mean-flow data not unpacked")


@pytest.fixture(autouse=True)
def smooth_geometry():
    old = up.steady.GEOMETRY
    up.steady.GEOMETRY = "smooth"
    yield
    up.steady.GEOMETRY = old


# T1 -------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["dc010_Um", "dc010_pm", "dc010_R", "dc010_cells", "dc010_x"])
def test_t1_heldout_keys_refused(key):
    with pytest.raises(AssertionError, match="held out"):
        mf.assert_training_key(key, DATA)


@pytest.mark.parametrize("name", ["meanflow_VALIDATION_ONLY.npz",
                                  "cfd_450k_a5_F1_DC010_fields_VALIDATION_ONLY.npz"])
def test_t1_validation_files_refused(name):
    with pytest.raises(AssertionError, match="VALIDATION_ONLY"):
        mf.load_training(os.path.join("anywhere", name))


@have_data
def test_t1_training_data_has_no_heldout(monkeypatch):
    seen = []
    real = mf.assert_training_key

    def spy(key, path="", split=None):
        seen.append(key)
        return real(key, path, split)

    monkeypatch.setattr(mf, "assert_training_key", spy)
    d = mf.load_training(DATA)
    assert set(d["cases"]) == {"base", "dc005"}
    assert not any(k.startswith("dc010") for k in seen if k)
    assert "dc010" not in mf.TRAIN_CASES


# T2 -------------------------------------------------------------------------
def test_t2_gate_mean_matches_reference():
    ref = {0.02: 0.021546818776376733, 0.05: 0.0466536731266294,
           0.075: 0.07381160323503971, 0.1: 0.09955375481516655}
    g = mf.gate_mean(list(ref))
    for (dc, r), v in zip(ref.items(), g):
        assert abs(v - r) < 1e-4 * r, (dc, v, r)
    D = torch.tensor([[0.0], [0.02], [0.05], [0.075], [0.1]], device=up.DEVICE)
    gt = mf.gate_mean_torch(D).cpu().numpy().ravel()
    assert np.allclose(gt[1:], list(ref.values()), rtol=1e-3) and gt[0] == 0.0


def test_t2_thrust_coefficient():
    ct = mf.thrust_coefficient(0.05)
    print(f"\n  C_T(f_bar, DC 0.05) = {ct:.6f} vs {mf.C_T_REF} ({100 * (ct / mf.C_T_REF - 1):+.2f}%)")
    assert abs(ct / mf.C_T_REF - 1) < 0.02


def test_t2_fbar_zero_at_dc0():
    x = torch.linspace(0.0, 0.8, 500, device=up.DEVICE).reshape(-1, 1)
    z = torch.tensor(up.sd7080_upper(x.cpu().numpy().ravel()) + 0.001, dtype=torch.float32,
                     device=up.DEVICE).reshape(-1, 1)
    fx, fz = mf.f_bar(x, z, torch.zeros_like(x))
    assert float(fx.abs().max()) == 0.0 and float(fz.abs().max()) == 0.0
    fx, _ = mf.f_bar(x, z, torch.full_like(x, 0.05))
    assert float(fx.abs().max()) > 0


# T4 -------------------------------------------------------------------------
def test_t4_freestream_metrics():
    class Uniform(torch.nn.Module):
        def forward(self, x, z, DC):
            one = torch.ones_like(x)
            return mf.CA * one, mf.SA * one, 0 * one, 0 * one, 0 * one, 0 * one
    m = mf.net_metrics(Uniform(), 0.05)
    print(f"\n  uniform freestream: {m}")
    for k in ("Cd_wake15", "Cd_wake20", "Cl_p", "Cd_p"):
        assert abs(m[k]) < 1e-6           # float32 network evaluation: 1 - (c^2 + s^2) ~ 6e-8
    eta, lx, lz = mf.wake_line(1.5)
    F = mf.net_eval(Uniform(), lx, lz, 0.0)
    assert np.allclose(2 * F[:, 2], 0.0)


def test_t4_gaussian_wake_with_stresses():
    A, B, s = 0.3, 0.02, 0.05
    eta, lx, lz = mf.wake_line(1.5)
    g = np.exp(-eta ** 2 / (2 * s ** 2))
    us = 1 - A * g
    Rss = B * g                       # put it all in uu along the freestream
    F = np.zeros((len(eta), 6))
    F[:, 0], F[:, 1] = us * mf.CA, us * mf.SA
    F[:, 3], F[:, 4], F[:, 5] = Rss * mf.CA ** 2, Rss * mf.CA * mf.SA, Rss * mf.SA ** 2
    # R_ss = uu c^2 + 2 uw c s + ww s^2 = B g (c^4 + 2 c^2 s^2 + s^4) = B g
    cd = mf.cd_wake(eta, F)
    exact = 2 * (A * s * math.sqrt(2 * math.pi) - A ** 2 * s * math.sqrt(math.pi)
                 - B * s * math.sqrt(2 * math.pi))
    print(f"\n  Gaussian wake with stresses: {cd:.9f} vs analytic {exact:.9f}")
    assert abs(cd - exact) < 1e-6


# T5 -------------------------------------------------------------------------
@have_data
def test_t5_cfd_means_reproduce_reference():
    ref = json.load(open(mf.reference_path(DATA)))
    d = mf.load_training(DATA)
    se = ref["block_SE_9_14_dc005"]
    out = {}
    for case in ("base", "dc005"):
        f = mf.CellField(d["x"], d["z"], d["cases"][case]["Y"])
        out[case] = f.metrics()
    print()
    worst = {}
    for case in out:
        for k, v in out[case].items():
            r = ref[case][k]
            print(f"  {case:6s} {k:10s} from means {v:+.6f}  reference {r:+.6f}  diff {v - r:+.6f}")
    for k in ("Cl_p", "Cd_p", "Cd_wake15"):
        for case in out:
            worst[(case, k)] = abs(out[case][k] - ref[case][k]) / se[k]
    # the change dc005 - base (what the PINN is judged on)
    for k in ("Cl_p", "Cd_p", "Cd_wake15"):
        dd = (out["dc005"][k] - out["base"][k]) - ref["delta_dc005"][k]
        print(f"  delta {k:10s} diff {dd:+.6f} (SE {se[k]})")
        assert abs(dd) < se[k]
    # Cd_f: absolute values are ~29% high (nearest-cell nu u_t / d on the PINN surface vs
    # OpenFOAM's wall-face gradient on the mesh surface); the change must still match
    dcf = (out["dc005"]["Cd_f"] - out["base"]["Cd_f"]) / ref["delta_dc005"]["Cd_f"]
    print(f"  delta Cd_f ratio means / reference {dcf:.3f}")
    assert abs(dcf - 1) < 0.2
    print("  |abs diff| / SE:", {f"{c} {k}": round(v, 2) for (c, k), v in worst.items()})
    for (c, k), v in worst.items():
        if k == "Cd_wake15":
            assert v < 1.0, (c, k, v)


# B: difference residual ------------------------------------------------------
def _pts(n=512, seed=0):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.0, 0.6, n)
    zs = up.sd7080_upper(xs) + rng.uniform(1e-3, 2e-2, n)
    x = mf.T(xs).requires_grad_(True)
    z = mf.T(zs).requires_grad_(True)
    return x, z


def test_b_diff_residual_zero_at_dc0():
    net = mf.MeanNet(n_hidden=2, n_neurons=32).to(up.DEVICE)
    x, z = _pts()
    (dx, dz, dc), _ = mf.diff_residuals(net, x, z, torch.zeros_like(x))
    assert float(dx.abs().max()) == 0.0
    assert float(dz.abs().max()) == 0.0
    assert float(dc.abs().max()) == 0.0


def test_b_diff_residual_is_minus_force_without_dc_dependence():
    net = mf.MeanNet(n_hidden=2, n_neurons=32).to(up.DEVICE)
    with torch.no_grad():
        net.hidden[0].weight[:, 2] = 0.0         # q no longer depends on DC
    x, z = _pts()
    DC = mf.T(np.random.default_rng(1).uniform(0.01, 0.10, x.shape[0]))
    (dx, dz, dc), _ = mf.diff_residuals(net, x, z, DC)
    fx, fz = mf.f_bar(x, z, DC)
    assert float(fx.abs().max()) > 0             # the points see the force
    assert torch.allclose(dx, -fx, rtol=0, atol=1e-6 * float(fx.abs().max()))
    assert torch.allclose(dz, -fz, rtol=0, atol=1e-6 * float(fz.abs().max()) + 1e-12)
    assert float(dc.abs().max()) == 0.0


def test_b_validation_split_fixed_and_disjoint():
    a, b = mf.val_split(1000, 0.1), mf.val_split(1000, 0.1)
    assert a.sum() == 100 and (a == b).all()


# Amendment 1: quadratic-in-DC structure (C2) ---------------------------------
def _quad_net(seed=0):
    net = mf.MeanNet(n_hidden=2, n_neurons=32, seed=seed, structure="quad").to(up.DEVICE)
    with torch.no_grad():                     # non-trivial N1, N2 (their output weights start small)
        net.out.weight.mul_(5.0)
        net.out.bias.uniform_(-0.5, 0.5)
    return net


def test_c2_quad_has_no_dc_input():
    net = _quad_net()
    assert net.hidden[0].weight.shape[1] == 2 and net.out.weight.shape[0] == 18


def test_c2_quad_q_at_dc0_is_N0_exactly():
    net = _quad_net()
    x, z = _pts(300)
    with torch.no_grad():
        N0, _, _ = net.parts(x, z)
        q = torch.cat(net(x, z, torch.zeros_like(x)), 1)
    assert torch.equal(q, N0)


def test_c2_quad_is_quadratic_in_s():
    net = _quad_net()
    x, z = _pts(300)
    with torch.no_grad():
        N0, N1, N2 = net.parts(x, z)
        assert float(N1.abs().max()) > 1e-3 and float(N2.abs().max()) > 1e-3
        for dc in (0.02, 0.05, 0.075):
            s = dc / mf.DC_MAX
            q = torch.cat(net(x, z, torch.full_like(x, dc)), 1)
            assert torch.allclose(q, N0 + s * N1 + s ** 2 * N2, rtol=0, atol=1e-6)
        # three DC values determine the quadratic: second difference matches 2 N2 h^2
        D = lambda dc: torch.cat(net(x, z, torch.full_like(x, dc)), 1)
        h = 0.03 / mf.DC_MAX
        d2 = D(0.07) - 2 * D(0.04) + D(0.01)
        assert torch.allclose(d2, 2 * N2 * h ** 2, rtol=0, atol=1e-5)


def test_c2_quad_residual_autograd_through_q_in_dc():
    """The PDE operator is built by autograd through q at any DC: its derivative in DC
    (autograd) matches a central finite difference on 100 points (float64)."""
    net = _quad_net().double()
    rng = np.random.default_rng(3)
    xs = rng.uniform(0.0, 0.6, 100)
    zs = up.sd7080_upper(xs) + rng.uniform(1e-3, 2e-2, 100)
    dev = up.DEVICE
    X = lambda a: torch.tensor(a, dtype=torch.float64, device=dev).reshape(-1, 1)
    DC0 = rng.uniform(0.01, 0.09, 100)
    x, z = X(xs).requires_grad_(True), X(zs).requires_grad_(True)
    D = X(DC0).requires_grad_(True)
    Mx, Mz, c = mf.operator(net, x, z, D)
    grads = [torch.autograd.grad(v.sum(), D, retain_graph=True)[0] for v in (Mx, Mz, c)]
    h = 1e-5
    for k, g in enumerate(grads):
        xp, zp = X(xs).requires_grad_(True), X(zs).requires_grad_(True)
        vp = mf.operator(net, xp, zp, X(DC0 + h))[k]
        xm, zm = X(xs).requires_grad_(True), X(zs).requires_grad_(True)
        vm = mf.operator(net, xm, zm, X(DC0 - h))[k]
        fd = ((vp - vm) / (2 * h)).detach()
        assert float(g.abs().max()) > 0
        assert torch.allclose(g.detach(), fd, rtol=1e-5, atol=1e-6 * float(fd.abs().max())), k


def test_c2_quad_trainer_terms_finite():
    """dc_mix general rule (2 training DC values: thirds), positivity term present."""
    class D:  # minimal two-case data set
        pass
    rng = np.random.default_rng(0)
    n = 400
    xs = rng.uniform(-0.9, 2.4, n); zs = rng.uniform(-0.9, 0.9, n)
    keep = ~np.asarray(up.is_inside_airfoil(xs, zs), dtype=bool)
    xs, zs = xs[keep], zs[keep]
    n = len(xs)
    s = np.linspace(0, 1, 11)
    lines = {nm: (s, np.tile([mf.CA, mf.SA, 0.0], (11, 1))) for nm in ("inflow", "top", "bottom")}
    data = {"path": "synthetic", "x": xs, "z": zs, "area": np.ones(n), "zone": np.zeros(n, int),
            "cases": {"base": {"dc": 0.0, "Y": rng.normal(size=(n, 6)) * 0.01},
                      "dc005": {"dc": 0.05, "Y": rng.normal(size=(n, 6)) * 0.01}},
            "lines": {"base": lines, "dc005": lines}, "std": np.full(6, 0.01)}
    tr = mf.Trainer(data, n_hidden=2, n_neurons=32, structure="quad")
    DC = tr.dc_mix(4096)
    assert (DC == 0).sum() == 1365 and (DC == 0.05).sum() == 1365
    st = {}
    loss = tr.loss(st)
    assert torch.isfinite(loss) and "pos" in st and "dR" in st


# E2 test-DC guard (as T1 for DC 0.10) ----------------------------------------
@pytest.mark.parametrize("key", ["dc002_Um", "dc002_pm", "dc002_R", "dc0075_Um", "dc0075_R", "dc0075_pm"])
def test_e2_test_dc_keys_refused(key):
    with pytest.raises(AssertionError, match="E2 test case"):
        mf.assert_training_key(key, "meanflow_final_20_40.npz")


# Final data ([20, 40]): the T1 guard on the E2 and E1 splits ---------------------
FINAL = os.path.join(mf.DATA_DIR, "final", "meanflow_final_20_40.npz")
have_final = pytest.mark.skipif(not os.path.exists(FINAL), reason="final data not unpacked")


@pytest.mark.parametrize("key", ["f033dc005_Um", "f3dc005_R"])
def test_final_fplus_keys_refused(key):
    with pytest.raises(AssertionError, match=r"F\+ check"):
        mf.assert_training_key(key, FINAL, "e2")


def test_final_dc010_only_in_e2():
    mf.assert_training_key("dc010_Um", FINAL, "e2")
    for split in ("e1", None):
        with pytest.raises(AssertionError, match="held out"):
            mf.assert_training_key("dc010_Um", FINAL, split)


@have_final
@pytest.mark.parametrize("split,cases", [("e2", {"base", "dc005", "dc010"}), ("e1", {"base", "dc005"})])
def test_t1_final_training_data_has_no_test_cases(monkeypatch, split, cases):
    seen = []
    real = mf.assert_training_key

    def spy(key, path="", split=None):
        seen.append(key)
        return real(key, path, split)

    monkeypatch.setattr(mf, "assert_training_key", spy)
    d = mf.load_training(FINAL, split)
    assert set(d["cases"]) == cases and d["split"] == split
    assert not any(k.startswith(mf.TEST_PREFIXES + mf.FPLUS_PREFIXES) for k in seen if k)
    if split == "e1":
        assert not any(k.startswith("dc010") for k in seen if k)
    tr = mf.Trainer(d, n_hidden=2, n_neurons=32, val_frac=0.1)
    assert len(tr.val_rows) == round(0.1 * len(cases) * len(d["x"]))
    DC = tr.dc_mix(4096)
    k = 4096 // (len(cases) + 1)
    for c in d["cases"].values():
        assert (DC == c["dc"]).sum() == k


# Working surrogate S1: fresh-point guard, the five-case split, the change loss ------------
@pytest.mark.parametrize("split", [None, "provisional", "e2", "e1", "s1"])
@pytest.mark.parametrize("key", ["dc0035_Um", "dc0035_pm", "dc0035_R", "dc006_Um", "dc006_pm", "dc006_R"])
def test_s1_fresh_keys_refused(key, split):
    with pytest.raises(AssertionError, match="S1 fresh test point"):
        mf.assert_training_key(key, "meanflow_fresh_20_40.npz", split)


def test_s1_split_allows_e2_tests_but_not_fplus():
    for key in ("dc002_Um", "dc0075_R", "dc010_pm", "base_Um", "dc005_R"):
        mf.assert_training_key(key, FINAL, "s1")
    for split in (None, "e2", "e1"):
        with pytest.raises(AssertionError, match="E2 test case"):
            mf.assert_training_key("dc0075_Um", FINAL, split)
    with pytest.raises(AssertionError, match=r"F\+ check"):
        mf.assert_training_key("f3dc005_Um", FINAL, "s1")


@have_final
def test_s1_training_data_and_trainer(monkeypatch):
    import surrogate_s1 as s1
    seen = []
    real = mf.assert_training_key

    def spy(key, path="", split=None):
        seen.append(key)
        return real(key, path, split)

    monkeypatch.setattr(mf, "assert_training_key", spy)
    d = mf.load_training(FINAL, "s1")
    assert d["cases"].keys() == {"base", "dc002", "dc005", "dc0075", "dc010"}
    assert not any(k.startswith(mf.FRESH_PREFIXES + mf.FPLUS_PREFIXES) for k in seen if k)
    tr = s1.S1Trainer(d, scales={"r_x": 1.0, "r_z": 1.0, "r_c": 1.0}, n_hidden=2, n_neurons=32)
    n = len(d["x"])
    # validation: the same 10% of cells for every case, out of the data rows and the change-loss cells
    assert tr.vcell.sum() == round(0.1 * n) and len(tr.val_rows) == 5 * tr.vcell.sum()
    assert not np.intersect1d(tr.train_rows, tr.val_rows).size
    assert not tr.vcell[tr.train_rows % n].any() and not tr.vcell[tr.tcells].any()
    # sigma_c = RMS over the training cells of Y(0.10) - Y(0)
    dY = (d["cases"]["dc010"]["Y"] - d["cases"]["base"]["Y"])[~tr.vcell]
    assert np.allclose(tr.sigma_np, np.sqrt((dY ** 2).mean(0)))
    # change loss (from N1, N2) matches q(DC) - q(0) evaluated through the forward pass
    cells = tr.tcells[:257]
    direct = 0.0
    with torch.no_grad():
        for c in tr.dq_cases:
            dc = d["cases"][c]["dc"]
            x, z = mf.T(d["x"][cells]), mf.T(d["z"][cells])
            dq = torch.cat(tr.net(x, z, mf.T(np.full(len(cells), dc))), 1) - torch.cat(tr.net(x, z, mf.T(np.zeros(len(cells)))), 1)
            tgt = mf.T(d["cases"][c]["Y"][cells] - d["cases"]["base"]["Y"][cells]).reshape(-1, 6)
            direct += float((((dq - tgt) / tr.sigma) ** 2).sum(1).mean())
        assert abs(float(tr.dq_loss(cells)) - direct / 4) < 1e-4 * max(1.0, direct)
    st = {}
    assert torch.isfinite(tr.loss(st)) and "dq" in st and "r_x" in st
    DC = tr.dc_mix(4096)
    for c in d["cases"].values():
        assert (DC == c["dc"]).sum() == 4096 // 6


def test_s1_wake_distance_on_the_integration_lines():
    import surrogate_s1 as s1
    for xs in (1.5, 2.0):
        eta, lx, lz = mf.wake_line(xs)
        assert np.allclose(s1.wake_distance(lx, lz), 0.0, atol=1e-12)
        # 0.03 off the line, normal to it (direction (cos A, sin A)): distance 0.03
        assert np.allclose(s1.wake_distance(lx + 0.03 * mf.CA, lz + 0.03 * mf.SA), 0.03, atol=1e-9)
    # beyond the segment end (eta = 0.5): distance from the end point
    eta, lx, lz = mf.wake_line(2.0)
    assert np.isclose(s1.wake_distance(np.array([lx[-1] - 0.04 * mf.SA]), np.array([lz[-1] + 0.04 * mf.CA]))[0], 0.04)


@have_final
def test_s1_variants_b_c_calibration_and_validation():
    import surrogate_s1 as s1
    d = mf.load_training(FINAL, "s1")
    sc = {"r_x": 1.0, "r_z": 1.0, "r_c": 1.0}
    tb = s1.S1Trainer(d, scales=sc, n_hidden=2, n_neurons=32, variant="b")
    tc = s1.S1Trainer(d, scales=sc, n_hidden=2, n_neurons=32, variant="c")
    assert (tb.cw_np == 1).all() and set(np.unique(tc.cw_np)) == {1.0, 5.0}
    assert np.array_equal(tc.cw_np == 5, tc.band)
    e0 = tb.calibrate()
    assert np.isclose(tb.w_dq, e0["data_train"] / e0["dq"])
    # validation = held-out data loss + w_dq * L_dq on the held-out cells
    vb = tb.val_loss()
    assert np.isclose(vb, mf.Trainer.val_loss(tb) + tb.w_dq * tb.full(tb.vcells).mean())
    # weighted L_dq: same per-cell terms, weight 5 on the band
    tc.net.load_state_dict(tb.net.state_dict())
    cells = tb.tcells[:500]
    with torch.no_grad():
        pb = [float(v) for v in tb.dq_per_dc(cells)]
        pc = [float(v) for v in tc.dq_per_dc(cells)]
    assert all(c >= b - 1e-9 for b, c in zip(pb, pc))
    if not tc.band[cells].any():
        assert np.allclose(pb, pc)


@have_final
def test_s2_trainer_is_version2_with_the_s1_split():
    import surrogate_s1 as s1
    import surrogate_s2 as s2
    d = mf.load_training(FINAL, "s1")
    sc = {"r_x": 1.0, "r_z": 1.0, "r_c": 1.0}
    tp = s2.S2Trainer(d, pde=True, scales=sc, n_hidden=2, n_neurons=32)
    tt = s2.S2Trainer(d, pde=False, scales=sc, n_hidden=2, n_neurons=32)
    ref = s1.S1Trainer(d, scales=sc, n_hidden=2, n_neurons=32)
    # same held-out cells and rows as S1; no change loss; far field 1.0 for both; only the physics differs
    assert np.array_equal(tp.vcell, ref.vcell) and np.array_equal(tp.val_rows, ref.val_rows)
    assert np.array_equal(tt.train_rows, tp.train_rows)
    assert tp.w_bc_other == tt.w_bc_other == 1.0 and tp.pde and not tt.pde
    assert type(tp).loss is mf.Trainer.loss and not hasattr(tp, "dq_loss")
    st = {}
    assert torch.isfinite(tp.loss(st)) and "r_x" in st and "dq" not in st
    # same initial network as an E2 model of the same size (seed 0)
    e2like = mf.Trainer(d, scales=sc, n_hidden=2, n_neurons=32, w_bc_other=1.0)
    assert all(torch.equal(a, b) for a, b in zip(tp.net.state_dict().values(), e2like.net.state_dict().values()))
    assert (s2.EPOCHS, s2.LR, s2.WARMUP) == (80_000, 1e-3, 1000)
