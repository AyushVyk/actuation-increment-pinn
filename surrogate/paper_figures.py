"""Paper figures 3 and 4 (4 Dec 2026). Evaluation of frozen checkpoints only; no training. Each checkpoint is md5-checked
at load against surrogate_eval_s3.FROZEN_MD5.

Paper names: AF-PINN = S2, CF-PINN = S3, CF-DON = S3-twin, CF-DON-L = twin-B, CF-PINN-L = PINN-B,
QF6 = quadratic through zero (s = DC/0.10), unweighted least squares on the six CFD changes (surrogate_eval_s3.Quad6).

Force paths as in surrogate_eval_s3.py: the S3 force path (exact difference form) for the CF models, the network path
(meanflow.net_metrics, change = metrics(DC) - metrics(0)) for AF-PINN.

    py paper_figures.py fig3     # fig_sweep_models.pdf/.png, fig3_data.json
    py paper_figures.py fig4     # fig_fields_residual.pdf/.png, fig4_data.npz, fig4_rms.json
    py paper_figures.py all

Outputs (not committed) in anchor points/paper_figures/.
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator

import unsteady_pinn as up
import meanflow as mf
import surrogate_eval as se
import surrogate_eval_s2 as s2e
import surrogate_s3 as s3
import surrogate_eval_s3 as ev

OUT = os.path.join("anchor points", "paper_figures")
F7_NPZ = ev.F7_NPZ

# paper name -> (eval tag, checkpoint path)
CKPT = {"AF-PINN": ("s2", s2e.NETS["a"]), "CF-PINN": ("s3", ev.NETS["s3"]), "CF-DON": ("s3-t", ev.NETS["s3-t"]),
        "CF-DON-L": ("s3-tb", ev.TWIN_B), "CF-PINN-L": ("s3-pb", ev.PINN_B)}

T1 = (0.035, 0.06)
T2 = (0.0275, 0.085)


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "legend.frameon": False,
        "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavuserif"})


def checked(name):
    tag, path = CKPT[name]
    got, want = se.md5(path), ev.FROZEN_MD5[tag]
    if got != want:
        raise SystemExit(f"STOP: md5 of {path} ({name}) is {got}, frozen {want}")
    return path, got


def save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, stem + ".pdf"))
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=200)
    print("written", stem + ".pdf/.png", flush=True)


# --- Figure 3 ------------------------------------------------------------------------------
CURVE_STYLE = {   # grayscale-safe
    "AF-PINN": dict(color="0.0", ls=":", lw=1.2),
    "CF-PINN": dict(color="0.0", ls="-", lw=1.1),
    "CF-PINN-L": dict(color="0.0", ls="--", lw=1.1),
    "CF-DON-L": dict(color="0.55", ls="-", lw=1.3),
    "QF6": dict(color="0.45", ls="-.", lw=1.1),
}
FIG3_KEYS = (("Cd_wake15", r"$\Delta C_{D,w}(1.5)\times10^{3}$"), ("Cl_p", r"$\Delta C_{L,p}\times10^{3}$"))


def fig3():
    ev.check_files()                                        # bundle7 md5s
    cfd, _ = ev.cfd_table()
    data = s3.load_s3()                                     # md5-checks the S3 inputs; sets the smooth geometry
    fp = s3.ForcePath(data)
    md5s, models = {}, {}
    for name in ("AF-PINN", "CF-PINN", "CF-PINN-L", "CF-DON-L"):
        path, md5s[name] = checked(name)
        models[name] = ev.NetModel(path) if name == "AF-PINN" else ev.S3Model(path, fp)
    models["QF6"] = ev.Quad6(cfd)
    dcs = np.round(np.arange(0.0, 0.10 + 1e-9, 0.0025), 4)
    curves = {n: {k: [float(m.delta(float(d), k)) if d > 0 else 0.0 for d in dcs] for k, _ in FIG3_KEYS}
              for n, m in models.items()}
    pts = []
    for d in ev.CONTROL_DC:
        c = ev.CASE_OF[d]
        role = "base" if c == "base" else ("T2" if c in ev.TEST else "train")
        pts.append({"dc": d, "case": c, "role": role, **{k: {"delta": cfd[c][k][0], "SE": cfd[c][k][1]}
                                                          for k, _ in FIG3_KEYS}})
    out = {"units": "raw coefficient changes (plotted x 1e3); error bars +/- 2 SE",
           "md5": md5s, "dc": dcs.tolist(), "curves": curves, "cfd": pts,
           "quad_coef": {k: models["QF6"].coef[k].tolist() for k, _ in FIG3_KEYS},
           "sources": {"train": "reference_20_40.json (dc002, dc005, dc0075, dc010), bundle6 reference_fresh_20_40.json "
                                "(dc0035, dc006)", "T2": "bundle7 reference_fresh_20_40.json (dc00275, dc0085)"}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "fig3_data.json"), "w"), indent=1)

    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for i, (ax, (k, ylab)) in enumerate(zip(axes, FIG3_KEYS)):
        for d in T1 + T2:
            ax.axvspan(d - 0.0012, d + 0.0012, color="0.9", lw=0, zorder=0)
        for n in ("AF-PINN", "CF-PINN", "CF-PINN-L", "CF-DON-L", "QF6"):
            ax.plot(dcs, 1e3 * np.array(curves[n][k]), label=n, zorder=2, **CURVE_STYLE[n])
        for role, fill, lab in (("train", True, "CFD (CF training)"), ("T2", False, "CFD (T2)")):
            sel = [p for p in pts if p["role"] == role or (role == "train" and p["role"] == "base")]
            ax.errorbar([p["dc"] for p in sel], [1e3 * p[k]["delta"] for p in sel],
                        yerr=[2e3 * p[k]["SE"] for p in sel], fmt="o", ms=3.6, mew=0.8, mec="0.0",
                        mfc="0.0" if fill else "white", ecolor="0.0", elinewidth=0.7, capsize=1.8, capthick=0.7,
                        label=lab, zorder=3)
        ax.set_xlim(-0.002, 0.102)
        ax.set_xlabel("DC")
        ax.set_ylabel(ylab)
        ax.set_title(f"({'ab'[i]})", loc="left")
        ax.minorticks_on()
        if i == 0:
            tr = transforms.blended_transform_factory(ax.transData, ax.transAxes)
            ax.text(T1[1], 1.01, "T1", transform=tr, ha="center", va="bottom", fontsize=8)
            ax.text(T2[1], 1.01, "T2", transform=tr, ha="center", va="bottom", fontsize=8)
            ax.legend(loc="lower left", handlelength=2.6, borderaxespad=0.3, labelspacing=0.3)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_sweep_models")
    plt.close(fig)


# --- Figure 4 ------------------------------------------------------------------------------
REGION = (-0.1, 1.6, -0.25, 0.35)
GRID = (1400, 500)
DC4 = 0.085
FIG4_HEIGHT = 2.55


def residual_at(net, x, z, U0, G0, F, dc, chunk=2048):
    """Difference-form momentum residual |r| and r_c of the network's change at points, exactly as in training
    (surrogate_s3.pde_residual)."""
    sig = torch.tensor(s3.SIGMA, dtype=torch.float32, device=up.DEVICE).reshape(1, 6)
    mom, cont = [], []
    for i in range(0, len(x), chunk):
        sl = slice(i, i + chunk)
        xt, zt = mf.T(x[sl]).requires_grad_(True), mf.T(z[sl]).requires_grad_(True)
        dct = mf.T(np.full(len(x[sl]), dc))
        M1, M2 = net(xt, zt)
        s = dct / mf.DC_MAX
        tt = lambda a: torch.tensor(a[sl], dtype=torch.float32, device=up.DEVICE)
        rx, rz, rc = s3.pde_residual((s * M1 + s * s * M2) * sig, xt, zt, tt(U0), tt(G0), tt(F), dct)
        mom.append(torch.sqrt(rx ** 2 + rz ** 2).detach().cpu().numpy().ravel().astype(np.float64))
        cont.append(rc.detach().cpu().numpy().ravel().astype(np.float64))
    return np.concatenate(mom), np.concatenate(cont)


def rms(a, m):
    return float(np.sqrt((a[m] ** 2).mean()))


def fig4():
    os.makedirs(OUT, exist_ok=True)
    up.steady.GEOMETRY = "smooth"
    s3.check_md5()
    ev.check_files()
    with np.load(s3.DATA) as raw, np.load(F7_NPZ) as f7, np.load(s3.INPUTS) as g:
        x, z = raw["x"], raw["z"]
        assert np.allclose(f7["x"], x, atol=1e-12) and np.allclose(g["x"], x, atol=1e-12)
        assert np.allclose(f7["z"], z, atol=1e-12) and np.allclose(g["z"], z, atol=1e-12)
        U0 = raw["base_Um"].astype(np.float64)
        du_cfd = (f7["dc0085_Um"] - raw["base_Um"])[:, 0]
        zfp, zbl = raw["zone_footprint"].astype(bool), raw["zone_bl"].astype(bool)
        G0, F = g["grad_q0"], g["f_spatial"]
        S_r, S = float(g["S_r"]), float(g["S"])
        r_cfd10 = g["r_cfd_dc010"].astype(np.float64)
    n = len(x)
    md5s, nets = {}, {}
    for name in ("CF-PINN-L", "CF-DON", "CF-DON-L"):
        path, md5s[name] = checked(name)
        nets[name] = s3.load_net(path)[0]
    du = {nm: s3.change_np(nets[nm], x, z, DC4)[:, 0] for nm in ("CF-PINN-L", "CF-DON")}
    res, res10 = {}, {}
    for nm in ("CF-PINN-L", "CF-DON-L"):
        res[nm] = residual_at(nets[nm], x, z, U0, G0, F, DC4)[0] / S_r
        res10[nm] = residual_at(nets[nm], x, z, U0, G0, F, 0.10)[0] / S_r
    rc10 = r_cfd10 / S_r

    # RMS of |r|/S_r over the zone cells (all mesh cells with the flag)
    zones = {"footprint": zfp, "bl": zbl}
    rmsv = {"(d) CF-PINN-L, DC 0.085": {k: rms(res["CF-PINN-L"], m) for k, m in zones.items()},
            "(e) CF-DON-L, DC 0.085": {k: rms(res["CF-DON-L"], m) for k, m in zones.items()},
            "(f) CFD, DC 0.10": {k: rms(rc10, m) for k, m in zones.items()},
            "CF-PINN-L, DC 0.10 (like-for-like with f)": {k: rms(res10["CF-PINN-L"], m) for k, m in zones.items()},
            "CF-DON-L, DC 0.10 (like-for-like with f)": {k: rms(res10["CF-DON-L"], m) for k, m in zones.items()}}
    p1 = json.load(open(os.path.join(os.path.dirname(s3.INPUTS), "s3_P1.json")))["P1"]["0.1"]
    check = {k: {"this": rmsv["(f) CFD, DC 0.10"][k], "P1 rms_r_over_S x S/S_r": p1[k]["rms_r_over_S"] * S / S_r,
                 "n_cells": int(zones[k].sum()), "P1 n": p1[k]["n"]} for k in zones}
    json.dump({"rms_abs_r_over_S_r": rmsv, "check_against_P1": check, "md5": md5s, "S_r": S_r},
              open(os.path.join(OUT, "fig4_rms.json"), "w"), indent=1)
    for k, v in rmsv.items():
        print(f"{k}: footprint {v['footprint']:.4g}, bl {v['bl']:.4g}", flush=True)
    print("P1 check:", check, flush=True)

    # cells in the plotted region; interpolation uses a margin so the edges are covered
    x0, x1, z0, z1 = REGION
    reg = (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)
    mg = 0.05
    near = (x >= x0 - mg) & (x <= x1 + mg) & (z >= z0 - mg) & (z <= z1 + mg)
    tri = Delaunay(np.column_stack([x[near], z[near]]))
    gx, gz = np.linspace(x0, x1, GRID[0]), np.linspace(z0, z1, GRID[1])
    GX, GZ = np.meshgrid(gx, gz)
    inside = np.asarray(up.is_inside_airfoil(GX.ravel(), GZ.ravel()), dtype=bool).reshape(GX.shape)

    def grid(v):
        o = LinearNDInterpolator(tri, v[near])(GX, GZ)
        return np.ma.masked_where(inside | ~np.isfinite(o), o)

    with np.errstate(divide="ignore"):
        lg = {"CF-PINN-L": np.log10(res["CF-PINN-L"]), "CF-DON-L": np.log10(res["CF-DON-L"]),
              "CFD10": np.log10(rc10)}
    row1 = (("(a) CFD", du_cfd), ("(b) CF-PINN-L", du["CF-PINN-L"]), ("(c) CF-DON", du["CF-DON"]))
    row2 = (("(d) CF-PINN-L", lg["CF-PINN-L"]), ("(e) CF-DON-L", lg["CF-DON-L"]), ("(f) CFD, DC 0.10", lg["CFD10"]))

    np.savez_compressed(
        os.path.join(OUT, "fig4_data.npz"),
        cell_index=np.flatnonzero(reg), x=x[reg], z=z[reg], zone_footprint=zfp[reg], zone_bl=zbl[reg],
        du_cfd_dc0085=du_cfd[reg], du_cf_pinn_l_dc0085=du["CF-PINN-L"][reg], du_cf_don_dc0085=du["CF-DON"][reg],
        r_over_Sr_cf_pinn_l_dc0085=res["CF-PINN-L"][reg], r_over_Sr_cf_don_l_dc0085=res["CF-DON-L"][reg],
        r_over_Sr_cfd_dc010=rc10[reg],
        log10_r_over_Sr_cf_pinn_l_dc0085=lg["CF-PINN-L"][reg], log10_r_over_Sr_cf_don_l_dc0085=lg["CF-DON-L"][reg],
        log10_r_over_Sr_cfd_dc010=lg["CFD10"][reg], S_r=S_r, dc=DC4, region=np.array(REGION))
    print("written fig4_data.npz", flush=True)

    style()
    xs_, zu, zl, _, _ = up.surface_stations(512)
    foil = np.column_stack([np.concatenate([xs_, xs_[::-1]]), np.concatenate([zu, zl[::-1]])])
    # At equal aspect three 1.7 x 0.6 panels across 7.0 in are ~0.66 in tall, so two rows fill ~2.6 in, not 3.6 in.
    fig = plt.figure(figsize=(7.0, FIG4_HEIGHT))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.895, bottom=0.15, top=0.92, wspace=0.08, hspace=0.30)
    specs = ((row1, dict(cmap="RdBu_r", vmin=-0.12, vmax=0.12), r"$\Delta\bar{u}$"),
             (row2, dict(cmap="viridis", vmin=-3.0, vmax=2.0), r"$\log_{10}(|r|/S_r)$"))
    rows_ax, rows_im = [], []
    for i, (row, kw, clab) in enumerate(specs):
        rax = []
        for j, (title, v) in enumerate(row):
            ax = fig.add_subplot(gs[i, j])
            ax.set_facecolor("0.25")        # masked pixels are the aerofoil interior: same grey as the fill
            im = ax.imshow(grid(v), origin="lower", extent=REGION, aspect="equal", interpolation="nearest", **kw)
            rax.append(ax)
            ax.fill(foil[:, 0], foil[:, 1], color="0.25", lw=0, zorder=3)
            ax.set_xlim(x0, x1)
            ax.set_ylim(z0, z1)
            ax.set_title(title, loc="left")
            ax.set_xticks([0, 0.5, 1.0, 1.5])
            ax.set_yticks([-0.2, 0, 0.2])
            if i == 1:
                ax.set_xlabel("$x/c$")
            else:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel("$z/c$")
            else:
                ax.set_yticklabels([])
        rows_ax.append(rax)
        rows_im.append(im)
    fig.canvas.draw()                       # apply the equal aspect before sizing the colour bars
    for (row, kw, clab), rax, im in zip(specs, rows_ax, rows_im):
        p = rax[-1].get_position()
        cax = fig.add_axes([p.x1 + 0.012, p.y0, 0.012, p.height])
        cb = fig.colorbar(im, cax=cax, extend="both")
        cb.outline.set_linewidth(0.6)
        cb.ax.tick_params(width=0.6, direction="in", labelsize=8)
        cb.set_ticks([-0.1, 0.0, 0.1] if kw["cmap"] == "RdBu_r" else [-3, -2, -1, 0, 1, 2])
        cb.ax.tick_params(labelsize=7)
        cb.set_label(clab)
    save(fig, "fig_fields_residual")
    plt.close(fig)


def main(argv):
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)  # AboveNormal
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fig3", "fig4", "all"))
    a = ap.parse_args(argv[1:])
    if a.cmd in ("fig3", "all"):
        fig3()
    if a.cmd in ("fig4", "all"):
        fig4()


if __name__ == "__main__":
    main(sys.argv)
