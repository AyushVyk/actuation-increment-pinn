"""Inference latency of the frozen change-field surrogates (4 Dec 2026). Report only: no training, no model changes.

Models, md5-checked at load against surrogate_eval_s3.FROZEN_MD5:
  CF-PINN-L = PINN-B (s3_pinn_b.pt, 85916a29...), CF-PINN = S3 (s3_pinn.pt, 8c0597d8...).

Force path: the evaluation path of surrogate_eval_s3.py exactly (S3Model.delta without its cache):
  D = surrogate_s3.change_np(net, fp.px, fp.pz, DC)    network change sigma (s M1 + s^2 M2) at the force points
  F = fp.delta_forces(D, np)                           surface from the wall-adjacent cells, wake lines x = 1.5, 2.0,
                                                       baseline fields q0 from the CFD (difference form)
with fp = surrogate_s3.ForcePath(surrogate_s3.load_s3()).

Timed items (float32, eval mode, torch.no_grad; 50 warm-up calls, then 1,000 timed calls; on the GPU
torch.cuda.synchronize() before and after every call):
  1  network forward at one (x, z) point (12 outputs); input tensors already on the device
  2  network forward on the force-point batch of one evaluation; input tensors already on the device
  3  one complete force evaluation at one DC (0.085): change_np (host -> device, forward, device -> host, sigma)
     + delta_forces, end to end in Python
  4  setpoint sweep, batched: ONE network call on the force points (M1, M2 do not depend on DC), the 41 changes
     sigma (s M1 + s^2 M2) formed in one broadcast for DC = 0:0.0025:0.10, 41 delta_forces, argmin over DC of
     J = dCd_w(1.5) + w DC, w = 0.005
  4b the same sweep with the force points replicated 41 times in ONE network call (41 x n points), the form a
     network with DC as an input would need; reported for comparison
  5  the same sweep as 41 separate sequential complete evaluations (item 3 at each DC), then the argmin

    py surrogate/latency_s3.py all                 # both devices (CPU run with CUDA hidden), from the repo root
    py surrogate/latency_s3.py run --device cuda   # one device
Outputs (not committed): anchor points/latency/latency_<device>.json
"""
import os
import sys
import json
import argparse
import subprocess

OUT = os.path.join("anchor points", "latency")
W_SEL = 0.005
N_WARM, N_TIMED = 50, 1000


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all"))
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return ap.parse_args(argv[1:])


ARGS = parse(sys.argv) if __name__ == "__main__" else None
if ARGS is not None and ARGS.cmd == "run" and ARGS.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # before torch is imported: up.DEVICE becomes cpu, eval path unchanged

import time                                    # noqa: E402
import platform                                # noqa: E402
import numpy as np                             # noqa: E402
import torch                                   # noqa: E402

import unsteady_pinn as up                     # noqa: E402
import meanflow as mf                          # noqa: E402
import surrogate_eval as se                    # noqa: E402
import surrogate_s3 as s3                      # noqa: E402
import surrogate_eval_s3 as ev                 # noqa: E402

MODELS = {"CF-PINN-L": ("s3-pb", ev.PINN_B), "CF-PINN": ("s3", ev.NETS["s3"])}
DCS = np.round(np.arange(0.0, 0.10 + 1e-9, 0.0025), 4)


def set_priority():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)  # AboveNormal


def timer(fn, cuda):
    """Median and p95 (ms) of fn over N_TIMED calls after N_WARM warm-up calls."""
    for _ in range(N_WARM):
        fn()
    t = np.empty(N_TIMED)
    for i in range(N_TIMED):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        fn()
        if cuda:
            torch.cuda.synchronize()
        t[i] = (time.perf_counter_ns() - t0) / 1e6
    return {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95)),
            "mean_ms": float(t.mean()), "min_ms": float(t.min()), "n": N_TIMED, "warmup": N_WARM}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:                      # hardware info only
        return f"unavailable ({e})"


def hardware():
    h = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
         "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__, "torch_cpu_threads": torch.get_num_threads(),
         "platform": platform.platform()}
    if os.name == "nt":
        h["cpu"] = sh(["powershell", "-NoProfile", "-Command",
                       "$p = Get-CimInstance Win32_Processor; \"$($p.Name); $($p.NumberOfCores) cores, "
                       "$($p.NumberOfLogicalProcessors) threads\""])
        h["machine"] = sh(["powershell", "-NoProfile", "-Command",
                           "$c = Get-CimInstance Win32_ComputerSystem; \"$($c.Manufacturer) $($c.Model), "
                           "RAM $([math]::Round($c.TotalPhysicalMemory / 1GB, 1)) GB\""])
        h["power_plan"] = sh(["powercfg", "/getactivescheme"])
        import ctypes
        import winreg

        class SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = SPS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        h["power_source"] = {0: "battery", 1: "AC (mains)"}.get(s.ACLineStatus, "unknown")
        h["battery_percent"] = int(s.BatteryLifePercent)
        overlays = {"961cc777-2547-4f9d-8174-7d86181b8a7a": "Best power efficiency",
                    "00000000-0000-0000-0000-000000000000": "Balanced",
                    "ded574b5-45a0-4f42-8737-46345c09c238": "Best performance"}
        try:
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes")
            for nm in ("ActiveOverlayAcPowerScheme", "ActiveOverlayDcPowerScheme"):
                g = winreg.QueryValueEx(k, nm)[0]
                h[nm] = f"{g} ({overlays.get(g, 'unknown')})"
        except OSError as e:
            h["power_mode_overlay"] = f"unavailable ({e})"
    h["gpu_smi"] = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,pstate,clocks.max.sm",
                       "--format=csv,noheader"])
    h["gpu_power_limit"] = " | ".join(l.strip() for l in sh(["nvidia-smi", "-q", "-d", "POWER"]).splitlines()
                                      if "Current Power Limit" in l or "Default Power Limit" in l)
    h["gpu_other_processes"] = sh(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        h["gpu"] = p.name
        h["gpu_vram_GiB"] = round(p.total_memory / 2 ** 30, 2)
    return h


def run(device):
    set_priority()
    cuda = device == "cuda"
    assert (up.DEVICE.type == "cuda") == cuda, (up.DEVICE, device)
    torch.set_grad_enabled(False)
    data = s3.load_s3()                          # md5-checks the S3 inputs
    fp = s3.ForcePath(data)
    n_pts = len(fp.px)
    out = {"device": device, "hardware": hardware(), "w": W_SEL, "dcs": DCS.tolist(),
           "force_points": {"total": n_pts, "surface_upper": fp.n_s, "surface_lower": fp.n_s,
                            "wake_1.5": fp.n_l, "wake_2.0": fp.n_l},
           "models": {}}
    for name, (tag, path) in MODELS.items():
        got = se.md5(path)
        if got != ev.FROZEN_MD5[tag]:
            raise SystemExit(f"STOP: md5 of {path} is {got}, frozen {ev.FROZEN_MD5[tag]}")
        net, _ = s3.load_net(path)
        assert not net.training and next(net.parameters()).dtype == torch.float32
        n_par = sum(p.numel() for p in net.parameters())
        x1, z1 = mf.T(fp.px[:1]), mf.T(fp.pz[:1])
        X, Z = mf.T(fp.px), mf.T(fp.pz)
        # s and s^2 formed in float64 and cast, exactly as the Python scalars in change_np are
        S = torch.tensor(DCS / mf.DC_MAX, dtype=torch.float32, device=up.DEVICE).reshape(-1, 1, 1)
        S2 = torch.tensor((DCS / mf.DC_MAX) ** 2, dtype=torch.float32, device=up.DEVICE).reshape(-1, 1, 1)

        def one_eval(dc=0.085):
            return fp.delta_forces(s3.change_np(net, fp.px, fp.pz, dc), np)

        def select(w15):
            J = np.asarray(w15) + W_SEL * DCS
            return float(DCS[int(np.argmin(J))])

        def sweep_batched():
            M1, M2 = net(mf.T(fp.px), mf.T(fp.pz))                    # one network call
            D = ((S * M1 + S2 * M2).cpu().numpy().astype(np.float64)) * s3.SIGMA      # (41, n, 6), as change_np
            w15 = [float(fp.delta_forces(D[k], np)["Cd_wake15"]) for k in range(len(DCS))]
            return select(w15), w15

        def sweep_replicated():
            M1, M2 = net(mf.T(np.tile(fp.px, len(DCS))), mf.T(np.tile(fp.pz, len(DCS))))  # one call, 41 x n points
            M1, M2 = M1.reshape(len(DCS), n_pts, 6), M2.reshape(len(DCS), n_pts, 6)
            D = ((S * M1 + S2 * M2).cpu().numpy().astype(np.float64)) * s3.SIGMA
            w15 = [float(fp.delta_forces(D[k], np)["Cd_wake15"]) for k in range(len(DCS))]
            return select(w15), w15

        def sweep_sequential():
            w15 = [float(one_eval(float(dc))["Cd_wake15"]) for dc in DCS]
            return select(w15), w15

        # correctness: the three sweeps agree with each other and with the evaluation path at DC 0.085
        sb, wb = sweep_batched()
        sr, wr = sweep_replicated()
        sq, wq = sweep_sequential()
        f085 = {k: float(v) for k, v in one_eval().items()}
        check = {"selected_dc": {"batched": sb, "replicated": sr, "sequential": sq},
                 "max_abs_diff_wake15_batched_vs_sequential": float(np.max(np.abs(np.subtract(wb, wq)))),
                 "max_abs_diff_wake15_replicated_vs_sequential": float(np.max(np.abs(np.subtract(wr, wq)))),
                 "forces_dc0085": f085, "J_min": float(min(np.asarray(wq) + W_SEL * DCS))}
        r = {"md5": got, "n_parameters": int(n_par), "check": check, "timing": {}}
        print(f"[{device}] {name}: {n_par} parameters; force points {n_pts}; selected DC {sq} "
              f"(batched {sb}, replicated {sr}); dCd_w1.5(0.085) {f085['Cd_wake15']:.6e}", flush=True)
        items = {"1_single_point_forward": lambda: net(x1, z1),
                 "2_force_batch_forward": lambda: net(X, Z),
                 "3_one_force_evaluation": one_eval,
                 "4_sweep41_batched_one_call": sweep_batched,
                 "4b_sweep41_replicated_one_call": sweep_replicated,
                 "5_sweep41_sequential": sweep_sequential}
        for k, fn in items.items():
            r["timing"][k] = timer(fn, cuda)
            t = r["timing"][k]
            print(f"  {k}: median {t['median_ms']:.4f} ms, p95 {t['p95_ms']:.4f} ms", flush=True)
        out["models"][name] = r
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"latency_{device}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("written", path, flush=True)


def run_all():
    set_priority()
    flags = 0x00008000 if os.name == "nt" else 0          # AboveNormal
    for dev in ("cuda", "cpu"):                            # sequential: the two runs do not share the machine
        env = dict(os.environ, **({"CUDA_VISIBLE_DEVICES": "-1"} if dev == "cpu" else {}))
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "run", "--device", dev],
                            creationflags=flags, env=env).returncode
        if rc:
            raise SystemExit(f"{dev} run failed ({rc})")


if __name__ == "__main__":
    run_all() if ARGS.cmd == "all" else run(ARGS.device)
