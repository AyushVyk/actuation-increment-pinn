"""Working surrogate S1 (configuration version 4): the quadratic mean-flow PINN of FROZEN_CONFIG.md version 2,
trained on all five F+ 1 cases of the final file, with these changes only:

1. far field at DC values without data: weight 1.0 (W_BC_OTHER);
2. field-change loss on the training DC values {0.02, 0.05, 0.075, 0.10}:
   L_dq = mean over (DC, training cell) of sum_c [((q_c(DC) - q_c(0)) - (Y_c(DC) - Y_c(0))) / sigma_c]^2,
   sigma_c = RMS over the same cells of (Y_c(0.10) - Y_c(0)); weight = the data weight;
3. no loss on integrated forces;
4. warm start: PINN from the E2 far-field-1.0 PINN final checkpoint, twin from the E2 data-only twin final checkpoint;
   the twin gets changes 1-3 with the PDE terms off; seed 0;
5. Adam lr 1e-4, 500-step linear warm-up (from 0.1 lr), cosine to 0 over at most 60,000 epochs; validation every
   500 epochs; stop when the validation loss has not improved for 5,000 epochs; keep the best checkpoint;
6. PDE scales: the E2 t3 scales.

Validation: 10% of the cells (fixed seed 1234), held out for every case, from the data loss and the change loss.
The fresh test points (dc0035_*, dc006_*) are refused by the loader guard (meanflow.assert_training_key).

Variants S1b and S1c (decided after the first S1 run stopped at its warm start, before any fresh data was seen):
- w_dq = (training data loss at epoch 0) / (L_dq at epoch 0), per model; validation = data loss + w_dq L_dq on the
  held-out cells; cosine to 0 over 40,000 epochs; patience 10,000.
- S1c only: cell weight 5 inside L_dq for cells with wall distance < 0.05 or within 0.05 of either wake-line segment
  (x_s = 1.5, 2.0; the lines of meanflow.wake_line); 1 elsewhere. L_dq per DC = mean over cells of weight * term.
- Reference only (logged, not trained on): L_dq_ref per DC over u, w, uu, uw, ww (p excluded), sigma_ref = RMS over
  all cells of the window of Y(0.10) - Y(0), mean over all cells (training and validation).

    py surrogate_s1.py run                  # first S1 run: PINN and twin in parallel
    py surrogate_s1.py stepa                # S1b/S1c epoch-0 numbers (no training)
    py surrogate_s1.py runbc                # S1b, S1c: the two PINNs in parallel, then the two twins
    py surrogate_s1.py train --tag pinn [--variant b|c]
"""
import os
import sys
import json
import time
import argparse
import subprocess

import numpy as np
import torch

import unsteady_pinn as up
import meanflow as mf

DATA = os.path.join(mf.DATA_DIR, "final", "meanflow_final_20_40.npz")
E2_DIR = os.path.join("anchor points", "meanflow_final", "e2")
OUT = os.path.join("anchor points", "surrogate_s1")
SPLIT = "s1"
W_BC_OTHER = 1.0
W_DQ = mf.W_DATA
VAL_FRAC = 0.1
LR, WARMUP, MAX_EPOCHS, PATIENCE, VAL_EVERY = 1e-4, 500, 60_000, 5_000, 500
VARIANT = {"a": {"max_epochs": MAX_EPOCHS, "patience": PATIENCE, "calibrate": False, "cell_weight": 1.0},
           "b": {"max_epochs": 40_000, "patience": 10_000, "calibrate": True, "cell_weight": 1.0},
           "c": {"max_epochs": 40_000, "patience": 10_000, "calibrate": True, "cell_weight": 5.0}}
BAND = 0.05                       # S1c: wall distance / distance to a wake-line segment
REF_VARS = [0, 1, 3, 4, 5]        # u, w, uu, uw, ww (p excluded)
NOISE_REF = {0.02: 0.155, 0.05: 0.186, 0.075: 0.239, 0.1: 0.368}   # user's half-window estimate (upper)
WARM = {"pinn": os.path.join(E2_DIR, "meanflow_pinn_bc1.pt"),
        "dataonly": os.path.join(E2_DIR, "meanflow_dataonly.pt")}
SCALES = os.path.join(E2_DIR, "scales.json")


def val_cells(ncell, frac=VAL_FRAC, seed=mf.VAL_SEED):
    """Fixed validation cells (held out for every case)."""
    return mf.val_split(ncell, frac, seed)


def wake_distance(x, z):
    """Distance to the nearer of the two wake-line segments (x_s = 1.5, 2.0; eta in [-0.5, 0.5])."""
    d = np.full(len(x), np.inf)
    for xs in (1.5, 2.0):
        px, pz = xs, (xs - 1.0) * np.tan(mf.A)
        t = np.clip((x - px) * -mf.SA + (z - pz) * mf.CA, -0.5, 0.5)
        d = np.minimum(d, np.hypot(x - (px - t * mf.SA), z - (pz + t * mf.CA)))
    return d


def tag_name(tag, variant):
    return f"s1_{tag}" if variant == "a" else f"s1{variant}_{tag}"


class S1Trainer(mf.Trainer):
    def __init__(self, data, pde=True, scales=None, seed=0, n_hidden=6, n_neurons=160, variant="a"):
        super().__init__(data, scales=scales, pde=pde, w_bc_other=W_BC_OTHER, seed=seed, n_hidden=n_hidden,
                         n_neurons=n_neurons, val_frac=0.0, structure="quad")
        assert data["split"] == SPLIT and "base" in data["cases"]
        # cell-level validation split, tiled over the cases (rows = case index * ncell + cell)
        self.vcell = val_cells(self.ncell)
        self.val_mask = np.tile(self.vcell, len(self.cases))
        self.train_rows = np.flatnonzero(~self.val_mask)
        self.val_rows = np.flatnonzero(self.val_mask)
        self.val_frac = VAL_FRAC
        self.n_data = min(mf.N_DATA, len(self.train_rows))
        self.tcells = np.flatnonzero(~self.vcell)
        # change targets at the training DC values > 0, and their scales
        Y0 = data["cases"]["base"]["Y"]
        self.dq_cases = [c for c in self.cases if data["cases"][c]["dc"] > 0]
        self.dq_dc = np.array([data["cases"][c]["dc"] for c in self.dq_cases])
        self.dY = {c: mf.T(data["cases"][c]["Y"] - Y0).reshape(-1, 6) for c in self.dq_cases}
        top = [c for c in self.dq_cases if data["cases"][c]["dc"] == mf.DC_MAX][0]
        d10 = (data["cases"][top]["Y"] - Y0)[self.tcells]
        self.sigma_np = np.sqrt((d10 ** 2).mean(0))
        self.sigma = mf.T(self.sigma_np).reshape(1, -1)
        # variant: cell weights inside L_dq; w_dq (set by calibrate() for b and c)
        self.variant = variant
        self.cfg = VARIANT[variant]
        self.band = (self.wd_cells < BAND) | (wake_distance(data["x"], data["z"]) < BAND)
        self.cw_np = np.where(self.band, self.cfg["cell_weight"], 1.0)
        self.cw = mf.T(self.cw_np).reshape(-1)
        self.w_dq = W_DQ
        # reference-only change measure (p excluded, sigma over all cells of the window)
        d10a = data["cases"][top]["Y"] - Y0
        self.sigma_ref_np = np.sqrt((d10a[:, REF_VARS] ** 2).mean(0))
        self.sigma_ref = mf.T(self.sigma_ref_np).reshape(1, -1)
        self.vcells = np.flatnonzero(self.vcell)

    def dq_per_dc(self, cells, ref=False):
        """Per training DC > 0: mean over cells of cell weight * sum_c ((dq_net - dq_cfd) / sigma_c)^2.
        ref=True: the reference measure (u, w, uu, uw, ww; sigma_ref; no cell weight)."""
        cell = torch.as_tensor(cells, device=up.DEVICE)
        _, N1, N2 = self.net.parts(self.cx[cell], self.cz[cell])
        out = []
        for c, dc in zip(self.dq_cases, self.dq_dc):
            s = dc / mf.DC_MAX
            dq = s * N1 + s * s * N2           # q(DC) - q(0) exactly, for the quadratic structure
            if ref:
                out.append((((dq - self.dY[c][cell])[:, REF_VARS] / self.sigma_ref) ** 2).sum(1).mean())
            else:
                out.append((self.cw[cell] * (((dq - self.dY[c][cell]) / self.sigma) ** 2).sum(1)).mean())
        return out

    def dq_loss(self, cells):
        """L_dq: mean over the four training DC > 0 of dq_per_dc."""
        return sum(self.dq_per_dc(cells)) / len(self.dq_cases)

    def full(self, cells, ref=False, chunk=65536):
        """dq_per_dc over all the given cells, no gradients (chunked, weighted by chunk size)."""
        acc = np.zeros(len(self.dq_cases))
        with torch.no_grad():
            for i in range(0, len(cells), chunk):
                c = cells[i:i + chunk]
                acc += np.array([float(v) for v in self.dq_per_dc(c, ref)]) * len(c)
        return acc / len(cells)

    def train_data_loss(self, chunk=65536):
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(self.train_rows), chunk):
                r = self.train_rows[i:i + chunk]
                tot += float(self.data_loss(r)) * len(r)
        return tot / len(self.train_rows)

    def epoch0(self):
        """Training data loss (all training rows); L_dq per DC and mean (all training cells); reference per DC."""
        per = self.full(self.tcells)
        return {"data_train": self.train_data_loss(), "dq_per_dc": dict(zip(map(float, self.dq_dc), per)),
                "dq": float(per.mean()),
                "dq_ref_per_dc": dict(zip(map(float, self.dq_dc), self.full(np.arange(self.ncell), ref=True)))}

    def calibrate(self):
        e0 = self.epoch0()
        if self.cfg["calibrate"]:
            self.w_dq = e0["data_train"] / e0["dq"]
        e0["w_dq"] = self.w_dq
        return e0

    def val_loss(self, chunk=65536):
        """Variant a: data loss on the held-out rows. b, c: plus w_dq * L_dq on the held-out cells."""
        v = super().val_loss(chunk)
        if self.cfg["calibrate"]:
            v += self.w_dq * float(self.full(self.vcells).mean())
        return v

    def loss(self, stats=None):
        tot = super().loss(stats)
        cells = self.tcells[(self._rand(self.n_data) * len(self.tcells)).astype(int)]
        L = self.dq_loss(cells)
        if stats is not None:
            stats["dq"] = float(L)
        return tot + self.w_dq * L

    def fit_s1(self, ckpt, log):
        max_epochs, patience = self.cfg["max_epochs"], self.cfg["patience"]
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        sch = torch.optim.lr_scheduler.SequentialLR(
            opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=WARMUP),
                  torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_epochs - WARMUP, 0.0)],
            milestones=[WARMUP])
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        v0 = self.val_loss()
        self.best_val = (v0, 0)
        self.save(ckpt.replace(".pt", "_best.pt"), 0)
        print(f"  ep      0 | val {v0:.4e} (warm start)", flush=True)
        ep = 0
        for ep in range(1, max_epochs + 1):
            opt.zero_grad()
            st = {}
            loss = self.loss(st)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            opt.step()
            sch.step()
            if ep % VAL_EVERY == 0 or ep == max_epochs:
                st["val"] = self.val_loss()
                if self.variant != "a":
                    per = self.full(self.tcells)
                    ref = self.full(np.arange(self.ncell), ref=True)
                    st.update({f"dq{dc:g}": v for dc, v in zip(self.dq_dc, per)})
                    st.update({f"ref{dc:g}": v for dc, v in zip(self.dq_dc, ref)})
                if st["val"] < self.best_val[0]:
                    self.best_val = (st["val"], ep)
                    self.save(ckpt.replace(".pt", "_best.pt"), ep)
                st["lr"] = sch.get_last_lr()[0]
                peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan")
                print(f"  ep {ep:6d} | loss {loss.item():.4e} | " + " ".join(f"{k} {v:.3e}" for k, v in st.items())
                      + f" | {time.perf_counter() - t0:.0f} s | peak {peak:.0f} MB", flush=True)
                with open(log, "a") as f:
                    f.write(json.dumps({"ep": ep, "loss": loss.item(), **st, "s": time.perf_counter() - t0}) + "\n")
                if ep - self.best_val[1] >= patience:
                    print(f"  early stop at epoch {ep}: no improvement since epoch {self.best_val[1]}", flush=True)
                    break
            if ep % 5000 == 0:
                self.save(ckpt, ep)
        self.save(ckpt, ep)
        secs = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan")
        return {"epochs_run": ep, "seconds": secs, "s_per_epoch": secs / ep, "peak_mb": peak,
                "best_val": self.best_val[0], "best_val_epoch": self.best_val[1], "val_at_warm_start": v0}


def make_trainer(tag, variant="a"):
    pde = tag == "pinn"
    data = mf.load_training(DATA, SPLIT)
    scales = json.load(open(SCALES))
    tr = S1Trainer(data, pde=pde, scales=scales, variant=variant)
    warm = torch.load(WARM[tag], map_location=up.DEVICE, weights_only=False)
    assert warm.get("structure", warm["config"].get("structure")) == "quad" and warm["pde"] == pde, WARM[tag]
    tr.net.load_state_dict(warm["state"])
    return tr, data, scales, warm


def fmt_dc(d):
    return ", ".join(f"{dc:g}: {v:.4g}" for dc, v in d.items())


def train(tag, variant="a"):
    pde = tag == "pinn"
    name = tag_name(tag, variant)
    os.makedirs(OUT, exist_ok=True)
    tr, data, scales, warm = make_trainer(tag, variant)
    cfg = tr.cfg
    print(f"[{name}] S1{'' if variant == 'a' else variant} (version 4), {'PINN' if pde else 'data-only twin'}; cases "
          f"{ {c: v['dc'] for c, v in data['cases'].items()} }; never trained: "
          f"{mf.FRESH_PREFIXES + mf.FPLUS_PREFIXES}", flush=True)
    print(f"[{name}] warm start {WARM[tag]} (epoch {warm['epoch']}); PDE scales {scales}", flush=True)
    print(f"[{name}] sigma_c (RMS of Y(0.10) - Y(0) over {len(tr.tcells)} training cells): "
          + ", ".join(f"{v} {s:.6g}" for v, s in zip(mf.VARS, tr.sigma_np)), flush=True)
    if variant != "a":
        e0 = tr.calibrate()
        print(f"[{name}] epoch 0: training data loss {e0['data_train']:.6g}; L_dq {e0['dq']:.6g} (per DC "
              f"{fmt_dc(e0['dq_per_dc'])}); w_dq = {e0['w_dq']:.6g}; reference measure per DC "
              f"{fmt_dc(e0['dq_ref_per_dc'])} (noise estimate {fmt_dc(NOISE_REF)})", flush=True)
        print(f"[{name}] L_dq cell weight {cfg['cell_weight']} on {int(tr.band.sum())} band cells "
              f"(wall distance or wake-line distance < {BAND})", flush=True)
        json.dump(e0, open(os.path.join(OUT, f"{name}_epoch0.json"), "w"), indent=1)
    print(f"[{name}] weights: data {mf.W_DATA} (footprint {mf.W_DATA_FOOTPRINT}), change loss {tr.w_dq:.6g}, pde "
          f"{mf.W_PDE if pde else 0}, wall {mf.W_WALL}, far field {mf.W_FF} (DC without data {W_BC_OTHER}), outflow "
          f"{mf.W_OUT}, positivity {mf.W_POS}, dR {mf.W_DR_STRONG}/{mf.W_DR_WEAK}", flush=True)
    print(f"[{name}] validation: {len(tr.val_rows)} rows = {tr.vcell.sum()} cells x {len(tr.cases)} cases"
          f"{' + w_dq L_dq on the held-out cells' if cfg['calibrate'] else ''}; Adam lr {LR}, warm-up {WARMUP}, "
          f"cosine to 0 over {cfg['max_epochs']}, patience {cfg['patience']}", flush=True)
    ckpt = os.path.join(OUT, f"{name}.pt")
    log = os.path.join(OUT, f"{name}_log.jsonl")
    if os.path.exists(log):
        os.remove(log)
    info = tr.fit_s1(ckpt, log)
    info["w_dq"] = tr.w_dq
    print(f"[{name}] {info}", flush=True)
    json.dump(info, open(os.path.join(OUT, f"{name}_info.json"), "w"), indent=1)


def stepa():
    """Epoch-0 numbers for S1b and S1c (PINN and twin), no training."""
    out = {}
    for tag in ("pinn", "dataonly"):
        for variant in ("b", "c"):
            tr, *_ = make_trainer(tag, variant)
            e0 = tr.calibrate()
            e0["band_cells"] = int(tr.band.sum())
            out[tag_name(tag, variant)] = e0
            print(f"{tag_name(tag, variant)}: data_train {e0['data_train']:.6g}; L_dq {e0['dq']:.6g}; per DC "
                  f"{fmt_dc(e0['dq_per_dc'])}; w_dq {e0['w_dq']:.6g}; ref per DC {fmt_dc(e0['dq_ref_per_dc'])}",
                  flush=True)
    print("sigma_c:", ", ".join(f"{v} {s:.6g}" for v, s in zip(mf.VARS, tr.sigma_np)))
    print("sigma_ref (all cells; u, w, uu, uw, ww):", ", ".join(f"{s:.6g}" for s in tr.sigma_ref_np))
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "stepa.json"), "w"), indent=1)


def launch(jobs):
    flags = 0x00008000 if os.name == "nt" else 0          # ABOVE_NORMAL_PRIORITY_CLASS
    procs = {}
    for tag, variant in jobs:
        name = tag_name(tag, variant)
        fh = open(os.path.join(OUT, f"train_{name}.log"), "w")
        procs[name] = (subprocess.Popen([sys.executable, os.path.abspath(__file__), "train", "--tag", tag,
                                         "--variant", variant],
                                        stdout=fh, stderr=subprocess.STDOUT, creationflags=flags), fh)
        print(f"started {name}: pid {procs[name][0].pid} at {time.strftime('%H:%M:%S')}", flush=True)
    for name, (p, fh) in procs.items():
        rc = p.wait()
        fh.close()
        print(f"{name} finished, exit {rc} at {time.strftime('%H:%M:%S')}", flush=True)


def run():
    os.makedirs(OUT, exist_ok=True)
    launch([("pinn", "a"), ("dataonly", "a")])


def runbc():
    """The two PINN variants in parallel, then the two twins."""
    os.makedirs(OUT, exist_ok=True)
    launch([("pinn", "b"), ("pinn", "c")])
    launch([("dataonly", "b"), ("dataonly", "c")])


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "runbc", "stepa", "train"))
    ap.add_argument("--tag", choices=("pinn", "dataonly"))
    ap.add_argument("--variant", choices=("a", "b", "c"), default="a")
    a = ap.parse_args(argv[1:])
    if a.cmd == "train":
        train(a.tag, a.variant)
    else:
        {"run": run, "runbc": runbc, "stepa": stepa}[a.cmd]()


if __name__ == "__main__":
    main(sys.argv)
