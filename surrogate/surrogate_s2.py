"""Surrogate amendment S2 (configuration version 6, 2 Dec 2026): the E2 pinn_bc1 recipe exactly (FROZEN_CONFIG.md
version 2 + Amendments 1 and 2: quadratic output in s = DC/0.10, far field 1.0 at DC without data, the E2 t3 PDE scales,
80,000 epochs, Adam lr 1e-3 with 1,000-epoch warm-up and cosine to 1e-6, seed 0, 6 x 160 sine network, the same sampling,
final checkpoint), trained from scratch, with ONE change: the training data are all five F+ 1 cases (base, dc002, dc005,
dc0075, dc010) minus the fixed 10% cell validation split used in S1. No change loss, no loss on integrated forces.

S2-twin: the same with the PDE terms off (far field 1.0), so the only difference from S2 is the physics.

Validation (data loss on the split) is logged every 500 epochs for information; the final checkpoint is used.

    py surrogate_s2.py run                  # S2 and S2-twin in parallel, AboveNormal
    py surrogate_s2.py train --tag pinn|twin
"""
import os
import sys
import json
import time
import argparse
import subprocess

import numpy as np

import unsteady_pinn as up
import meanflow as mf
import surrogate_s1 as s1

DATA = s1.DATA
SPLIT = "s1"                        # base, dc002, dc005, dc0075, dc010
SCALES = s1.SCALES                  # E2 t3 scales
OUT = os.path.join("anchor points", "surrogate_s2")
EPOCHS, LR, WARMUP = 80_000, 1e-3, 1000
W_BC_OTHER = 1.0                    # the pinn_bc1 far-field weight


class S2Trainer(mf.Trainer):
    """mf.Trainer (version 2) with the S1 cell-level validation split (the same 10% of cells held out for every case)."""

    def __init__(self, data, pde=True, scales=None, seed=0, n_hidden=6, n_neurons=160):
        super().__init__(data, scales=scales, pde=pde, w_bc_other=W_BC_OTHER, seed=seed, n_hidden=n_hidden,
                         n_neurons=n_neurons, val_frac=0.0, structure="quad")
        assert data["split"] == SPLIT
        self.vcell = s1.val_cells(self.ncell)
        self.val_mask = np.tile(self.vcell, len(self.cases))
        self.train_rows = np.flatnonzero(~self.val_mask)
        self.val_rows = np.flatnonzero(self.val_mask)
        self.val_frac = s1.VAL_FRAC
        self.n_data = min(mf.N_DATA, len(self.train_rows))


def train(tag):
    pde = tag == "pinn"
    os.makedirs(OUT, exist_ok=True)
    data = mf.load_training(DATA, SPLIT)
    scales = json.load(open(SCALES))
    tr = S2Trainer(data, pde=pde, scales=scales)
    print(f"[s2_{tag}] S2 (version 6), {'PINN' if pde else 'data-only twin'}, from scratch; cases "
          f"{ {c: v['dc'] for c, v in data['cases'].items()} }; never trained: "
          f"{mf.FRESH_PREFIXES + mf.FPLUS_PREFIXES}", flush=True)
    print(f"[s2_{tag}] PDE scales {scales}; far field at DC without data {W_BC_OTHER}; validation {len(tr.val_rows)} rows "
          f"= {tr.vcell.sum()} cells x {len(tr.cases)} cases; data rows/step {tr.n_data}; {EPOCHS} epochs, lr {LR}, "
          f"warm-up {WARMUP}, cosine to 1e-6, seed 0; final checkpoint", flush=True)
    ck = os.path.join(OUT, f"s2_{tag}.pt")
    log = os.path.join(OUT, f"s2_{tag}_log.jsonl")
    if os.path.exists(log):
        os.remove(log)
    info = tr.fit(EPOCHS, lr=LR, warmup=WARMUP, ckpt=ck, log=log)
    print(f"[s2_{tag}] {info}", flush=True)
    json.dump(info, open(os.path.join(OUT, f"s2_{tag}_info.json"), "w"), indent=1)


def run():
    os.makedirs(OUT, exist_ok=True)
    flags = 0x00008000 if os.name == "nt" else 0          # ABOVE_NORMAL_PRIORITY_CLASS
    procs = {}
    for tag in ("pinn", "twin"):
        fh = open(os.path.join(OUT, f"train_s2_{tag}.log"), "w")
        procs[tag] = (subprocess.Popen([sys.executable, os.path.abspath(__file__), "train", "--tag", tag],
                                       stdout=fh, stderr=subprocess.STDOUT, creationflags=flags), fh)
        print(f"started s2_{tag}: pid {procs[tag][0].pid} at {time.strftime('%H:%M:%S')}", flush=True)
    for tag, (p, fh) in procs.items():
        rc = p.wait()
        fh.close()
        print(f"s2_{tag} finished, exit {rc} at {time.strftime('%H:%M:%S')}", flush=True)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "train"))
    ap.add_argument("--tag", choices=("pinn", "twin"))
    a = ap.parse_args(argv[1:])
    train(a.tag) if a.cmd == "train" else run()


if __name__ == "__main__":
    main(sys.argv)
