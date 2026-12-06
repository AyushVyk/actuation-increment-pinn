"""
Smoke run of the CFD-anchored training path (ANCHOR = "cfd", BC_SOURCE =
"cfd"): 200 Adam epochs with the production point counts (n_colloc 3072,
N_DATA rows), warmup scaled to 200 epochs, then the compare_cfd hook.
Reports seconds per epoch, peak GPU memory and the initial magnitude of every
loss term. Writes to a temporary directory.

Usage:  py tests/smoke_cfd.py [N_DATA]
Not collected by pytest (GPU, about a minute).
"""
import csv
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "surrogate")]
os.chdir(ROOT)

import torch  # noqa: E402
import unsteady_pinn as up  # noqa: E402

RE, AOA, N_EP = 450_000.0, 5.0, 200


def main():
    n_data = int(sys.argv[1]) if len(sys.argv) > 1 else up.N_DATA
    out = tempfile.mkdtemp(prefix="aeolus_smoke_cfd_")
    up.steady.GEOMETRY = "smooth"
    torch.manual_seed(0)
    anchor, cfd, ref = up.make_supervision(RE, AOA, "cfd", "cfd", n_data=n_data)
    assert anchor is None and cfd.fields is not None and cfd.bc is not None
    print(f"ANCHOR cfd, BC_SOURCE cfd, N_DATA {n_data}, W_DATA {up.W_DATA}; "
          f"dropped {cfd.fields.n_dropped} of {cfd.fields.n_total} cells "
          f"({cfd.fields.dropped_xz.tolist()}) -> {out}")
    model = up.UnsteadyPINN(up.BurstBodyForce(anchor_Re=RE)).to(up.DEVICE)
    timer = up.PhaseTimer()
    terms = os.path.join(out, "smoke_terms.csv")
    up.train_adam(model, RE, AOA, n_epochs=N_EP, warmup_epochs=round(5000 * N_EP / 80000),
                  checkpoint_path=os.path.join(out, "smoke_ckpt.pt"), anchor=anchor,
                  timer=timer, log=up.LossLog(os.path.join(out, "smoke_loss.csv")),
                  cfd=cfd, ref=ref, terms_path=terms, log_every=50)
    st = timer.state
    with open(terms, newline="") as f:
        rows = list(csv.DictReader(f))
    print("\n=== SMOKE SUMMARY ===")
    print(f"{N_EP} epochs: {st['adam_s']:.1f} s ({st['adam_s'] / N_EP:.3f} s/epoch, "
          f"incl. one lift check), peak GPU {st['adam_peak_mem_mb']:.0f} MB")
    print("loss terms (unweighted; weights pde %.1f, wall %.1f, far field/outflow %.1f, "
          "IC %.1f, data %.1f):" % (up.W_PDE, up.W_BC, up.W_FS, up.W_IC, up.W_DATA))
    for r in rows:
        print("  ep %5s loss %s | %s" % (r["step"], r["loss"],
              " ".join(f"{k[2:]} {r[k]}" for k in up.TermLog.TERMS if r[k])))
    up._run_compare(model, RE, AOA, out, "smoke_", "final")


if __name__ == "__main__":
    main()
