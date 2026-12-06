# Learning the Actuation Increment: Physics-Informed Surrogates for Predictive Plasma Flow Control

**Paper:** the arXiv identifier will be added soon.

Code for the paper *Learning the Actuation Increment: Physics-Informed Surrogates for Predictive Plasma Flow Control* by
Ayush B. Vyakaranam, Vaibhav Chandra Nagulakunta Venkata, Preetam Komareddy, Manvir Singh Gulati and Vyas Sriram.
The paper asks whether a neural surrogate can reproduce the small change that burst-modulated plasma actuation makes
to the mean flow. Two-dimensional laminar OpenFOAM simulations of the SD7080 airfoil at Re = 450,000 and 5° incidence,
at nine duty cycles up to 0.10, provide the time-mean fields and Reynolds stresses over t = [20, 40].
- **Absolute-field network:** a physics-informed network that predicts the absolute mean fields (AF-PINN) gets the sign
  of the wake-drag change wrong.
- **Change-field network:** a network that learns the increment over the simulated baseline and imposes the momentum
  equations in difference form (CF-PINN) passes acceptance criteria fixed before the test simulations, at two unseen
  duty cycles.
- **Comparisons:** each network is compared with a matched data-only twin and with a quadratic fit to the CFD changes.

## Layout

```
README.md            this file
CHECKSUMS.md         md5 of every frozen checkpoint and data file the paper uses
requirements.txt     Python packages (training environment) and the CFD environment
cfd/                 OpenFOAM case generation (make_case.py), batch runner (run_batch.sh), post-processing
                     (postproc.py, compute_means.py), plasmaBurstForce fvOption source, GCP scripts, mesh scripts
analysis/            build_fresh7.py (test-set files), diag4.py (momentum budget), s3prep.py + mesh_ops.py (S3 inputs)
surrogate/           training, evaluation and figure code, and the shared modules it imports
paper/               figure scripts and figure PDFs
tests/               pytest suite (surrogate/ modules)
xflr5_baselines/     XFLR5 polars of the SD7080 (small text input tables, read by surrogate/2d_ns_pinn.py at import)
```

## Name map (paper name = code name)

| Paper | Code | What it is |
|---|---|---|
| AF-PINN | S2 | absolute-field PINN (`surrogate/surrogate_s2.py`, recipe of E2 `pinn_bc1`) |
| AF-DON | S2-twin | its data-only twin |
| CF-PINN | S3 | change-field PINN (`surrogate/surrogate_s3.py`, tag `pinn`) |
| CF-DON | S3-twin | its data-only twin (tag `twin`) |
| CF-DON-L | twin-B | the CF-DON at peak learning rate 1e-4 (tag `twin_b`) |
| CF-PINN-L | PINN-B | the CF-PINN at peak learning rate 1e-4 (tag `pinn_b`) |
| QF6 | quad | quadratic through zero fitted to the six CFD changes (`surrogate_eval_s3.Quad6`) |
| T1 | first fresh test set | DC 0.035 and 0.06 (`meanflow_data/fresh/`); CF training data for S3 |
| T2 | bundle7 test set | DC 0.0275 and 0.085 (`meanflow_data/fresh7/`); held out for every model |

## How to reproduce

All Python commands below run from the repo root unless a step says otherwise. The data paths are relative to the
root: the code reads and writes `anchor points/...`. Running a script as `py surrogate/<script>.py` puts `surrogate/`
on the import path, so no install step is needed beyond `requirements.txt`. On Linux, use `python` instead of `py`.

### 1. CFD (`cfd/`)

The simulations ran on a Google Cloud VM (`e2-highcpu-32`, Ubuntu 24.04, OpenFOAM v1912 from apt).
1. **Mesh:** the production mesh is `inputs/coarse_mesh_polyMesh.tar.gz` (47,909 cells; not in the repo, see CHECKSUMS.md).
   `cfd/mesh/build_mesh.sh FAN` rebuilds a mesh with gmsh, but the fan-element count that produced the production mesh
   was not recorded, so use the tarball.
2. **Actuator source:** `cfd/plasmaBurstForce/` holds the fvOption source (.C/.H), which builds with `wmake` against
   OpenFOAM v1912.
   - The `Make/files` and `Make/options` it needs are not in this repository.
   - The CFD bundles carried a prebuilt `lib/libplasmaBurstForce.so`, which `run_batch.sh` loads.
3. **One case:**
   ```
   python3 cfd/make_case.py CASE_DIR --re 450000 --aoa 5 --fplus 1 --dc 0.05 --and 2.634 --tend 40 \
       --polymesh PATH/polyMesh --lib PATH/libplasmaBurstForce.so --geom cfd/sd7080_geom.json
   ```
4. **Batch on the VM:**
   - `bash cfd/gcp/launch_create_vm.sh` creates the VM and installs OpenFOAM.
   - `bash cfd/gcp/launch7.sh` runs a bundle (`cfd/run_batch.sh` with `cfd/jobs_long.txt`; restart snapshots are
     checked against `cfd/restart_md5.txt`).
   - `bash cfd/gcp/status7.sh` reports progress, and `bash cfd/gcp/fetch7.sh` downloads `results.tar.gz`.
   - `bash cfd/gcp/cleanup.sh` deletes the VM, NAT and router.
5. **Post-processing**, run by `run_batch.sh` for each case:
   ```
   python3 cfd/postproc.py CASE_DIR --avg-start 20 --out CASE_DIR/post_L
   python3 cfd/compute_means.py CASE_DIR --start 20 --end 40 --out CASE_DIR/means.npz
   ```

### 2. Training and test files (`analysis/`)

The paths inside `analysis/diag4.py`, `mesh_ops.py` and `s3prep.py` start at `AEOLUS_CFD_ROOT`, the folder holding
the CFD runs. It defaults to `/home/user/cfd`.
```
python3 analysis/build_fresh7.py --fresh-runs RUNS7 --b5-runs gcp_results5/runs \
    --final "anchor points/meanflow_data/final/meanflow_final_20_40.npz" \
    --case act_450k_a5_F1_DC00275_L:dc00275:0.0275 --case act_450k_a5_F1_DC0085_L:dc0085:0.085 \
    --out "anchor points/meanflow_data/fresh7"
cd analysis && AEOLUS_CFD_ROOT=/path/to/cfd python3 s3prep.py      # writes s3_base_grad.npz and s3_P1.json here
```
- **build_fresh7.py:** add `--known` cases as described in its docstring.
- **s3prep.py:** copy its outputs to `anchor points/s3_inputs/`. It must run inside `analysis/` because it loads
  `mesh_ops.py` from the working directory.
- **Training file:** `meanflow_final_20_40.npz` and `reference_20_40.json` come from the bundle5 runs, using the same
  post-processing as above.
- **Check:** compare every file with CHECKSUMS.md.

### 3. Training and evaluation (`surrogate/`)

Run in this order (each step writes under `anchor points/`):
```
py surrogate/meanflow_e2.py run                 # E2: pinn, pinn_bc1, data-only twin
py surrogate/surrogate_s1.py runbc              # S1b/S1c
py surrogate/surrogate_s2.py run                # AF-PINN (S2) and AF-DON (S2-twin)
py surrogate/surrogate_eval_s2.py select
py surrogate/surrogate_eval_s2.py fresh         # S2 on T1
py surrogate/surrogate_s3.py checks             # P1-P3
py surrogate/surrogate_s3.py run                # CF-PINN (S3) and CF-DON (S3-twin); both wait after the warm-up
                                                # for anchor points/surrogate_s3/N.json, written by hand: {"N": 100000}
py surrogate/surrogate_s3.py train --tag twin_b --after-pinn      # CF-DON-L
py surrogate/surrogate_s3.py train --tag pinn_b                   # CF-PINN-L
py surrogate/surrogate_eval_s3.py run           # CF-PINN, CF-DON, QF6, AF-PINN, pinn_bc1 on T2 -> eval_s3.json
py surrogate/surrogate_eval_s3.py twin_b        # -> eval_s3_twin_b.json
py surrogate/surrogate_eval_s3.py pinn_b        # -> eval_s3_pinn_b.json
py -m pytest -q                                 # test suite
```
- **md5 checks:** the evaluation scripts check every checkpoint's md5 against the frozen values and stop on a mismatch.
- **Reproducing the evaluation:** with the frozen checkpoints in place, `py surrogate/surrogate_eval_s3.py run` gives a
  CF-PINN force score (Σ err/tol over the eight scored rows) of 2.132.

### 4. Figures and paper (`paper/`)

```
py surrogate/paper_figures.py all               # Figs. 3 and 4: PDFs, PNGs and their data in anchor points/paper_figures/
cd paper
python3 make_fig3.py                            # restyled Fig. 3; needs figs/fig3_data.json (copy from anchor points/paper_figures/)
python3 make_figs.py                            # Fig. 1 (fig_sweep); needs cfd_table.json (built from the reference jsons)
```
The paper source is on arXiv.
- **Figures in the repo:** the PDFs in `paper/figs/` are the ones the paper uses.
- **Missing scripts:** the script that builds `cfd_table.json` and the one that draws `fig_du.pdf` are not in this
  repository.

## Data availability

The CFD data, the training and test files, the checkpoints and the evaluation outputs are not in this repository.
- **What is kept outside:** the files the paper uses, each listed with its md5 in [CHECKSUMS.md](CHECKSUMS.md). They
  are:
  - the training file
  - the T1 and T2 test files and their force references
  - the S3 inputs
  - the frozen checkpoints of every model named above
  - the figure data
  - the 47,909-cell production mesh (`inputs/coarse_mesh_polyMesh.tar.gz` from the CFD code package)
- **Not kept:** the raw OpenFOAM time directories, which are not archived here.
- **Access:** all data and checkpoints are available from the authors on request.

## Licence

Copyright (c) 2026 the authors. All rights reserved. The code is published for reading and for reproducing the
paper's results. No licence to use, modify or redistribute it, and no patent licence, is granted. Contact
ayush.vyk@gmail.com for permissions.

## Citation

```
@misc{vyakaranam2026actuation,
  title         = {Learning the Actuation Increment: Physics-Informed Surrogates for Predictive Plasma Flow Control},
  author        = {Vyakaranam, Ayush B. and Nagulakunta Venkata, Vaibhav Chandra and Komareddy, Preetam and
                   Gulati, Manvir Singh and Sriram, Vyas},
  year          = {2026}
}
```
The arXiv identifier will be added soon.
