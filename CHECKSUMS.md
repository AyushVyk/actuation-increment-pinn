# Checksums of the data and checkpoints used by the paper

None of these files is in the repository (see README.md, "Data availability"). They are available from the authors on
request. Paths are relative to the repo root, where the code expects them.

md5 values were computed from the files on 4 Dec 2026.

## Frozen checkpoints

| Paper name | Code name | File | md5 |
|---|---|---|---|
| AF-PINN | S2 | `anchor points/surrogate_s2/s2_pinn.pt` | `bc375e72ff027cd6b8eee0b17f03d8bb` |
| AF-DON | S2-twin | `anchor points/surrogate_s2/s2_twin.pt` | `5965086ab066bbbed34f8505c94d78f7` |
| CF-PINN | S3 | `anchor points/surrogate_s3/s3_pinn.pt` | `8c0597d8ec2fe04564b8ede649e23ed6` |
| CF-DON | S3-twin | `anchor points/surrogate_s3/s3_twin.pt` | `1648e8a9d83a32de3f1dfaf5b6ba4164` |
| CF-DON-L | twin-B | `anchor points/surrogate_s3/s3_twin_b.pt` | `66a27c666630ce741590e8714cd96850` |
| CF-PINN-L | PINN-B | `anchor points/surrogate_s3/s3_pinn_b.pt` | `85916a29ef9dac55e3c873e918af918f` |
| (not named) | pinn_bc1 (E2, far field 1.0) | `anchor points/meanflow_final/e2/meanflow_pinn_bc1.pt` | `948a0096ab707e2b71cade6d8799a162` |
| (not named) | E2 PINN (far field 0.1) | `anchor points/meanflow_final/e2/meanflow_pinn.pt` | `5b516fbf7d50daa40ca08febbc188fec` |
| (not named) | E2 twin | `anchor points/meanflow_final/e2/meanflow_dataonly.pt` | `5510235271cd8a020c2b1e86bd3e317e` |
| (not named) | S1b PINN | `anchor points/surrogate_s1/s1b_pinn_best.pt` | `74dd9f71a2d31e09a0ffb34e32062f86` |
| (not named) | S1b twin | `anchor points/surrogate_s1/s1b_dataonly_best.pt` | `032180e1ff45d6bc352bd3f42cef6394` |

## Data files

| Content | File | md5 |
|---|---|---|
| Training means, [20, 40]: base and DC 0.02, 0.05, 0.075, 0.10 at F+ = 1, plus F+ 0.33 and 3 at DC 0.05 | `anchor points/meanflow_data/final/meanflow_final_20_40.npz` | `536088b50b049e2e1124425bd706125a` |
| Its force reference | `anchor points/meanflow_data/final/reference_20_40.json` | `55f55bd45dba148453ea6bcd59c367f1` |
| T1 means (DC 0.035, 0.06), first fresh file | `anchor points/meanflow_data/fresh/meanflow_fresh_20_40.npz` | `8172e7d931956e81dca70250f5c802b8` |
| T1 force reference | `anchor points/meanflow_data/fresh/reference_fresh_20_40.json` | `42ce9e286275a46413cdaa0739fd6c5a` |
| T2 means (DC 0.0275, 0.085), bundle7 file | `anchor points/meanflow_data/fresh7/meanflow_fresh_20_40.npz` | `e567ea58c36591b85b05f5060972917e` |
| T2 force reference (nine DCs, pair SEs) | `anchor points/meanflow_data/fresh7/reference_fresh_20_40.json` | `c037000b6468485699d12f87c408fd5a` |
| S3 base-flow gradients (amendment A) | `anchor points/s3_inputs/s3_base_grad.npz` | `6699bcf2fa6e084534a67c8882d66edb` |
| S3 residual scales, check P1 | `anchor points/s3_inputs/s3_P1.json` | `2a726941f954f4328e3a86624c4e5128` |
| E2 PDE scales (used by S2) | `anchor points/meanflow_final/e2/scales.json` | `8464d007283e7aa77e482f0c989f45ab` |
| Fig. 3 data | `anchor points/paper_figures/fig3_data.json` | `08b980d714ab11d6b1e333704d033698` |
| Fig. 4 data | `anchor points/paper_figures/fig4_data.npz` | `6ea15242e58f9af8d72f2ed07656c667` |
| Fig. 4 RMS values | `anchor points/paper_figures/fig4_rms.json` | `35aee24eb5c1b984b1ae14dea8cea9c2` |
| Production mesh, 47,909 cells (CFD input) | `inputs/coarse_mesh_polyMesh.tar.gz` (from aeolus_cfd_code.zip) | `75a7d3619c09552fb1c041b39ea9edf1` |

## Archives as received

| File | md5 |
|---|---|
| `aeolus_cfd_code.zip` (this repo's cfd/, analysis/, paper/ and the mesh) | `549230bd3926a3aaf32fae7b0b648e2c` |
| `aeolus_meanflow_fresh_20_40.zip` (T1 data) | `fa7c6e8d434c28762aa8c54e848c735c` |
| `aeolus_meanflow_fresh7_20_40.zip` (T2 data) | `63ee007b2dfecfb7980e5cf6f2b23e78` |
| `s3_inputs.zip` (S3 inputs) | `61a584b7d00eaaf26c8161ae525383e6` |

Restart snapshots of the CFD runs: `cfd/restart_md5.txt`.

Check on Linux or Git Bash: `md5sum "anchor points/surrogate_s3/s3_pinn.pt"`; PowerShell:
`Get-FileHash -Algorithm MD5 "anchor points\surrogate_s3\s3_pinn.pt"`.
