# Anisotropic vEM (`40×8×8 nm`) Neuron Instance Segmentation Postprocessing & Diagnostic Benchmarks (Frozen Official `SegNeuronModel.ckpt`)

This repository contains the reproducible Python scripts and summary JSON metrics from our systematic diagnostic, error-attribution, and postprocessing experiments on anisotropic vEM (`vol10` & `vol11`, `40/8/8 nm`) starting from **frozen official `SegNeuronModel.ckpt`** predictions.

> **Data & Privacy Note**: No raw EM volumes, ground-truth masks, model weights, or binary prediction caches are included in this repository — only clean experiment scripts (`scripts/`) and aggregate JSON metrics (`results/`).

## Repository Index

### Core Shared Infrastructure & Baselines
- [`scripts/infer_vol10_roi_official.py`](scripts/infer_vol10_roi_official.py) — Frozen official `SegNeuronModel.ckpt` FP32 ROI sliding-window inference (`crop=(20,128,128)`, `stride=(10,64,64)`).
- [`scripts/01_build_shared_rag.py`](scripts/01_build_shared_rag.py) — Shared 2D distance-transform watershed (`FRMC` default), 3D RAG, sparse exact GT contingency tables, and Superpixel Oracle floor $H(G_{\rm gt}\mid V)$.
- [`scripts/p0_features.py`](scripts/p0_features.py) — Order-invariant edge/node feature extractor (`F1_aff12`, `F2`, `F3`) + exact pure-NumPy `binary_edge_metrics`.
- [`scripts/07_fair_baselines_and_calibration_decomp.py`](scripts/07_fair_baselines_and_calibration_decomp.py) → [`results/part1_fair_baselines_results.json`](results/part1_fair_baselines_results.json) — Fair matched-space baselines (`MC_bprob_RAMA`, `DirBeta`, `1D Isotonic`, Beier-2017 `MC_RF12_RAMA = 0.4544`, `WZ_HGB12 = 0.4593`).
- [`scripts/08_error_attribution_and_oracle_audit.py`](scripts/08_error_attribution_and_oracle_audit.py) & [`scripts/08b_missing_gap_anatomy.py`](scripts/08b_missing_gap_anatomy.py) → [`results/part2_error_attribution_results.json`](results/part2_error_attribution_results.json), [`results/part2b_missing_gap_anatomy.json`](results/part2b_missing_gap_anatomy.json) — Full error attribution & `Clean Skip-Z2` oracle ceiling (`-0.1404` VI on `vol11`).
- [`scripts/09_decouple_aff_bound_check.py`](scripts/09_decouple_aff_bound_check.py) → [`results/step1_decouple_results.json`](results/step1_decouple_results.json) — Decoupled `aff` vs `min(aff, bound)` check (`MC_D2_DualAff25_RAMA = 0.4525`).

### Stage-2 Reconnection Prototype & Decisive Diagnostics (`E1–E4`)
- [`scripts/tlqm_pipeline.py`](scripts/tlqm_pipeline.py) & [`scripts/10_tlqm_vol10_cv_and_vol11_eval.py`](scripts/10_tlqm_vol10_cv_and_vol11_eval.py) → [`results/tlqm_summary.json`](results/tlqm_summary.json) — 48-dim Trajectory-Lifted Quotient Multicut (`TLQM-v2`: `0.4544 → 0.4338` on `vol11`).
- [`scripts/11_e3_and_e2_diagnostics.py`](scripts/11_e3_and_e2_diagnostics.py) → [`results/e3_and_e2_results.json`](results/e3_and_e2_results.json) — **E3** (`vol11` `holefill64` consistency: `0.0000` VI delta) & **E2** (Candidate-Set GT Oracle Ceiling `-0.0978 ~ -0.1099`; 1-hop physical Z ceiling `-0.1565`).
- [`scripts/12_e4_elf_lifted_multicut.py`](scripts/12_e4_elf_lifted_multicut.py) → [`results/e4_elf_lmc_results.json`](results/e4_elf_lmc_results.json) — **E4**: Standard Beier-2017 `elf` superpixel Lifted Multicut (`GAEC` & `GAEC+KL`: `0.4552–0.4736`).
- [`scripts/13_e1_strided_skipz_inference.py`](scripts/13_e1_strided_skipz_inference.py) → [`results/e1_strided_skipz_results.json`](results/e1_strided_skipz_results.json) — **E1**: Test-time strided skip-Z (`stride_z = 2, 3`) frozen inference + SLMC (`0.4623–0.4824`).
- [`scripts/14_e1_followup_rectified_probe.py`](scripts/14_e1_followup_rectified_probe.py) — **Path X Step 1**: Trajectory-sheared dual-stride frozen `SegNeuron` probe on 5,595 `vol10` candidates (falsified: `AUC = 0.35–0.44`).

### Fixed-Graph 4-Way Energy Attribution & 3D Physical Boundary Thickness (`Path Y`)
- [`scripts/15_path_y_step1_fixed_graph_energy_audit.py`](scripts/15_path_y_step1_fixed_graph_energy_audit.py) & [`scripts/15b_path_y_scale_and_area_check.py`](scripts/15b_path_y_scale_and_area_check.py) → [`results/path_y_step1_audit_results.json`](results/path_y_step1_audit_results.json) — **Path Y Step 1**: Exact lazy-cut HiGHS MILP 4-way attribution (`Type 4 solver error = 0.0%`), exact Bell-partition LP $\varepsilon_\infty(M,T) = 0.0000$ on $t=3,4$ low-`bound` junctions, and area-matched band-vs-thin-process AUC (`0.9506`).
- [`scripts/16_thickness_compute_and_ablation.py`](scripts/16_thickness_compute_and_ablation.py) → [`results/thickness_ablation_results.json`](results/thickness_ablation_results.json) — GPU 3D Structure-Tensor inclination-corrected physical thickness `D_phys = D_xy · |n_xy|` + fair 5-way ablation (`B0=0.4728`, `B1_intensity=0.4901`, `B2_apparent=0.4553`, `B3_phys3D=0.4458`, `vol10=0.2998`).
