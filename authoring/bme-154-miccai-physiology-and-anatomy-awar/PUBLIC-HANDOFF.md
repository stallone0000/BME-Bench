# Public Handoff Manifest — `bme-154-miccai-physiology-and-anatomy-awar`

**Handoff Revision**: Role A Repair Pass 1 (resolving `ORACLE_DZ_LOCK_AND_BIFOCAL_FAILURE`, `ORACLE_HEADROOM_BELOW_15PCT_CONTRACT_OVERFIT`, and `VERIFIER_TIMEOUT_BELOW_4X_ORACLE`).

## Day-1 Anonymity & Zero-Provenance Confirmation
Audited every public file under `tasks/bme-154-miccai-physiology-and-anatomy-awar/{instruction.md,task.toml,environment/**}` via case-insensitive recursive `grep -rnEi`:
- Zero paper titles, author names, venues/conferences/journals, DOIs, arXiv IDs, or GitHub/GitLab URLs.
- Zero hospital/institution/lab identifiers, personal usernames, hostnames, internal groups, `/data/shared` paths, or domestic mirror URLs.
- `task.toml` sets `verifier.timeout_sec = 900.0` (matching `CONTRACT.md` Section 6, `>= 6.8x` repaired oracle verification time of `131.5 s`), `gpus = 1`, and omits `[verifier.environment]` per Harbor 0.28.0 contract.
- `CONTRACT.md` Section 5.1 Dual-Lock thresholds are preserved intact (`mean_dice_scar_mi >= 0.750`, `mean_dice_bz_mi >= 0.630`, `mean_tm_mae_mi <= 0.032`, `mean_ep_comp_err <= 0.192`, `mean_fwd_nrmse <= 0.112`, `min_dice_scar_mi >= 0.500`, `max_tm_mae_mi <= 0.105`, `max_ep_comp_err <= 0.580`, `max_fwd_nrmse <= 0.340`, `phenotype_acc_mi >= 0.920`, `total_rv_fp == 0`, `max_bz_viol == 0.0`, `max_healthy_burden <= 0.010`, `max_self_cons <= 1e-4`), now cleared with `+17.5%` to `+29.7%` honest headroom by the repaired oracle across independent simultaneous-confounder cohorts while defeating all 5 wrong controls.

## SHA-256 Checksums of All Public Task Files

| SHA-256 | Relative Path (`tasks/bme-154-miccai-physiology-and-anatomy-awar/`) |
|---|---|
| `b19581727884c6fcdba328b5bde2c113483dae6b883b9e81f76f1e9429728063` | `instruction.md` |
| `31f7103720ba2240e33fb66ca59bcac38e25b6651ac01871b906782a7977b7bc` | `task.toml` |
| `71dcceb27278b66a3d7398dd3bee0bbcd65244c686875a8e6d7ca115c950dd02` | `environment/CONTRACT.md` |
| `669fc6910250b92d8969911df0f431a69f5cc46bfef0ce5087990b0dcc34de5b` | `environment/Dockerfile` |
| `45ea12f3496ee3dc6d1ae7b684575de80ed7261ad9da3ffd28645d4d77641ef4` | `environment/check_smoke.py` |
| `65cc703ddcce028642892a6e41488c9015b3bbb995ccf34ba4f42272755336` | `environment/cli.py` |
| `a0de013e8d7dd2536930dbab5c32874e053aa4011b4cbdffb72dbe377488da76` | `environment/docker-compose.yaml` |
| `f3b9f75aa02618134740cd227a2c357d4c09c01be9afb3da67f748fd2811c3ec` | `environment/cardiac_dt/__init__.py` |
| `0178af458b1bfb8b65f16d128f2cf4e206e62f1384fbeff0d146486e172019f2` | `environment/cardiac_dt/infarct/__init__.py` |
| `b1037aa2928655c71bae3a1b1dc2ac2bc5636fc2dcffeae67e8df187b98232ed` | `environment/cardiac_dt/infarct/scar_synthesis.py` |
| `b44117728a2c1921ec52985e0bce68c961fe51939f04ca96ef5c1c39c3184572` | `environment/cardiac_dt/inference/__init__.py` |
| `394bc7ed86bdd9d00267b2551038a08f702be58daad41ca7dfbaca2d83e0949e` | `environment/cardiac_dt/inference/anatomical_metrics.py` |
| `cafca5ef92aa9f0994e738b2aca1c413d429e0ba3f7f141e9d0164b2887abf87` | `environment/cardiac_dt/inference/inverse_engine.py` |
| `718d69bcd10d4f1730e63e93af3292ce4a06cd0b0961ed053536b0473ec49c7c` | `environment/cardiac_dt/inference/lead_geometry.py` |
| `a09d090bd697a429259f6ec5349ab3df6ce08978b05c271df1460445a9511230` | `environment/cardiac_dt/simulation/__init__.py` |
| `3f9ba31ea12c0376d9e64e58882971ac4dfdf405c7cf26cf0c97236b509531dc` | `environment/cardiac_dt/simulation/cellular_models.py` |
| `211fed81c272bc3711a493da2c2404624f5ec166c7fde8e16e3d87a89b119305` | `environment/cardiac_dt/simulation/discrepancy_functions.py` |
| `ef411226bd5334723b2a603f73e7f45e71a3436c0937c6f9391fc6bdb0e88730` | `environment/cardiac_dt/simulation/ecg_functions.py` |
| `2664149c56bed9f82e22ca0babad50cc497d6893a296eb23b4934ebc083291eb` | `environment/cardiac_dt/simulation/electrophysiology_functions.py` |
| `ffa330ce4b0388d241d7332e9a51c9f91801299f64fc82f4453083490ac96171` | `environment/cardiac_dt/simulation/geometry_functions.py` |
| `a0172da82766ba3b69880f946b52e88905d230f12c9c152e6815a733af588baa` | `environment/cardiac_dt/simulation/propagation_models.py` |
| `532ba5ebe780a568a71e8878c6f5212a0fc485be97d0c85f3d09723f35147cc2` | `environment/cardiac_dt/simulation/simulator_functions.py` |
| `1c757e2924fb4460bbb2e5cecbf652a0c4fa10ef70bf34490e5950f69d7d0385` | `environment/cardiac_dt/simulation/utils.py` |
| `08d0dbfe27f4f22f39eff723f0ae979aa240ad6ef8a398dbb4b9a6d191e850fa` | `environment/smoke_data/case_smoke_00_healthy/ecg_observed.npy` |
| `8e1ddc8db0ca28cb2ecedaa583731cd93cdc3619bffe39fb664e4b363ad28f04` | `environment/smoke_data/case_smoke_00_healthy/mesh.npz` |
| `ed51ce085c6427b22bb61bc385e2bca6e538527d1feabee3a44c751ba263d281` | `environment/smoke_data/case_smoke_00_healthy/meta.json` |
| `62e271c1842770ac0af56f9f77bc2b0a64e9156bd2bbe3efa34425031f21ab24` | `environment/smoke_data/case_smoke_00_healthy/ref_apd.npy` |
| `4d1b6c1b13abb38c5f6951e02e3094bd6f1ac4fd0868ecdf1e86f3bec8afafc7` | `environment/smoke_data/case_smoke_00_healthy/ref_ecg_clean.npy` |
| `6d4ad73a1642ff33cfb15b35822aa13ccf1fcf53c7e2674d25f12bbcb81f39d0` | `environment/smoke_data/case_smoke_00_healthy/ref_ep_params.json` |
| `359d8d05901a7f79a14cc704e171f5c9742da3733b0c17167607d51f58056ef4` | `environment/smoke_data/case_smoke_00_healthy/ref_lat.npy` |
| `db64245e17fdce02a6bc538a6a27caee7506ce3108e99d54719c467b70f8b61f` | `environment/smoke_data/case_smoke_00_healthy/ref_scar_mask.npy` |
| `ccd740efcc5df9172dab388c297085ed5204fce9186616f6d146b1e2f0f82deb` | `environment/smoke_data/case_smoke_01_anterior/ecg_observed.npy` |
| `8e1ddc8db0ca28cb2ecedaa583731cd93cdc3619bffe39fb664e4b363ad28f04` | `environment/smoke_data/case_smoke_01_anterior/mesh.npz` |
| `0e30cea0c47c906ca15b8b3b1c890cdea1fcf8c50fec32addaf0e102c74f6cbe` | `environment/smoke_data/case_smoke_01_anterior/meta.json` |
| `fed5b69ecc634a30e81e33d51b5e9cb7e03baad7bf43774fdef9b58702e8403c` | `environment/smoke_data/case_smoke_01_anterior/ref_apd.npy` |
| `5609f184eacc2cd5aa44704fdff60751148861cfb906713779b7912675d7933e` | `environment/smoke_data/case_smoke_01_anterior/ref_ecg_clean.npy` |
| `6d4ad73a1642ff33cfb15b35822aa13ccf1fcf53c7e2674d25f12bbcb81f39d0` | `environment/smoke_data/case_smoke_01_anterior/ref_ep_params.json` |
| `fe0838845b6d9ff9ee04269ad2032c128188914b1a75d8de3f0be96a9077c220` | `environment/smoke_data/case_smoke_01_anterior/ref_lat.npy` |
| `6d62f79a254979f7ec45deda36d63569b4f8c68de35e99a483d518d52760ba07` | `environment/smoke_data/case_smoke_01_anterior/ref_scar_mask.npy` |
