# Public handoff for round 2

Harbor 0.28.0 parsed the task. CPU only. Public files were inspected and the full task tree scanned for source identifiers, author names, repository links, local paths, machine and account identifiers and mirror strings. No provenance or anonymity leaks found. Apache 2.0 text retained, no archive or symlink. Only the environment is copied into the image. One stationary smoke fixture.

The single entry point is reconstruct in action_utils.py. CONTRACT.md specifies the two telemetry clocks, the observation model, four operating regimes, boundary and sensor checks, all error definitions and all 25 ceilings. Compare every local mean to its own row. The pooled row is separately binding.

SHA-256 relative to the task directory

```
0d1152095c8d4231cab574bec683627e13155eb7e6ef9eade1dbdfa39d25be41  environment/CONTRACT.md
2b976e9e038981b7b0e90af6301e183a44c21d3bbe3eed9a662c5f69ebbc5add  environment/Dockerfile
c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  environment/LICENSE
6a2ce26679ec3afce5a794f3e56655c351bd3a7286cda6e35693b687ee7316fe  environment/action_utils.py
b968cb69546c361f4adbf3d622da685f0a5eddb58f41641c15c103d7d3eb3f68  environment/smoke.py
0e9dc17697054af6a5dea02e1714361baa3f56a89ab6d5952127b08edf3701a0  instruction.md
2e4f0814480b0732bac87821327d98d45c169dba4d5af44488b2df48efc25964  task.toml
```
