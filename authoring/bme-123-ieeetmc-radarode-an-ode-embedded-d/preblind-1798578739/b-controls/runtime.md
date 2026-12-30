## Native Harbor 0.28.0

| Agent | Reward | Verification seconds | Exceptions | Timeout / verification |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 137.080547 | 0 | 4.377 |
| nop | 0.0 | 3.742832 | 0 | 160.31 |

Both native reward files matched the trial results. The 600 s budget exceeds four times 137.080547 s. All 65 error limits have at least 42.92% margin. The tightest is receiver R timing. The maximum R error has 74.26% margin and the minimum interval is 16.20% above its floor. The largest peak ratio departure from unity uses 29.98% of the permitted 0.16. The oracle has considerably more accuracy margin than the suggested 15–24% range.

The worker blocks sockets and all manual Docker runs used --network none. Harbor's installed TaskConfig.model_validate_toml on the supplied task.toml resolves environment.network_mode to PUBLIC. There is no explicit offline setting in the public task. Role A should set `network_mode = "no-network"` under `[environment]` (Harbor 0.28.0 equivalent of the legacy `allow_internet = false`) and refresh the handoff hash. I preserved the public files.

## Results
