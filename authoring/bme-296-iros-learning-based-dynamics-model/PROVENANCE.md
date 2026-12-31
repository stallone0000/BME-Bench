# Private grounding

Ziqing Zou, Ke Qiu, Fei Wang, Haojian Lu, Rong Xiong and Yue Wang. “Learning-Based Dynamics Modeling and Robust Control for Tendon-Driven Continuum Robots.” IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2026. DOI 10.1109/iros61738.2026.11777255 (venue and DOI from seed). Local full text is arXiv:2604.25691v2, 23 June 2026, https://arxiv.org/pdf/2604.25691.pdf . The paper links the official https://github.com/ziqingzou/continuumcontrol at the top of page 1. Verified checkout HEAD 36b5d4b38d5d9c5cb42306939da6098c527b0f60. The three adjacent symlinks resolve to the prefetched material. Include the adjacent unmodified MIT LICENSE with redistribution of source outside the blind evaluation.

| Paper | Official implementation | Role here |
|---|---|---|
| III.A Fig 1, Eq 1 | models/policy.py Policy.constrain_control, recur_forward | Preserve mean removal in trios followed by joint scaling of all nine (implementation differs from the literal component clip in print). Enforce both invariants independently. |
| III.B Eqs 2–3, Fig 2 | models/dynamics.py Dynamics.forward, recur_forward, models/networks/rnn.py HistoryRnn.get_initial_h/forward, models/networks/rnn_cell.py NormedGruCell.forward | Retain the actual gated cell and recurrent residual path. Specialize to calibrated motor and material channels with explicit bend state. Reconstruct pose from section bends. The batch has no padding. |
| III.B Eq 4, V.B, Figs 5–6 | train/trainer.py lines 222–329 and 350–407 | Measured history then recursive feedback, squared multi-step errors on held-out paths. Replace large training job by session calibration. |
| IV Eqs 5–7 | comparative Jacobian controllers, no matching hardware driver assumed in this checkout | motivate static and dynamic control comparisons |
| IV Eqs 8–9 Fig 3 | models/policy.py Policy.forward, train/trainer.py 1080–1111 | Previous control plus residuals and future pose preview, feedback through the dynamics state. |
| IV Eqs 10–11 | train/trainer.py 727–768, 994–1140 | Pose and action change, differentiate through frozen predictive dynamics to optimize preview actions instead of training the large shared policy. |
| V.A–C Table I, Table II, Fig 7 | data/description.txt columns 30–48, 57–79,112–121, train/data_loader.py, config/models_config.yaml | 50 Hz, motor length/rate, marker-based shape, position and rotation, trajectory change and payload shift. Use mm/s directly. |

This is a scaled offline engineering adaptation. The source provides learned models, not a physical simulator. The deterministic motor, backbone geometry, marker noise, material parameters, section-marker bend readouts, block timing and pass limits are benchmark choices. No claims of matching clinical performance or reproducing the paper's tables. No patient recordings, weights, online training or hardware required.
