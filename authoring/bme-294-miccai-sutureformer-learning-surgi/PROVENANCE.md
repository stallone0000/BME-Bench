# Private source ledger

Huanrong Liu, Chunlin Tian, Tongyu Jia, Tailai Zhou, Qin Liu, Yu Gao, Yutong Ban, Yun Gu, Guy Rosman, Xin Ma, and Qingbiao Li. **SutureFormer: Learning Surgical Trajectories via Goal-conditioned Offline RL in Pixel Space**. MICCAI 2026, paper 2703. Full text read from the linked 11-page arXiv:2603.26720v3 (5 July 2026), https://arxiv.org/pdf/2603.26720.pdf . No DOI in seed. Official release https://github.com/haroldhuanrongliu/miccai2026_sutureformer at 21dece4dbcb2fe8ab90f097b21e75f38185bd25e (verified HEAD). All paths below relative to its sutureformer/ package. Original MIT notice preserved in the verifier distribution, outside the anonymous agent workspace.

| Paper | Release | Benchmark adaptation |
|---|---|---|
| §2 problem, §3 split and interpolated annotation | datasets/{keyframe_split,trajectory_dataset,collate}.py | Nine keyframes, observe 3 or 6, natural splines restricted to history. Masked batches. Dense phantom measurements replace uncertain interpolated future truth. |
| §2.1 and §2.2 guidance | datasets/{crop,guidance}.py, models/{observation_encoder,spatial_cnn,coord_encoder,temporal_transformer}.py | Same 128 square RGB and dilated confidence, no future points. Replace trained CNN and temporal aggregation with an inverse observation model. |
| §2.2 Eq 1 and Fig 1 | models/{sutureformer,state_encoder,action_heads}.py, utils/guidance_extrapolation.py | Extend test guidance and two-head prediction interface with offline jig observations and geometry, retain context, relative goal and step clock. |
| §2.2 Eq 2 | trainers/evaluator.py Evaluator._rollout_batch, utils/direction_map.py | Retain masked soft direction, continuous magnitude, clipping and anisotropic pixel conversion. Record action traces for independent replay. |
| §2.3 Eqs 3–5 | utils/expert_actions.py, losses/{cql_loss,rl_losses}.py, trainers/cql_trainer.py | Use expert compass quantization. No replication of stochastic three-step twin critic training, detached critic states or BC/actor updates. Evaluate the inference problem with empirical demonstration conditioning. |
| §2.4 | utils/reward.py, datasets/bucketed_sampler.py | Training uses confidence-weighted proximity, time cost and terminal bonus. Here confidence enters observed channels only. |
| §§3–4, Table 1 | metrics/{ade,fde,frechet}.py, trainers/evaluator.py evaluate_keyframe | Key-only ADE, FDE and discrete Fréchet on native pixel grid, plus dense dynamics and action uncertainty checks. Table columns govern FDE/FD order, which the prose interchanges. |

The release has no patient recordings or trained checkpoint. This is a projected rigid-needle bench extension, not clinical validation, a reproduction of the 50-patient study, or an autonomous intervention. The paper imposes normalized bounds but gives no collision, force or tissue safety guarantees. Motion limits in this task pertain solely to the simulator.

## Round 1 extension

The local source license is reproduced in `r1/UPSTREAM-LICENSE` in the private authoring bundle. The earlier reference to a notice in the verifier describes an earlier package. The current anonymous task has no such file. Keep the attribution with any subsequent redistribution.

The upstream evaluator in `sutureformer/trainers/evaluator.py` still owns the masked current state, guidance loop, nine-way soft direction and magnitude integration. The new optional context hook adds per-stroke indentation recordings and simultaneous marker tracks from independent repetitions. The compliant fixture and sensing model are synthetic additions. Neither these modalities nor the longitudinal lead/shortfall penalties are claims about the original dataset or paper.

## Round 2 extension

The pinned upstream commit, source ledger and Round 1 license copy still apply. Rechecked the three verbatim files against the local checkout. The evaluator retains the masked rollout and now interleaves observation of a single load packet with each soft action. The flexible wrist, backlash, independently excited dynamometer traces and action commitment protocol are benchmark extensions. The clinical motivation is loss of visual contact during a curved drive. This simulator uses no patient recordings and makes no claims about measured instrument dynamics.
