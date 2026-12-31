# Round 0 engineering report

## Fit and implementation

The official code has a separable temporal residual block and nonparametric memory operations. The latter are central to the contribution and require no model parameters. The cleaned ARM64 task runs both on CPU, using analytic projection weights instead of trained features. It isolates the inference problem from the full checkpoint workflow. See PROVENANCE.md for original paths, equations, license and omissions. No patient scans, offline weights, stochastic fitting or GPU slot.

For each of 120 independent studies the verifier sends only the current acquisition, cardiac phase and proposal to the worker and waits for its 96 float32 radii before releasing the next observation. At frame 0 the prompt is exact. The 3-D filter consumes the previous and current polar magnitude images. Flattened image features drive the real bank's confidence and cosine read with stable top-three gathering. Positions and contour features travel together through the upstream gather and reshape. The first eight writes fill storage. The remaining writes use normalized mask similarity and the in-place comparison, removal and append path. The scorer checks fixed portions of both modules and the entire driver against private digests. A separate program cannot supply predictions. Hook purity is an explicit contract, not a sandbox guarantee.

The reference preserves the prompt, prioritizes recent motion and recurrent phase, and discounts redundant, stale and lower-quality traces during replacement. It combines motion prediction with local normal flow from the temporal channel, signed edge evidence, and a periodic deformation fit relative to the stored anatomy. The joint partial-volume fit eliminates nuisance tissue intensities and downweights profile outliers. It allows departures from local wall area conservation. Excessive regularization suppresses genuine thickening and motion, while edge-only updates are easily distracted by papillary muscle and extracardiac interfaces.

The hidden generator uses a contracting noncircular blood pool, regional hypokinesis, variable wall thickening, residual origin motion, slice migration, partial volume, local attenuation, receive-field variation, displaced replicas, magnitude noise, and correlated proposal errors. Regimes 0–11 emphasize reference motion, thin wall, hypertrophy, dilation, regional dysfunction, slice migration, blur, noise, dropout, low external contrast, papillary intrusion, and combined motion artefacts respectively. These are synthetic imaging tests, with no claim of clinical validation.

## Verification

The final task image was built from the prescribed base with the mandated development tag. Private script `run` mounts tests and one solution read-only and invokes fresh containers with two CPUs, the four thread limits set to two, no network and a 3 GiB cgroup limit. Default runs use /tests/test.sh. The fresh suite calls the identical grader with only the seed overridden. Each execution starts with a clean installation. Seed 372401 is the fixed benchmark. A separate calibration check used 151558. Seed 99047823 was held out when fixing the reference and thresholds. The two repeats per suite agree on all 60 printed losses at 12 decimal places. A prior invocation against an older image during rebuild was rejected by the digest check and excluded. Only completed-image measurements follow.

|Suite, run|Reward|Grading seconds|600 s factor|Peak MiB|
|---|---:|---:|---:|---:|
|formal-2|1.0|50.65|11.85×|351.0|
|formal-1|1.0|57.33|10.46×|351.4|
|99047823-1|1.0|56.29|10.66×|349.9|
|99047823-2|1.0|56.87|10.55×|350.4|

Peak is the container memory. Grading time covers generation, inference and scoring. GPU usage is zero. Headroom is 100 × (1 − loss / ceiling). For each regime lock the binding value is the largest ratio over regimes, accounting for the distinct compound-stress ceiling.

|Axis|Pool ceiling|Dev pool|Margin|Fresh pool|Margin|Dev tightest regime, margin|Fresh tightest regime, margin|
|---|---:|---:|---:|---:|---:|---:|---:|
|wall Dice loss|0.076|0.0618861|18.57%|0.0610413|19.68%|11, 18.33%|6, 24.07%|
|tail mm|1.36|1.1113873|18.28%|1.1005150|19.08%|11, 17.38%|6, 18.02%|
|cavity area|0.0153|0.0124775|18.45%|0.0123816|19.07%|2, 19.58%|2, 21.16%|
|wall area|0.061|0.0499300|18.15%|0.0475874|21.99%|11, 18.53%|6, 21.45%|
|motion mm/frame|0.297|0.2423646|18.40%|0.2421263|18.48%|7, 20.16%|7, 18.56%|

Both suites have zero geometry or interface violations, all 3,840 scored frames present and all 60 regime checks passed. Discrete limits allow no failures. The engine bounds the bank at eight and reads at three. Runtime and memory are resource guardrails.

## Negative controls

The no-op leaves the workspace untouched. The standalone implementation is a separate proposal-guided signed-gradient tracker. Neither implements the required decoder. The static control performs independent smooth edge searches near the proposals and uses default bank operations. The strong control shares the reference bank policy. It uses a motion and phase prior, three scales of signed-gradient posterior estimation, uncertainty weighting and a coupled periodic 96-variable linear system with a local area-derived thickness target. It checks the same output geometry. All controls live in a-controls/.

|Control|Reward|Pooled losses in contract order|Pooled misses|Regimes missing ≥2|Peak MiB|
|---|---:|---|---:|---:|---:|
|nop|0.0|No decoder output|—|—|324.7|
|standalone_bypass|0.0|No decoder output|—|—|325.2|
|decoupled_or_static|0.0|0.1173539, 2.5461136, 0.0345031, 0.1474323, 0.7413935|5|12|350.1|
|strong_competent_baseline|0.0|0.0735085, 1.4614242, 0.0208379, 0.0684156, 0.3387637|4|4|349.9|

|Strong control regime|Losses in contract order|Missed ceilings|
|---|---|---|
|0|0.0540912, 1.1663891, 0.0147196, 0.0483324, 0.2739248|none|
|1|0.0811548, 1.3052306, 0.0154972, 0.0671027, 0.3120912|none|
|2|0.0515446, 1.4544770, 0.0218985, 0.0589860, 0.3325288|none|
|3|0.0833812, 1.3181870, 0.0148196, 0.0744467, 0.3449195|none|
|4|0.0660202, 1.3837797, 0.0169061, 0.0612980, 0.3245464|none|
|5|0.0803524, 1.5424521, 0.0294326, 0.0789400, 0.3456361|cavity area, wall area|
|6|0.0891770, 1.6862580, 0.0225564, 0.0805709, 0.4102345|tail mm, wall area, motion mm/frame|
|7|0.0705673, 1.6145829, 0.0201090, 0.0672136, 0.4275339|tail mm, motion mm/frame|
|8|0.0729572, 1.4328457, 0.0225334, 0.0670392, 0.3259031|none|
|9|0.0748771, 1.2867067, 0.0152767, 0.0716830, 0.2801082|none|
|10|0.0587423, 1.3208582, 0.0206690, 0.0576424, 0.3003847|none|
|11|0.0992371, 2.0253231, 0.0356364, 0.0877328, 0.3873529|tail mm, cavity area, wall area, motion mm/frame|

Per-run logs sit alongside this report. The controls demonstrate discrimination against these implementations. No blind frontier-agent trial was performed by Role A. The handoff manifest covers the public tree. The fixed paths, angular wrap, radial sampling and sector convention, frame zero, precision, read/write timing, ties and all hard and continuous gates are specified in CONTRACT.md.
