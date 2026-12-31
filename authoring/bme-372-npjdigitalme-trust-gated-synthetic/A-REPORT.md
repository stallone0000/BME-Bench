# Role A engineering and validation record

## Scope and execution

The selected paper's subject-disjoint motor imagery arm is a strong fit for a generator-independent experiment. The task exercises the decision to expose a decoder to generated EEG. Each of 12 regimes has eight independently seeded pools with 192 paired scalp recordings each, 18 reference trials, 128 validation and 192 test trials. All partitions are disjoint. The latent bilateral sources, sign, phase, realized covariance change and true hand are known to the simulator. These are phantoms. The benchmark supplies no patient recordings or pretrained generators and makes no clinical efficacy claim.

The solver extends the trimmed runner's cortical signal and teacher stages. The parent verifies the immutable prefix and gate, imports their actual numerical operators, runs the submitted module separately on observations, then recomputes all metrics and decoder decisions. Fixed shrinkage, spectral log and upper triangle are batched versions of the source operators. The upstream agreement and confidence cutoff drives all balanced selections. A shortage prevents deployment and violates the candidate coverage requirement. Test access occurs only after selection. The margin and paired harm checks follow the paper. PROVENANCE.md documents substitutions and the upstream discrepancy on top-up. The MIT notice is preserved separately in UPSTREAM-LICENSE for distribution outside the blind workspace.

The oracle estimates persistent interference directions from pooled spectral residuals, separates channel variance from coherent noise and rechecks local deviations within each rhythm. The resulting frequency-specific spatial inverse preserves source phase. A labeled reference contrast regularized toward contralateral suppression supplies the teacher. Selection on confidence trades coverage against distortion of the most influential samples. Reducing attenuation can preserve log power changes while worsening waveform fidelity. The additional low-attenuation control tests this trade-off.

Private audit.py compares the batched features to the original scalar functions on 208 matrices including zero inputs (maximum absolute difference 0). The original and adapted agreement/quantile filter agreed on 50 random pools before class balancing. Post-cutoff shortage and absent class cases both closed. One public smoke fixture checks only interfaces. The contract fixes the ordering of epochs, channels, bands, sides, participants and time, boundary and FFT conventions, confidence and ratio ties, covariance regularization, arithmetic, all denominators and strict versus inclusive criteria.

## Calibration history

The first independent pool (base 5295025) passed but left only 14.64%, 13.92% and 12.50% headroom for worst-regime covariance, shortlist and tail errors. Their respective maxima were 0.318410, 0.359823 and 0.642247. We raised only those regime ceilings from 0.373, 0.418 and 0.734 to 0.385, 0.429 and 0.766. The archived observations now have 17.30%, 16.13% and 16.16% headroom. The six pooled thresholds, phantom, reference implementation and control algorithms stayed fixed. We retained the first records under calibration/first_limits and ran a new independent seed after freezing the limits.

## Reproduction

Harbor 0.28.0 parsed the manifest with in-container verification and zero GPUs. Run `./run.sh build` then `./run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline low_attenuation dev1 dev2 stress1 stress2`. Each invocation uses an ephemeral ARM64 container, two CPUs, two threads per numerical library, disabled networking and a 3 GiB memory and swap ceiling. Resource figures below are elapsed verifier seconds and container cgroup peak MiB. Full fold records are in the corresponding private logs. The validation used direct Docker runs. No frontier-agent trial was performed.

The fixed suite uses base 7719. After calibration the fresh run used independent base 5531580, changing only the base in unseen.py. Each pool uses the pair (base + 100 × fold index, regime index). Both repeated runs matched exactly on all fold records within each suite.

|Run|Reward|Seconds|MiB|Regimes exceeding ≥2 caps|
|---|---:|---:|---:|---:|
|nop|0.0|0.457|184.35|—|
|standalone_bypass|0.0|0.597|183.98|—|
|decoupled_or_static|0.0|5.821|324.41|12|
|strong_competent_baseline|0.0|7.387|323.44|4|
|low_attenuation|0.0|6.230|314.11|2|
|dev1|1.0|6.674|323.18|0|
|dev2|1.0|6.896|332.38|0|
|stress1|1.0|6.255|314.54|0|
|stress2|1.0|6.648|320.75|0|

## Pooled continuous limits

Headroom is 100 × (1 − error / limit). Worst uses the maximum of the 12 regime means for each metric.

|Metric|Limit|Dev|Headroom|Fresh|Headroom|
|---|---:|---:|---:|---:|---:|
|Mu|0.333|0.273058|18.00%|0.272418|18.19%|
|Beta|0.471|0.384133|18.44%|0.383701|18.53%|
|Covariance|0.325|0.266085|18.13%|0.264359|18.66%|
|Brier|0.122|0.099162|18.72%|0.100308|17.78%|
|Shortlist|0.361|0.296912|17.75%|0.295170|18.24%|
|Tail|0.655|0.535767|18.20%|0.529593|19.15%|

## Worst continuous limits

Headroom is 100 × (1 − error / limit). Worst uses the maximum of the 12 regime means for each metric.

|Metric|Limit|Dev|Headroom|Fresh|Headroom|
|---|---:|---:|---:|---:|---:|
|Mu|0.385|0.316039|17.91%|0.307676|20.08%|
|Beta|0.533|0.432976|18.77%|0.431939|18.96%|
|Covariance|0.385|0.306174|20.47%|0.301054|21.80%|
|Brier|0.157|0.130071|17.15%|0.131099|16.50%|
|Shortlist|0.429|0.338994|20.98%|0.326316|23.94%|
|Tail|0.766|0.597119|22.05%|0.605764|20.92%|

## Outcome and discrete safety checks

Signed safety distances use native units. These event and zero boundaries are separate from the six binding error budgets. The deployment floor is 20 out of 96, the overall harm ceiling is 4 out of 96 and the local ceiling is 1 out of 8. All 96 folds in each successful run passed finite, shape, range, spectral support and balanced coverage checks.

|Run|Mean gain ≥0|Worst gain ≥−0.04|Deployments|Harm|Max local harm|
|---|---:|---:|---:|---:|---:|
|decoupled_or_static|0.0051191|-0.0014112|30|0|0|
|strong_competent_baseline|0.0069756|0.0000000|36|0|0|
|low_attenuation|0.0071598|-0.0020625|38|0|0|
|dev1|0.0085720|-0.0004342|42|0|0|
|dev2|0.0085720|-0.0004342|42|0|0|
|stress1|0.0108540|-0.0053876|45|0|0|
|stress2|0.0108540|-0.0053876|45|0|0|

## Controls

The untouched runner and a separate robust program both passed their interface checks. Only runner.py feeds the grader, so both left the default constant teacher in place and failed balanced coverage. Static inversion uses the nominal pseudoinverse and a reference centroid contrast. The strong implementation pools robustly clipped and per-epoch covariance, uses constrained spatial filtering with iterative residual reweighting, projected-noise Wiener attenuation and a regularized supervised discriminant with a motor prior. A second attenuation setting trades some waveform error for lower covariance error. No control uses test information.

|Pooled|Mu|Beta|Covariance|Brier|Shortlist|Tail|
|---|---:|---:|---:|---:|---:|---:|
|decoupled_or_static|0.923044|1.743614|0.788526|0.206845|1.297935|1.570474|
|strong_competent_baseline|0.341525|0.440027|0.380993|0.108841|0.356926|0.751875|
|low_attenuation|0.349323|0.455995|0.353263|0.108331|0.366101|0.753626|

|Regime|Strong control over limits|
|---|---|
|0|None|
|1|None|
|2|None|
|3|Covariance|
|4|None|
|5|None|
|6|Covariance, Tail|
|7|Covariance, Tail|
|8|Covariance|
|9|Covariance, Tail|
|10|None|
|11|Mu, Covariance, Tail|
