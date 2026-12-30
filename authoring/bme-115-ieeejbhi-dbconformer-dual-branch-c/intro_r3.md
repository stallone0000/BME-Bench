# Round 3 repair and independent controls

The current benchmark uses the corrected Role B generator, all twelve stress sessions, six chronological packets per subject, two electronics configurations, and the full 129 checks. The earlier Role C assessment covers a different revision. The original oracle reproduced the five reported failures and 124 passes in Docker. See results/r3/before. No target, generator, packet, sign rule, support constraint, layer trace or calibration file changed. The contract now states the inclusive clipping boundary. Harbor uses the environment no-network policy and the default shared verifier. The task remains CPU-only.

## Signal path and changes

The live solver fits the bridge Laplacian, contact delays and base gain from gated common and channel drives. It tracks the analog delay and gain state over missing samples and between packets. A robust nonlinear fit differentiates the block detector through later interpolated knots, eliminates local pickup and global edge increments, and solves for the band-limited field by preconditioned conjugate gradients. The revised prior blends broadband inverse-frequency power with the observed modal periodogram after the large residuals have subsided. This retains narrow rhythms without assuming their phases or locations. Between drives the variance includes uncertainty proportional to voltage and first difference. Longer final solves resolve weakly observed directions under changing noisy contacts and bank loss.

Under the old ceilings this change alone took the original suite to 128/129. Bank erased error fell from 0.079071 to 0.069888 and pooled weight error from 0.0000174513 to 0.0000153595. The original bank limit of 0.062 still left insufficient room. We recalibrated published session and pooled ceilings, tightening pooled field and gain while allowing larger erased and attention errors. The two bounded optimizers were evaluated against the final ceilings.

The original EA_online recurrence receives the reconstructed field once per packet. Its reference survives cap changes. Symmetric loaded whitening feeds the pinned convolutional embeddings, both attention encoders, electrode pooling and fused classifier. The worker checks the helper and captures six actual module calls. The parent recomputes both clean and submitted inference using a byte-identical frozen graph and independently checks alignment, traces and decision signs. A standalone decoder fails the Backbone check. See PROVENANCE.md for the equation mapping.

## Reproduction

Build from the task environment with the exact dev tag in run_r3.sh. Run that script from this directory with output name and candidate name. Use oracle as the candidate for the reference runs. Omitting the third argument uses the original seed base 815039. The calibration run used 2439071. The fresh run replaces only the generator seed base. All runs use Docker with automatic removal, network none, two CPUs, 3 GiB memory and no extra swap or GPU. Time includes the verifier shell, excluding the image build and candidate installation. The watchdog samples summed RSS every 50 ms, may count shared pages repeatedly and may miss short spikes. This is an engineering phantom, with no patient data or clinical safety claims.

The private a-controls/r3 directory holds a no-op, a standalone energy decoder, a static witness regression and projection with unit gain, and both Role B optimizers. The weighted strong baseline uses analytic derivatives, four robust continuation stages, inverse variance weights, a spectral penalty and bounded L-BFGS-B. The winner is the previous three-stage optimizer. Both preserve causal state and the full decoder.

Release runs use dev1 and dev2 at 815039, fresh1 and fresh2 at 47891537. All release output directories start with v3_. Run check_r3.sh for the independent Role B physics checks and verify_r3.py for source and receipt comparisons. The source helper and nine classes matched by syntax tree. The real graph and parent copy matched byte for byte. The host has 20 logical CPUs and runs other jobs concurrently. Each run is individually capped. A 540-second internal guard sits inside the 600-second verifier budget. Neither speed nor sampled memory below the cap earns credit.

Harbor 0.28.0 uses an egress sidecar by default. In the preliminary offline1 run its bridge showed Internal=false, with the shared namespace redirecting TCP to the no-network policy. The native filter retains local, DNS and ICMP exceptions. See egress.log and filter.log. To reproduce the stronger network isolation used for the release run, invoke HARBOR_PURE_OFFLINE_NETWORK_NONE=1 bash harbor_r3.sh with a new job name. Docker inspection in v3-network.log confirms network mode none. All manual Docker runs also used network none.

Under shared host load one preliminary serial native verification took 123.42 seconds. The release verifier runs two independent subjects at once with a fresh process for each. Packet order within each process is unchanged. The parent checks both workers in the memory watchdog, records results in subject order, and keeps all 129 checks. The earlier serial implementation with the earlier calibration ceilings is archived in serial_r3.py.

The serial and concurrent comparison runs used the same preliminary ceilings and had identical records on the original subjects, new subjects at 9017389, the static projection and both optimizers. These comparisons use the release_ and pair_ directories. Subsequent changes affect the limits only. The final dev and fresh runs use the v3_ directories. The original and independent subject sets are fixed tests. Results do not imply a guarantee for every possible random draw.

The last independent suite was first run after the oracle, regimes and all other limits were fixed. Its smallest headroom was 22.04%. Only two limits changed afterward, both tightened. The high-pickup weight ceiling fell from 0.0000245 to 0.000024 and the pooled weight ceiling from 0.0000191 to 0.0000188. The independent scores already passed before those changes. The earlier gate_dev1 run took 125.85 seconds and the corresponding native gate job took 127.99 seconds during concurrent jobs. As with any wall-clock measurement, elapsed time varies with shared host load.

For a fresh build from this directory use the following commands. Change the receipt directory names for a new campaign to preserve the original records.

```bash
id=$(basename "$PWD")
docker build -t "bmebench-a-$id:dev" "../../tasks/$id/environment"
for j in 1 2; do
    bash run_r3.sh "repeat_dev$j" oracle
    bash run_r3.sh "repeat_fresh$j" oracle 47891537
done
for control in nop standalone_bypass decoupled_or_static strong_competent_baseline winner; do
    bash run_r3.sh "repeat_$control" "$control"
done
HARBOR_PURE_OFFLINE_NETWORK_NONE=1 bash harbor_r3.sh repeat
docker rmi -f "bmebench-a-$id:dev"
```
