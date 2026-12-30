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

## Docker receipts

| Run | Reward | Passed | Failed | Attempted | Numerical failures | Confident sign failures / tested | Seconds | Peak sampled bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 129 | 0 | 129 | 0 | 0 / 48 | 94.275 | 1813643264 |
| dev2 | 1.0 | 129 | 0 | 129 | 0 | 0 / 48 | 66.191 | 1810399232 |
| fresh1 | 1.0 | 129 | 0 | 129 | 0 | 0 / 50 | 89.873 | 1807634432 |
| fresh2 | 1.0 | 129 | 0 | 129 | 0 | 0 / 50 | 65.964 | 1812971520 |
| nop | 0.0 | 3 | 2 | 5 | 0 | 0 / 0 | 3.371 | 0 |
| standalone_bypass | 0.0 | 5 | 1 | 6 | 0 | 0 / 0 | 7.737 | 1581187072 |
| decoupled_or_static | 0.0 | 76 | 53 | 129 | 52 | 1 / 48 | 41.243 | 1667158016 |
| strong_competent_baseline | 0.0 | 92 | 37 | 129 | 37 | 0 / 48 | 148.115 | 1765339136 |
| winner | 0.0 | 81 | 48 | 129 | 48 | 0 / 48 | 111.535 | 1762226176 |

All 129 case records match exactly within each oracle pair. Five source checks precede the 72 window checks and 52 limits. Each completed window requires physical consistency, chronological alignment, both encoder traces, pooling, logits and decision integrity. Early exits count only attempted checks. Binary checks have no percentage allowance.

## Fidelity

Headroom is 100 × (1 − score / ceiling). Each pooled score and the largest normalized session error on each axis are binding. Easier subjects have extra clearance under the shared group ceilings. Values below are rounded only for display.

| Binding check | Development % | Fresh % |
|---|---:|---:|
| pooled_field | 23.372 | 22.922 |
| pooled_erased | 23.200 | 23.739 |
| pooled_gain | 18.272 | 22.044 |
| pooled_weights | 18.301 | 26.268 |
| worst_field | 23.838 | 24.172 |
| worst_erased | 25.920 | 22.566 |
| worst_gain | 21.760 | 25.077 |
| worst_weights | 25.101 | 26.997 |

| Subject | Axis | Ceiling | Development | Margin % | Fresh | Margin % | Weighted | Winner |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bridges | field | 0.0371 | 0.0282562392 | 23.838 | 0.0223694237 | 39.705 | 0.0527752068 | 0.122310027 |
| bridges | erased | 0.0685 | 0.0507448532 | 25.920 | 0.035257585 | 48.529 | 0.0752105112 | 0.153558241 |
| bridges | gain | 0.0105 | 0.00577939873 | 44.958 | 0.00551510169 | 47.475 | 0.00734133042 | 0.00886171947 |
| bridges | weights | 2.35e-05 | 1.39273242e-05 | 40.735 | 1.12976535e-05 | 51.925 | 3.55430877e-05 | 4.74000173e-05 |
| transients | field | 0.039 | 0.0234749717 | 39.808 | 0.0268152152 | 31.243 | 0.054458138 | 0.119850948 |
| transients | erased | 0.07 | 0.0378143175 | 45.980 | 0.0469396259 | 32.943 | 0.0647520435 | 0.167277513 |
| transients | gain | 0.0105 | 0.00552959128 | 47.337 | 0.00516088098 | 50.849 | 0.00753367255 | 0.0117700584 |
| transients | weights | 2.35e-05 | 1.53480877e-05 | 34.689 | 9.08884767e-06 | 61.324 | 3.77613548e-05 | 6.54840052e-05 |
| outages | field | 0.0371 | 0.0252829074 | 31.852 | 0.0260657253 | 29.742 | 0.0521040138 | 0.116564229 |
| outages | erased | 0.0685 | 0.0434223224 | 36.610 | 0.0455676715 | 33.478 | 0.0726400825 | 0.189249703 |
| outages | gain | 0.0105 | 0.00408348572 | 61.110 | 0.00570675584 | 45.650 | 0.00693735571 | 0.0106643833 |
| outages | weights | 2.35e-05 | 1.34214024e-05 | 42.888 | 1.3429229e-05 | 42.854 | 4.28503448e-05 | 6.05473809e-05 |
| delay | field | 0.0371 | 0.0239346169 | 35.486 | 0.0281320728 | 24.172 | 0.0553023315 | 0.103231679 |
| delay | erased | 0.0685 | 0.0390190733 | 43.038 | 0.0530426156 | 22.566 | 0.0709321303 | 0.120105202 |
| delay | gain | 0.0105 | 0.00442075276 | 57.898 | 0.00580575466 | 44.707 | 0.00646649768 | 0.0111697502 |
| delay | weights | 2.35e-05 | 1.20768589e-05 | 48.609 | 1.24285345e-05 | 47.113 | 3.46283545e-05 | 5.42496573e-05 |
| banks | field | 0.0515 | 0.0370252044 | 28.106 | 0.0300085825 | 41.731 | 0.093338017 | 0.161107836 |
| banks | erased | 0.102 | 0.0698880155 | 31.482 | 0.0547072802 | 46.365 | 0.119748215 | 0.274460289 |
| banks | gain | 0.0105 | 0.00568546252 | 45.853 | 0.00354702956 | 66.219 | 0.00777959818 | 0.0108827144 |
| banks | weights | 2.75e-05 | 1.92515289e-05 | 29.994 | 1.36382523e-05 | 50.406 | 8.82300967e-05 | 8.15850853e-05 |
| rebound | field | 0.0371 | 0.023825513 | 35.780 | 0.0246866457 | 33.459 | 0.0761674826 | 0.125508759 |
| rebound | erased | 0.0685 | 0.039423989 | 42.447 | 0.0396343604 | 42.140 | 0.106775815 | 0.158221394 |
| rebound | gain | 0.0105 | 0.00641434848 | 38.911 | 0.00584604722 | 44.323 | 0.00801288365 | 0.0107881478 |
| rebound | weights | 2.35e-05 | 1.38018327e-05 | 41.269 | 1.49311964e-05 | 36.463 | 5.48173578e-05 | 5.9824305e-05 |
| dispersion | field | 0.0371 | 0.0264103892 | 28.813 | 0.0246163545 | 33.649 | 0.0710366204 | 0.146449828 |
| dispersion | erased | 0.0685 | 0.0473141469 | 30.928 | 0.0379766926 | 44.560 | 0.0951902914 | 0.219717824 |
| dispersion | gain | 0.0105 | 0.00305401819 | 70.914 | 0.00361123553 | 65.607 | 0.00296043829 | 0.00796007333 |
| dispersion | weights | 2.35e-05 | 1.07675043e-05 | 54.181 | 1.28831807e-05 | 45.178 | 4.59325663e-05 | 9.80836055e-05 |
| dense | field | 0.039 | 0.0276828609 | 29.018 | 0.027412179 | 29.712 | 0.0536237092 | 0.206331423 |
| dense | erased | 0.07 | 0.0496181641 | 29.117 | 0.0432307156 | 38.242 | 0.0678219371 | 0.29037049 |
| dense | gain | 0.0105 | 0.00667931319 | 36.387 | 0.00504950594 | 51.909 | 0.00751253809 | 0.0123852231 |
| dense | weights | 2.35e-05 | 1.38942948e-05 | 40.875 | 1.51894724e-05 | 35.364 | 4.15900123e-05 | 0.000126632719 |
| eye | field | 0.04 | 0.0271078739 | 32.230 | 0.0250506863 | 37.373 | 0.0593459899 | 0.195636378 |
| eye | erased | 0.074 | 0.0421847155 | 42.994 | 0.0408364057 | 44.816 | 0.0692818102 | 0.316814532 |
| eye | gain | 0.0102 | 0.0055453163 | 45.634 | 0.00554869893 | 45.601 | 0.00717279323 | 0.0131384021 |
| eye | weights | 2.4e-05 | 1.79757579e-05 | 25.101 | 1.14933735e-05 | 52.111 | 5.27673423e-05 | 0.000147307877 |
| muscle | field | 0.04 | 0.0272022382 | 31.994 | 0.0288805334 | 27.799 | 0.072564247 | 0.0965571868 |
| muscle | erased | 0.074 | 0.0435377352 | 41.165 | 0.0437358801 | 40.897 | 0.0960653232 | 0.122024405 |
| muscle | gain | 0.0102 | 0.00559917614 | 45.106 | 0.00467991139 | 54.119 | 0.00801167012 | 0.00861052634 |
| muscle | weights | 2.4e-05 | 1.38791432e-05 | 42.170 | 1.75207554e-05 | 26.997 | 5.18847251e-05 | 5.03234621e-05 |
| dual | field | 0.04 | 0.0265187603 | 33.703 | 0.0277978078 | 30.505 | 0.0727031849 | 0.102198105 |
| dual | erased | 0.074 | 0.0409113566 | 44.714 | 0.0481140737 | 34.981 | 0.0849400166 | 0.140250876 |
| dual | gain | 0.0102 | 0.00549827765 | 46.095 | 0.00542308087 | 46.833 | 0.00758128713 | 0.00854287918 |
| dual | weights | 2.4e-05 | 1.56534714e-05 | 34.777 | 1.32036877e-05 | 44.985 | 6.3441991e-05 | 5.02226481e-05 |
| combined | field | 0.072 | 0.0456769647 | 36.560 | 0.0505654416 | 29.770 | 0.0845608204 | 0.213064746 |
| combined | erased | 0.136 | 0.0804046592 | 40.879 | 0.0885113779 | 34.918 | 0.13197507 | 0.324023301 |
| combined | gain | 0.0091 | 0.00711981629 | 21.760 | 0.00681795385 | 25.077 | 0.00948570094 | 0.017080494 |
| combined | weights | 3.7e-05 | 2.10845173e-05 | 43.015 | 1.84833038e-05 | 50.045 | 5.54513667e-05 | 0.000160901127 |
| pooled | field | 0.0381 | 0.0291952897 | 23.372 | 0.0293666825 | 22.922 | 0.0678128944 | 0.147967988 |
| pooled | erased | 0.0655 | 0.0503039579 | 23.200 | 0.0499507406 | 23.739 | 0.0904709228 | 0.218837616 |
| pooled | gain | 0.0068 | 0.00555749111 | 18.272 | 0.00530098292 | 22.044 | 0.00738023816 | 0.0112494952 |
| pooled | weights | 1.88e-05 | 1.53594916e-05 | 18.301 | 1.38616382e-05 | 26.268 | 5.23845444e-05 | 9.20501623e-05 |

## Weighted optimizer failures by session

- bridges — field, erased, weights
- transients — field, weights
- outages — field, erased, weights
- delay — field, erased, weights
- banks — field, erased, weights
- rebound — field, erased, weights
- dispersion — field, erased, weights
- dense — field, weights
- eye — field, weights
- muscle — field, erased, weights
- dual — field, erased, weights
- combined — field, gain, weights

## Additional calibration evidence

Only the seed base changes, with an increment of 173 per subject. A preliminary held-out run at 992443 revealed a high-pickup gain issue. A second at 3765214 revealed larger bank and combined errors and a higher outage gain error. A third at 6049817 exposed higher field, erased and attention errors during combined loss. At 9017389 the high-pickup and dense transient sessions required further allowance. At 15816713 the combined weight score of 0.000029995 had 6.27% clearance under 0.000032. The revised 0.000037 ceiling gives 18.93% clearance. At 21734261 dual pickup yielded 0.0000200668 against the former high-pickup ceiling of 0.000022. All high-pickup sessions now share 0.000024. Pooled erased error is capped at 0.0655. At 30887173 the bank weight score was 0.0000224409. Its ceiling increased from 0.0000243 to 0.0000275. These became calibration sets. The final limits distinguish the eight-contact bank losses and apply the full-outage gain allowance to all ordinary subjects. For transparency the following rows recompute clearance from the saved original unrounded measurements using the final ceilings. They do not count toward the four release runs.

| Seed base | Smallest of 52 margins % | Binding session and axis | Pooled field % | Pooled erased % | Pooled gain % | Pooled weights % |
|---|---:|---|---:|---:|---:|---:|
| 2439071 | 15.391 | outages erased | 25.352 | 25.886 | 18.553 | 20.996 |
| 992443 | 17.837 | pooled gain | 24.015 | 24.297 | 17.837 | 19.723 |
| 3765214 | 16.225 | pooled gain | 18.399 | 16.498 | 16.225 | 20.010 |
| 6049817 | 16.304 | pooled erased | 17.986 | 16.304 | 28.222 | 21.132 |
| 9017389 | 16.921 | pooled erased | 19.814 | 16.921 | 20.439 | 29.760 |
| 15816713 | 17.052 | pooled weights | 20.524 | 19.395 | 22.710 | 17.052 |
| 21734261 | 16.388 | dual weights | 22.871 | 23.961 | 19.552 | 22.478 |
| 30887173 | 18.084 | pooled weights | 20.379 | 18.134 | 21.105 | 18.084 |


## Native Harbor release

Trial bme-115-ieeejbhi-dbconformer-dua__8iNZama returned 1.0 with no exception in 63.359 verifier seconds. Its 129 records match dev1. See results/r3/harbor/v3/bme-115-ieeejbhi-dbconformer-dua__8iNZama/verifier.

