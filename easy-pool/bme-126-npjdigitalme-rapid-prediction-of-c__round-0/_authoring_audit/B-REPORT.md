# Role B repair verification

**Ready for C.** Both native Harbor 0.28.0 Docker trials finished without exceptions. All four negative controls and the archived solver earned zero.

## Scope and independence

I reviewed the seven public files first. Their hashes matched the handoff. I found no identifying publication, repository, user, machine, private path or mirror references in their contents. The authorized physics-robotics ARM64 image defaults to root. The task is CPU-only. The public contract resolves lead ties by allowing any choice meeting both tolerances. Every ceiling is inclusive.

This was a repair replay. I retained the previous independent Role B phantom, seeds and shuffle, checked the revised pooled bounds against the contract, and froze the revised verifier before inspecting the solution. The original and current manifests are in b-controls/round0.sha256 and freeze.sha256. Role A had already seen this cohort during repair, so this establishes performance on the specified benchmark only.

The generator uses the retained sparse neighborhood and integral projection on irregular imaging samples. The worker exercises the upstream ventricular inference path through region assignment, sample cloning and coordinate-based site selection. I checked these against the upstream electrophysiology predictor and integral transform. The challenge couples first-arrival physics, multi-beat calibration and delayed pacing. It makes no clinical efficacy claim.

## Workload and checks

Two equally weighted hearts per regime use seed 704610 plus the zero-based subject index, in permutation seed 1847. Short, elongated and dilated hearts vary geometry. Reverse, low_twist and dense vary fiber direction, rotation and sampling. Early and late skew clutter polarity to 0.1 and 0.9. Drift reaches 7 ms, loss reaches 18% dropout, jitter reaches 0.5 ms and slow_sector includes 0.19 and 2.0 conductivities. Each heart includes 0 and 12 ms lead delays. The audit found 1080–1530 nodes, 8952–12750 distinct connected edges, 210–240 contacts, 120–255 foci and 16–61 leads.

The parent reconstructs endpoint metric products, undirected shortest paths and every delayed dual-site map. It verifies exact focus, finite numeric domains, coefficient and field tolerances, predicted optimality, true regret and rank errors. It averages the six errors over 24 hearts. All 24 subject checks, execution and pooling must pass. A private audit accepted all 24 clean outputs and rejected 216 malformed or physically inconsistent variants. The contract specifies valid inputs, so malformed data tests target outputs.

The worker imports a fresh copy without bytecode caches, runs as UID 65534, and writes numeric arrays into a new temporary output directory. The parent checks prefix hashes, and the worker checks bound code, calls and input bytes. The parent samples container working memory, enforces 540 seconds, kills the process group and fails closed on missing results. The shell initializes failure logs and cleans temporary state. This shared container is not a security boundary against a hostile root agent. Memory sampling can miss very short spikes. A private reverse-order replay reproduced all 24 per-heart result records exactly.

## Harbor and controls

| Run | Pass | Fail | Reward | Verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|
| Harbor oracle FiN9bhW | 26 | 0 | 1.0 | 32.580461 | 0 |
| Harbor nop yCC9Fna | 0 | 26 | 0.0 | 7.781869 | 0 |

The 600-second timeout provides 18.42 times the observed oracle verifier duration. Its worker took 27.821 seconds and sampled peak usage was 726085632 bytes including the evaluator. The limit is 3221225472 bytes.

| Private control | Pass | Fail | Reward | Finding |
|---|---:|---:|---:|---|
| nop | 0 | 26 | 0.0 | Unimplemented edge response |
| standalone bypass | 0 | 26 | 0.0 | Smoke passed, predictor prefix replaced |
| static | 1 | 25 | 0.0 | Unit conductivities and middle ranks failed all hearts |
| strong competent baseline | 15 | 11 | 0.0 | Ten hearts in eight regimes and all six pooled axes failed |
| archived round 0 solver | 25 | 1 | 0.0 | Two physical limits exceeded on heart 10 |

The independent strong control uses bounded robust least squares, paired calibration differences, a 12-focus shortlist, all 64 rank/dropout combinations, alternating shared-clock and conductivity refits, exact fields and lead optimization. Failures occurred in elongated, early, loss, slow_sector, late, reverse, dilated and low_twist. Maximum true regret was 4.707867316473809 ms against 0.41 ms. The oracle achieved zero regret on all hearts.

For a repeatable comparison use early heart 10, seed 704620. The archived solver produced material 3.916427384829254 and baseline 0.8710301841201857 against 2.23 and 0.64. The strong control produced 16.23387667814251 and 2.530626786270659. The repaired oracle produced 1.1423675937460132 and 0.20996426327806028. The archive is the prior failed reference recorded in the repair directory. No separate prior winning submission was identified.

## Continuous margins

Headroom equals 100 times one minus the error divided by its ceiling. Peaks are in milliseconds. Each worst value is the maximum over all hearts for that method.

| Scope | Axis | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| mean | material | 0.7660876875641621 | 2.2337320820275424 | 1.007 | 23.92% |
| mean | baseline | 0.17204003832089565 | 0.8010515198459304 | 0.222 | 22.50% |
| mean | paced | 0.18693230322543028 | 0.5811939504755853 | 0.235 | 20.45% |
| mean | peaks | 0.218732882074534 | 0.9829990865944378 | 0.26 | 15.87% |
| mean | false_accept | 0.7713037731678775 | 4.865078409938964 | 1.85 | 58.31% |
| mean | miss | 0.5888117499967016 | 4.562739125571893 | 1.55 | 62.01% |
| worst | material | 1.5442239719017434 | 16.23387667814251 | 2.23 | 30.75% |
| worst | baseline | 0.39402836455930224 | 11.11150324446804 | 0.64 | 38.43% |
| worst | paced | 0.4194072393449456 | 7.235324306249988 | 0.77 | 45.53% |
| worst | peaks | 0.3767924014573689 | 13.194042227068561 | 1.07 | 64.79% |
| worst | false_accept | 2.8021015761821366 | 16.287215411558662 | 4.35 | 35.58% |
| worst | miss | 1.7699115044247815 | 25.636672325976228 | 4.9 | 63.88% |

## Reproduction

From the task directory build the environment with the authorized manual tag. Run the following commands in Bash. The Harbor script replaces the two task-specific job directories. Raw control results are in b-controls under each control's logs directory. The Harbor trial directories are under synth/b-verify-jobs.

```bash
id=bme-126-npjdigitalme-rapid-prediction-of-c
image=bmebench-b-$id:verify
docker build -t "$image" environment
cd "../../authoring/$id/b-controls"
bash replay.sh nop bypass static strong
bash archived.sh
bash reverse.sh
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/audit.py:/audit.py:ro" -v "$(realpath ../../../tasks/$id/tests):/tests:ro" "$image" env PYTHONPATH=/workspace python3 /audit.py
bash harbor.sh
python3 summarize.py
docker rmi -f "$image" || true
```
