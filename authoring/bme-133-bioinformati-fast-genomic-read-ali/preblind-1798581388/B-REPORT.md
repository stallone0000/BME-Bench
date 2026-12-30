# Independent verification of paired alignment export

## Blind audit

All 17 public hashes matched. No prohibited attribution, host or mirror strings were found. The MIT notice names the institutional rights holder. The base image is bmebench-base-compbio-gpu on ARM64 with the default root user. The public contract requests CPU execution and zero GPUs. The fixed BWT, interval seeding, suffix lookup and insert scoring run for every panel. The indices and orientations they return determine the denominator. This is a synthetic targeted alignment workload with no clinical efficacy claims.

I preserved the previous tests unopened outside the task. I wrote and hashed a complete independent verifier before reading solution files. The first manual oracle trial had worst A of 12.67916667 and U of 10.74895833, below the required 15% margin. I calibrated only the generator after that blind freeze. I reduced the frequency of identical fragments, introduced missing calls and ambiguous insertions, and reduced the share of simultaneous gaps. The second run still had pooled A of 10.39661458. The final run uses both one-base and eight-base dropout offsets and restores one clean mate in a subset of double-gap pairs. Initial and intermediate generators and both hash manifests are in b-controls. The scoring implementation, public inputs, ceilings and oracle were unchanged. All reported controls and Harbor runs use the final freeze.

## Independent checks

Each of 12 deterministic streams contains 20 panels of 48 pairs. The seed is 3197107 + 7919 times the zero-based stream index. Equal pair counts give each family weight 1/12. Regimes cover short and long windows, conversion and reversed chemistry, quality bursts, sparse and dense gap openings, identical copies, insert tails, ambiguous calls, band-edge gaps and switching states. A single failed mandatory check zeros the reward.

The grader compares immutable units and both prefixes against frozen copies, builds in a fresh directory and runs a static mapper as an unprivileged user in a chroot with a 1 GiB address-space limit and 32 MiB file limit. Manual runs also use a 3 GiB cgroup, two CPUs and no network. The audit executable links only frozen sources. Its forward recurrence sums over the preceding match and each possible intervening gap of up to 16 bases. Independent path parsing enforces the band, endpoints, consumption, adjacency and uniqueness. Shared-state products give the denominator and all-partner marginals. The private check.cpp compared 128 small forward sums with 7,596 enumerated paths and rejected nine malformed paths. The fixed stream contract requires valid inputs, so malformed data tests target submissions.

## Native Harbor 0.28.0

| Agent | Reward | Verify seconds | Timeout multiple | Exceptions | Trial |
|---|---:|---:|---:|---:|---|
| oracle | 1.0 | 21.765626 | 27.57 | 0 | bme-133-bioinformati-fast-genomi__rVVAAiN |
| nop | 0.0 | 5.092631 | 117.82 | 0 | bme-133-bioinformati-fast-genomi__EKvsesn |

## Discrimination

| Submission | Passed | Failed | Regimes failing | Reward |
|---|---:|---:|---:|---:|
| oracle | 21 | 0 | 0 | 1.0 |
| nop | 1 | 20 | 12 | 0.0 |
| standalone-bypass | 0 | 1 | build gate | 0.0 |
| naive | 5 | 16 | 12 | 0.0 |
| strong-competent-baseline | 7 | 14 | 12 | 0.0 |
| lower-cutoff | 19 | 2 | 1 | 0.0 |
| tuned | 19 | 2 | 1 | 0.0 |
| refined | 21 | 0 | 0 | 1.0 |

The starter returns no picks. The standalone driver compiled and emitted a smoke placement but failed source integrity. The naive control uses one centered gap and the first hit. The competent control uses exact forward normalization and best-first traceback from a Viterbi table, retaining up to 24 paths per state above a relative 1e-4 floor. It rescores the union under both states and ranks the Cartesian products using the shared mixture. It keeps up to 64 pairs above a posterior cutoff with a best-pair fallback. The four versions differ only in that cutoff. The first spends too little on mate coverage.

| Check | Ceiling | Oracle | Oracle margin | Strong 0.008 | Strong 0.003 | Strong 0.0026 | Strong 0.0024 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled_J | 0.098 | 0.0751744213501 | 23.29% | 0.0846134389659 | 0.0671213468362 | 0.0660486470827 | 0.0656104153477 |
| pooled_M | 0.0435 | 0.0300975953985 | 30.81% | 0.0618116688631 | 0.0418968112922 | 0.0407027424624 | 0.0403100885251 |
| pooled_A | 11.7 | 8.98151041667 | 23.23% | 7.51831597222 | 10.8824652778 | 11.2664930556 | 11.4421875 |
| pooled_U | 10.0 | 7.90043402778 | 21.00% | 6.54236111111 | 8.25234375 | 8.46927083333 | 8.57256944444 |
| worst_J | 0.114 | 0.0909336389307 | 20.23% | 0.0987842736193 | 0.0820434610135 | 0.0810169912249 | 0.0804788582579 |
| worst_M | 0.052 | 0.0394067658005 | 24.22% | 0.0718237369941 | 0.0532116815108 | 0.0522799825384 | 0.0517095884446 |
| worst_A | 13.1 | 10.2395833333 | 21.84% | 8.58958333333 | 12.2614583333 | 12.5364583333 | 12.8104166667 |
| worst_U | 11.0 | 8.78854166667 | 20.10% | 7.240625 | 9.1 | 9.39166666667 | 9.49791666667 |

Margin is the unused fraction of the ceiling. The 21 checks count one build, twelve regime checks and eight aggregate ceilings. Full precision values are in results.json for each run.

## Reproduction

From the benchmark root, build the task environment with the designated tag and run the following commands. Use fresh Harbor job names or archive the previous job directories first. The private launcher records logs and peak cgroup bytes in each control directory.

~~~bash
id=bme-133-bioinformati-fast-genomic-read-ali
b=authoring/$id/b-controls
docker build -t bmebench-b-$id:verify tasks/$id/environment
for mode in oracle3 nop standalone-bypass naive strong-competent-baseline lower-cutoff tuned refined
do
    bash "$b/run.sh" "$mode"
done
bash "$b/harbor.sh"
docker rmi -f bmebench-b-$id:verify || true
~~~

## Decision and reproducible counterexample

**needs_a_repair**. The refined control scores 1.0 using one global threshold of 0.0024 for every pair. It does no marginal calculation, row reuse optimization or regime-specific budgeting. It operates entirely through both required functions. This is a discrimination failure on the frozen workload. The cutoff sweep used grader feedback, so it does not estimate a blind agent success rate.

For a minimal replay run the build above and invoke b-controls/run.sh with argument refined. The installer substitutes 0.0024 for 0.008 in select.inc. The limiting regimes are long for mate loss (0.051709588445), short for paired work (12.810416667), and low_quality for row work (9.497916667). The full run used 175,996,928 peak cgroup bytes. The 0.0026 run missed only long by 0.000279982538 on mate loss.

Role A should recalibrate against this sweep and independent seeds. On this suite, trial ceilings of 11.1 pooled A, 12.1 worst A and 0.049 worst M would preserve oracle margins of 19.09%, 15.38% and 19.58% respectively. They would reject the passing control in short, long, low_quality, twins and unknown. These candidate bounds need fresh validation across Role A populations, especially worst A. If those populations leave too little margin, increase the share of panels that reward distinct mate coverage and row reuse, then remeasure both implementations. No public threshold was changed here.

