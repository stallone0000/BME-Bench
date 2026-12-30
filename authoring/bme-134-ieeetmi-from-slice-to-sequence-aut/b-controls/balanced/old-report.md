# Independent Role B verification

The first inspection covered only the nine public files and handoff. SHA-256 matched throughout. I found no prohibited identifiers or provenance in the public surface. License links and corporate notices remain. The ARM64 imaging base inherits root. The task explicitly allocates zero GPUs and specifies CPU inference. I found no blocking ambiguity in the matching and measurement rules.

I moved the existing tests to pre-b-tests-unread without reading them. I froze the four new files in b-controls/independent/freeze.sha256 before running the solution or consulting earlier results. The source record and upstream evaluation hook confirm that this is an adapted tracking pipeline. The fixed decoder gathers proposals, runs masked attention, transforms boxes and feeds queries into the next plane. The protected loop assigns identities and terminates unused histories.

## Independent workload

The generator seeds NumPy with [13401, regime index, volume index]. Each of 12 regimes contains eight 18-plane volumes with six labeled nodes and a long vessel. Thin and thick vary axial spacing and blur. Oblique changes in-plane slope. Taper includes three- and four-plane nodes. Inferior and superior place ends at the scan boundaries. Motion introduces shared displacement steps. Streak adds an oblique band and higher noise. Duplicate and dropout stress competing queries and absent interior proposals. Adjacent places lateral neighbors near contact. Succession starts a second node immediately after a nearby first node. All include varying line artifacts, correlated background and noisy proposals. Contrast and pixel spacing favor the higher signal and finer sampling portions of the public range. This suite does not establish performance on the lowest contrast phantoms or patients.

The grader stages only three files in a fresh directory and verifies protected hashes. An isolated Python interpreter receives image data without labels. Counters check attention, postprocessing, refinement and association on all 1,728 planes. The worker checks argument preservation, real outputs and peak RSS. The fixed loop enforces causal histories and finalization constraints. The scoring process checks support, field bounds, overlap and durations. These checks catch ordinary bypasses but cannot sandbox malicious root code or prove an absence of covert cross-call state. The manual runs disable networking. The supplied task file does not explicitly disable Harbor networking. No verifier step requires internet.

Greedy whole-volume matching uses strict IoU above 0.1 with truth and proposal birth order resolving ties. Each metric pools its own observations. Each of 12 regimes and the pooled group has seven mandatory checks with equal veto power. There are 91 checks on 96 volumes and 576 truths. Missing denominators fail. Perfect truth passed on all 96 volumes. The audit rejected 480 malformed predictions covering singletons, duplicate rows, nonfinite values, out-of-field boxes and duplicate identities. The offline oracle repeat matched every native case exactly.

## Native Harbor 0.28.0

| Agent | Reward | Verify s | Inference s | Worker peak KiB | Exceptions |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 21.158757 | 16.82902961410582 | 591760 | 0 |
| nop | 0.0 | 10.004572 | 5.999164299108088 | 549716 | 0 |

Four times the measured oracle verification time is 84.635028 s, within the 600 s budget. Inference remained below 480 s and worker RSS below 3 GiB. The smallest continuous accuracy margin was 50.164% on pooled boundary change, above the preferred 15–24% band.

## Discrimination

| Candidate | Reward | Passed | Failed | Regimes with failures |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 91 | 0 | 0 |
| nop | 0.0 | 13 | 78 | 12 |
| bypass | 0.0 | 0 | 91 | 12 |
| static | 0.0 | 0 | 91 | 12 |
| competent | 0.0 | 36 | 55 | 12 |
| prior-winning | 0.0 | 71 | 20 | 11 |
| strong | 0.0 | 48 | 43 | 12 |
| old-oracle | 0.0 | 87 | 4 | 0 |
| repeat | 1.0 | 91 | 0 | 0 |
| line | 0.0 | 90 | 1 | 1 |
| preferred | 1.0 | 91 | 0 | 0 |

Nop discards every proposal and passes only the false-positive checks. Bypass compiles a standalone driver that emits raw proposals and fails protected-source validation before scoring. Static links just the highest eligible raw detection. Competent is the archived winning classical submission with robust nonlinear ellipse regression, affine background, Hungarian links and phase-based taper detection. Prior-winning is the archived measured-center variant. Old-oracle replays revision/old/solution. Repeat uses the current oracle.

Strong adds a fit over 101 phase samples and blends measured widths with the ellipsoid profile. Line adds three passes of alternating clipped row and column means before this same solver. Preferred gives fresh proposals a 0.15 advantage over propagated proposals during suppression. This allows births at a previous endpoint even when a propagated anchor also lands on the new node. These controls use only the public callback inputs and retain the full upstream loop. Neither line nor preferred fits global motion or smooths measured centers.

## Exact score comparison

The regime rows give each candidate's independent maximum over the twelve regimes. The oracle column identifies its worst regime, with ties reported in generation order. Margin is 100 × (1 − oracle / ceiling). Area losses are fractions, geometry is in mm, and the last two metrics are counts. JSON files retain all individual regime values.

| Scope | Metric | Ceiling | Oracle | Oracle group | Margin | Preferred | Line | Strong | Competent | Prior-winning | Old-oracle |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| pooled | missed | 0.0163 | 0.006573446000316553 | pooled | 59.672 % | 0.006628829204677359 | 0.010016868125828669 | 0.02600690010676343 | 0.02438715075612457 | 0.013417774579860684 | 0.013269842007661733 |
| pooled | excess | 0.00875 | 0.0032946863159524827 | pooled | 62.346 % | 0.004890955271056332 | 0.0049067285774430855 | 0.019711430891018112 | 0.025522175938555047 | 0.015538065204425468 | 0.01100009341024771 |
| pooled | center | 0.0365 | 0.013945044547264205 | pooled | 61.794 % | 0.020371065242546525 | 0.020351741923056894 | 0.07965444483236986 | 0.07959287712819639 | 0.05288555134695088 | 0.03667394544563992 |
| pooled | diameter | 0.0595 | 0.027741545821706765 | pooled | 53.376 % | 0.027664199592516644 | 0.027571183914021496 | 0.06619286817511896 | 0.12658118108568683 | 0.06527956008428819 | 0.06509739342797739 |
| pooled | change | 0.04 | 0.019934475239456823 | pooled | 50.164 % | 0.025495608955839855 | 0.02550651791680043 | 0.07737483917509448 | 0.11306911450437893 | 0.05838923777736546 | 0.04330607426536319 |
| pooled | misses | 28.8 | 0 | pooled | 100.0 % | 0 | 2 | 5 | 0 | 0 | 0 |
| pooled | false_positives | 28.8 | 0 | pooled | 100.0 % | 0 | 0 | 0 | 0 | 0 | 0 |
| regimes | missed | 0.0263 | 0.00814763976092049 | streak | 69.02 % | 0.010756638995714175 | 0.04636365389709894 | 0.11698605969188065 | 0.035685811965188226 | 0.01765276670042667 | 0.016174734855376904 |
| regimes | excess | 0.0146 | 0.004929666179958439 | streak | 66.235 % | 0.009169388214871758 | 0.009202248310886856 | 0.022173812982300756 | 0.028869544787668806 | 0.018062139145009624 | 0.012218583607747855 |
| regimes | center | 0.059 | 0.021810414627382473 | streak | 63.033 % | 0.04220217151002774 | 0.042183541776637135 | 0.0984641500411488 | 0.0984641500411488 | 0.07084960293623237 | 0.04679962530951338 |
| regimes | diameter | 0.089 | 0.03129139765052814 | streak | 64.841 % | 0.03160353784225499 | 0.03156234123665012 | 0.07408818448319739 | 0.14878886761097618 | 0.07355916359713686 | 0.07440075651208196 |
| regimes | change | 0.0585 | 0.02305292284591857 | streak | 60.593 % | 0.035002457576135355 | 0.03506711866972141 | 0.09761657139779577 | 0.1390724147492691 | 0.0761889743172811 | 0.05184106632342698 |
| regimes | misses | 2.4000000000000004 | 0 | thin | 100.0 % | 0 | 2 | 5 | 0 | 0 | 0 |
| regimes | false_positives | 2.4000000000000004 | 0 | thin | 100.0 % | 0 | 0 | 0 | 0 | 0 | 0 |

## Decision and reproducible counterexample

**Needs Role A repair.** Preferred passes 91/91 with reward 1.0, no misses and no false positives. Even Line fails only one axis in one regime. Its repeat reproduces all 91 values. This fails the requirement that a competent classical solution lose on at least two axes or regimes. This finding applies to this frozen independent draw. Role A's development suite has a different workload distribution.

The sole change from Line to Preferred is ranking candidates by score minus 0.15 for propagated rows during spatial suppression. In succession (regime 11, volume seeds 0 through 7), the first node spans planes 2–8 and its neighbor spans 9–15. The two missed objects disappear. Missed area drops from 0.04636365389709894 to 0.005617765822686281 against 0.0263. Oracle scores 0.006073039886973983. Both controls pass all pooled limits. The local corrections and online assignment solve this draw without recovering common patient motion.

Role A should test Preferred on fresh draws and specify representative acquisition ranges by regime, especially for low enhancement, pixel spacing, noise and blur. Include cases where motion correction and temporal consistency matter independently of resolving the serial pair. Revalidate the oracle margin and the two-axis discrimination requirement on independent seeds. The current easy draw alone cannot establish that tighter limits would be fair across the public range.

From the repository root, the following commands reproduce the results. Native replay replaces the two named Harbor job directories. Each manual script uses the prescribed image tag and removes it on exit.

```bash
id=bme-134-ieeetmi-from-slice-to-sequence-aut
b=authoring/$id/b-controls/independent
(cd tasks/$id/tests && sha256sum -c ../../../$b/freeze.sha256)
bash "$b/native.sh"
bash "$b/replay.sh"
bash "$b/extra.sh"
bash "$b/line.sh"
bash "$b/preferred.sh"
python3 "$b/summarize.py"
```

For a direct replay of the winning submission use the saved preferred/code directory as /workspace with the public image and mount the frozen task tests under /tests. The raw measurements are in preferred/logs/verifier/results.json and the native copies are oracle-results.json and nop-results.json in the same independent control directory.
