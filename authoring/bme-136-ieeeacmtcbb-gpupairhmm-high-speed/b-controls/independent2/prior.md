# Role B independent verification

**Needs repair.** A complete classical planner and separately implemented CUDA engine scored 1.0. It passed all 60 numerical panels and all 65 resource checks. Three of four required negative controls failed. The frozen suite does not discriminate sufficiently. The public contract and repaired oracle both passed review.

## Blind review and verifier

All 14 public hashes matched. The authorized ARM64 compbio GPU image retains root. No identifying publication or local infrastructure leaks were found. After freezing the new tests I confirmed that sequence conversion, warp PSSM construction and layout templates correspond to the upstream source snapshot. The previous verifier was moved aside unread. The SHA-256 manifest is in b-controls/freeze.sha256.

The verifier checks fixed source bytes, copies five regular source files, rebuilds with nvcc and runs a fresh engine under an unprivileged UID. The fixed driver converts sequences, launches both directions and joins on the GB10. The CPU audit uses column DP with two moments, a backward sweep separating mandatory first horizontal or diagonal motion from optional vertical motion, and unsplit forward evaluation for every answer. It checks all nonpadding fields, sign, finiteness, binary framing and legal cuts. Inputs are valid by contract. The bypass control compiles and runs independently before fixed-source rejection. Source checks and launch preservation are defenses against ordinary bypasses. Arbitrary hostile native code remains outside that protection.

Each regime contains five panels seeded by 734113 + 101k + j. The workloads cover minimal dimensions, warp boundaries, N-rich inputs, high-confidence mismatch, burst and asymmetric gap costs, tandem repeats, duplicates, near-full reads, GC bias, quality drift and maximum panel size. Metrics use read or base weights from the contract and exact cross multiplication. Each panel and budget is mandatory.

## Native Harbor 0.28.0 and controls

Oracle verification took 46.766955 s and nop took 41.898874 s. Both jobs completed with zero exceptions. The 600 s timeout is 12.83 times oracle verification. Logs are in synth/b-verify-jobs/bme-136-ieeeacmtcbb-gpupairhmm-high-speed-{oracle,nop}. Manual controls ran offline with a 3 GiB memory limit. Peak figures are container cgroup measurements. GB10 does not report separate VRAM totals through nvidia-smi. The fixed driver uses at most 2,560 boundary records of 6,160 bytes per panel plus under 1 MiB of other explicit device buffers. The cgroup measurement alone cannot prove a combined GPU and CPU cap for arbitrary submissions.

|Run|Pass|Fail|Reward|Peak bytes|
|---|---:|---:|---:|---:|
|Oracle|125|0|1.0|562655232|
|Nop|26|99|0.0|549277696|
|Standalone bypass|0|1|0.0|238755840|
|Midpoint|86|39|0.0|549072896|
|Competent|125|0|1.0|554696704|
|Competent with oracle kernels|125|0|1.0|554807296|

The bypass failed before panel evaluation. Midpoint uses the correct device recurrence and a fixed half cut. The competent planner prices each literal fragment by length plus 120 divided by its frequency, tries five skew penalties, performs shuffled single-candidate coordinate descent, and selects by storage, work, skew and block idle cost. Its device implementation uses four boundary messages and a serial lane-zero join. The initial device draft lost terminal insertions and failed 55 panels. I consulted the oracle recurrence after that failure and corrected the vertical closure in the private control. Its planner, forward messages and join are independently written. The run with oracle kernels isolates the planner.

## Oracle and competent baseline

Headroom is the unused fraction of the inclusive ceiling. Numerical rows below report the maximum consumed fraction of the allowed error across all panels.

|Scope|Metric|Oracle|Competent|Ceiling|Oracle headroom|
|---|---|---:|---:|---:|---:|
|pooled|L|0.07497351979209717|0.07512698268602039|0.11|31.8423%|
|pooled|R|0.07497351979209717|0.07512154451842507|0.11|31.8423%|
|pooled|B|0.1500271037275597|0.15047351806383724|0.22|31.8059%|
|pooled|S|0.03196996981198463|0.03196670316281364|0.0535|40.2430%|
|pooled|W|0.0|0.00012843605657573542|0.00605|100.0000%|
|minimal|L|0.07506449432541389|0.07506449432541389|0.112|32.9781%|
|minimal|R|0.07506449432541389|0.07506449432541389|0.112|32.9781%|
|minimal|B|0.15033190160093712|0.15033190160093712|0.224|32.8875%|
|minimal|S|0.031706349833183545|0.031706349833183545|0.055|42.3521%|
|minimal|W|0.0|0.0|0.0063|100.0000%|
|lane_edges|L|0.07502925452584723|0.07502925452584723|0.112|33.0096%|
|lane_edges|R|0.07502925452584723|0.07502925452584723|0.112|33.0096%|
|lane_edges|B|0.15|0.15|0.224|33.0357%|
|lane_edges|S|0.0320537824381066|0.0320537824381066|0.055|41.7204%|
|lane_edges|W|0.0|0.0|0.0063|100.0000%|
|wildcard|L|0.07495315427857589|0.07625005364013904|0.112|33.0775%|
|wildcard|R|0.07495315427857589|0.07616422941768265|0.112|33.0775%|
|wildcard|B|0.15|0.1525|0.224|33.0357%|
|wildcard|S|0.03199813093915539|0.03195998684028589|0.055|41.8216%|
|wildcard|W|0.0|0.001814427829568917|0.0063|100.0000%|
|low_signal|L|0.07496835751143997|0.07496835751143997|0.112|33.0640%|
|low_signal|R|0.07496835751143997|0.07496835751143997|0.112|33.0640%|
|low_signal|B|0.15|0.15|0.224|33.0357%|
|low_signal|S|0.03089605036835102|0.03089605036835102|0.055|43.8254%|
|low_signal|W|0.0|0.0|0.0063|100.0000%|
|indel_bursts|L|0.07495649846071477|0.07495649846071477|0.112|33.0746%|
|indel_bursts|R|0.07495649846071477|0.07495649846071477|0.112|33.0746%|
|indel_bursts|B|0.15|0.15|0.224|33.0357%|
|indel_bursts|S|0.03212078155191527|0.03212078155191527|0.055|41.5986%|
|indel_bursts|W|0.0|0.0|0.0063|100.0000%|
|asymmetric|L|0.07500184733614128|0.07500184733614128|0.112|33.0341%|
|asymmetric|R|0.07500184733614128|0.07500184733614128|0.112|33.0341%|
|asymmetric|B|0.15|0.15|0.224|33.0357%|
|asymmetric|S|0.03177418163008941|0.03177418163008941|0.055|42.2288%|
|asymmetric|W|0.0|0.0|0.0063|100.0000%|
|periodic|L|0.07501941581797052|0.07755586522943714|0.112|33.0184%|
|periodic|R|0.07501941581797052|0.07750353891150243|0.112|33.0184%|
|periodic|B|0.15|0.155|0.224|33.0357%|
|periodic|S|0.032144883312311|0.03210081904457651|0.055|41.5548%|
|periodic|W|0.0|0.0013676003054899383|0.0063|100.0000%|
|duplicates|L|0.07500558552232613|0.07500558552232613|0.112|33.0307%|
|duplicates|R|0.07500558552232613|0.07500558552232613|0.112|33.0307%|
|duplicates|B|0.15|0.15|0.224|33.0357%|
|duplicates|S|0.03135339865734682|0.03135339865734682|0.055|42.9938%|
|duplicates|W|0.0|0.0|0.0063|100.0000%|
|long_reads|L|0.07493025109605421|0.07493025109605421|0.112|33.0980%|
|long_reads|R|0.07493025109605421|0.07493025109605421|0.112|33.0980%|
|long_reads|B|0.15|0.15|0.224|33.0357%|
|long_reads|S|0.031869270625747306|0.031869270625747306|0.055|42.0559%|
|long_reads|W|0.0|0.0|0.0063|100.0000%|
|gc_shift|L|0.07498021878650105|0.07498021878650105|0.112|33.0534%|
|gc_shift|R|0.07498021878650105|0.07498021878650105|0.112|33.0534%|
|gc_shift|B|0.15|0.15|0.224|33.0357%|
|gc_shift|S|0.03075821705328996|0.03075821705328996|0.055|44.0760%|
|gc_shift|W|0.0|0.0|0.0063|100.0000%|
|drift|L|0.07505326360643037|0.07505326360643037|0.112|32.9882%|
|drift|R|0.07505326360643037|0.07505326360643037|0.112|32.9882%|
|drift|B|0.15|0.15|0.224|33.0357%|
|drift|S|0.03280553941506876|0.03280553941506876|0.055|40.3536%|
|drift|W|0.0|0.0|0.0063|100.0000%|
|max_panel|L|0.07497926105545274|0.07497926105545274|0.112|33.0542%|
|max_panel|R|0.07497926105545274|0.07497926105545274|0.112|33.0542%|
|max_panel|B|0.15|0.15|0.224|33.0357%|
|max_panel|S|0.03254418990491992|0.03254418990491992|0.055|40.8287%|
|max_panel|W|0.0|0.0|0.0063|100.0000%|
|Numerical|left|1.6703952555363835e-07|1.6703952555363835e-07|1|100.0000%|
|Numerical|right|1.572375658928164e-07|1.572375658928164e-07|1|100.0000%|
|Numerical|log10p|2.842170943040401e-07|2.842170943040401e-07|1|100.0000%|
|Numerical|mean|1.8474111129762605e-05|3.0127011996228248e-05|1|99.9982%|

## Reproduction and repair

From the benchmark root run the following commands. The independent control uses only its own three source regions. Its pooled W is 0.00012843605657573542 against 0.00605. Even its wildcard W is 0.001814427829568917 against 0.00630.

```bash
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/recheck/independent.sh
bash authoring/$id/b-controls/recheck/run.sh
docker rmi -f bmebench-b-$id:verify || true
```

The generator's regular panels have 24 fragments per side in six equal-length quartets and 160 edges. With six or more uses per original fragment before duplicate replacement, local frequency pricing usually recovers the planted split directly. Exact quartets make W zero for the oracle. This counterexample establishes a weakness of this frozen distribution. It does not establish that every legal distribution is easy.

For the next pass, calibrate against this control on irregular fragment degrees, several overlapping junction choices, unequal length multiplicities and panels where moving individual cuts loses reuse. Require two independent failures and recheck at least 15% oracle margin before release. Preserve the public mathematical rules or document any new constraints explicitly. No numbered prior-round winning submission was identified in the handoff.
