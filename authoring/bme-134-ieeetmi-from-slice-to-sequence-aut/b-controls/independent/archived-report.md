# Independent verification requires repair

The public thresholds admit a classical tracker on the independent suite. It passed twice with identical family metrics and per-volume statistics. The prior measured-center strategy passed too. This finding applies to the frozen workload below. It does not establish that every generator allowed by the contract is equally easy.

## Public review and isolation

All nine SHA-256 hashes matched PUBLIC-HANDOFF.md. The public files have generic corporate notices and Apache licensing. I found no paper or repository identifier, personal account, host, internal path or mirror. The Dockerfile inherits root from the authorized ARM64 imaging base. The explicit CPU contract and zero GPU reservation govern this task. No material scoring ambiguity surfaced.

I moved the preexisting tests to b-controls/prior-unread without reading them. I froze the new files in b-controls/freeze.sha256 before accessing private implementations. Harbor runs /tests/test.sh inside the main container. The fresh Python worker loads just the three submitted sources with checked protected bytes, invokes the fixed masked-attention decoder and autoregressive loop, checks callback counts and input mutation and writes new arrays in temporary storage. Truth stays in the grading process. The checks address ordinary submission bypasses. Python in a shared root container cannot guarantee isolation against hostile introspection or arbitrary native code. The 3 GiB check monitors worker high-water RSS. Manual replays also use a 3 GiB container limit.

Each regime contains eight 18-plane acquisitions with six annotated nodes and one long vessel per volume. Standard regimes vary sampling, slab thickness, visibility at volume ends and duplicate proposals. Adverse regimes vary motion, obliquity, streaks, enhancement, contact, axial succession and blur. All include texture, noisy proposals and possible interior gaps. Matching uses greedy whole-volume IoU with annotation and birth order tie breaks. The area, center, diameter and step means pool observations with their own denominators. Each volume inherits the mandatory regime verdict. A separate 97th check covers pooled constraints. Reward requires every check. Exact truth gave zero loss within 1e-10 on all volumes. Singleton tracks, duplicate boxes, nonfinite and out-of-field outputs were rejected.

## Harbor 0.28.0

| Agent | Reward | Passed / failed | Exceptions | Verification s | Inference s | Worker peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 97 / 0 | 0 | 9.215278 | 7.013484400231391 | 567196 |
| nop | 0.0 | 0 / 97 | 0 | 3.485079 | 1.7115639648400247 | 525164 |

The 600 s timeout exceeds four times 9.215278 s (36.861112 s). Oracle inference used under 2% of 480 s and less than 19% of 3 GiB. The smallest margin was motion misses, 2/48 against 5%, leaving 16.67%. The smallest continuous margin was 52.50% for missed area under motion. This is well outside the intended 15–24% range.

## Control matrix

| Control | Reward | Passed / failed | Failed groups |
|---|---:|---:|---|
| nop | 0.0 | 0 / 97 | reference, fine, thick, truncated_field_ends, repeated_queries, motion, oblique, streak, low_contrast, lateral_contact, serial, defocus, pooled |
| standalone-bypass | 0.0 | 0 / 97 | protected driver replacement |
| static | 0.0 | 0 / 97 | reference, fine, thick, truncated_field_ends, repeated_queries, motion, oblique, streak, low_contrast, lateral_contact, serial, defocus, pooled |
| strong | 0.0 | 88 / 9 | serial, pooled |
| competent | 1.0 | 97 / 0 | none |
| previous | 1.0 | 97 / 0 | none |
| prior-winning | 1.0 | 97 / 0 | none |

Nop discards all rows. The standalone driver emits proposal boxes directly. Static links unrefined proposals by distance and violates final overlap checks in some scans. Strong reuses the earlier independent Role B robust Gauss–Newton ellipse fit with affine background, confidence suppression, Hungarian matching and duration filtering. Competent adds a classical online test for the end of a tapered ellipsoid. It fits two equatorial widths for candidate lengths from observed length through nine and 11 possible phase offsets. A sufficiently better fit at the current length plus a shrinking tip closes the link. It returns the raw measured boxes. There is no global motion fit or final smoothing. Previous uses repair/prior_decoder.py and repair/prior.py. Prior-winning applies the archived ablation.sh measured-center change to those sources. No separately numbered round winner was identified.

## Reproduction and repair

Run these commands at repository root. The complete sources and raw results are under b-controls. The native trials are under synth/b-verify-jobs. The Harbor script replaces the two named verification jobs.

```bash
id=bme-134-ieeetmi-from-slice-to-sequence-aut
b=authoring/$id/b-controls
docker build -t bmebench-b-$id:verify tasks/$id/environment
for c in nop standalone-bypass static strong competent previous prior-winning; do bash "$b/replay.sh" "$c"; done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/harbor.sh"
```

Compare strong and competent on volumes.volume('serial', j) for j from 0 through 7, seeds 792711 through 792718. The serial pair occupies slabs 3–8 and 9–14. Simple matching merges them. The taper check resolves that failure and passes the entire suite. Check the continuous margins below before revising the public criteria. To distinguish algorithms, calibrate the public acquisition ranges and thresholds together on independent high-noise, motion and contact cohorts. Include the full competent and measured-center replays in calibration. Require two independent failures while retaining at least 15% oracle margin. The frozen suite and public limits were left unchanged.

## Exact losses and ceilings

Each score cell gives observed value / applicable maximum. Area maxima depend on the same submission’s other area loss. Misses and false positives are fractions of truth count. Center, diameter and change are in mm. Margin is 100 times one minus oracle value divided by ceiling.

| Regime | Metric | Oracle | Margin % | Strong | Competent | Prior-winning |
|---|---|---:|---:|---:|---:|---:|
| reference | missed | 0.008484724574926546 / 0.09842646530425268 | 91.3796 | 0.009444162645237845 / 0.09496810177107656 | 0.009444162645237845 / 0.09496810177107656 | 0.006971258705792502 / 0.09627039275434615 |
| reference | excess | 0.00796691836968415 / 0.09801222034005877 | 91.8715 | 0.012289872786154305 / 0.09724466988380973 | 0.012289872786154305 / 0.09724466988380973 | 0.010662009057067306 / 0.099222993035366 |
| reference | center | 0.02438305444448294 / 0.112 | 78.2294 | 0.03307873508442482 / 0.112 | 0.03307873508442482 / 0.112 | 0.02942219220871599 / 0.112 |
| reference | diameter | 0.03729673026983085 / 0.278 | 86.5839 | 0.048865595740373316 / 0.278 | 0.048865595740373316 / 0.278 | 0.03759545059327566 / 0.278 |
| reference | change | 0.02941243102671217 / 0.106 | 72.2524 | 0.04472395909602439 / 0.106 | 0.04472395909602439 / 0.106 | 0.035060208627998295 / 0.106 |
| reference | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| reference | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| fine | missed | 0.009321968080026893 / 0.10002179248159611 | 90.6801 | 0.010734368034011697 / 0.09607733702686531 | 0.010734368034011697 / 0.09607733702686531 | 0.008152966054891485 / 0.09753562829271467 |
| fine | excess | 0.0059727593980048775 / 0.0973424255359785 | 93.8642 | 0.01090332871641836 / 0.09621250557279064 | 0.01090332871641836 / 0.09621250557279064 | 0.009080464634106668 / 0.09827762715608682 |
| fine | center | 0.019936118058641036 / 0.112 | 82.1999 | 0.031271315085252674 / 0.112 | 0.031271315085252674 / 0.112 | 0.027988898486473058 / 0.112 |
| fine | diameter | 0.03655183779517287 / 0.278 | 86.8519 | 0.04846808397969941 / 0.278 | 0.04846808397969941 / 0.278 | 0.03590139822309752 / 0.278 |
| fine | change | 0.02551276894276793 / 0.106 | 75.9314 | 0.04082479460385374 / 0.106 | 0.04082479460385374 / 0.106 | 0.03200564948939436 / 0.106 |
| fine | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| fine | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| thick | missed | 0.010015660246820685 / 0.09831016960990033 | 89.8122 | 0.011662881507798177 / 0.09578897278055762 | 0.011662881507798177 / 0.09578897278055762 | 0.008316368580108613 / 0.0963053201860537 |
| thick | excess | 0.008112287987624603 / 0.09678747180254346 | 91.6185 | 0.011263784024302989 / 0.09546969479376147 | 0.011263784024302989 / 0.09546969479376147 | 0.010618349767432875 / 0.0981469051359131 |
| thick | center | 0.0305221059159725 / 0.112 | 72.7481 | 0.03886434240575073 / 0.112 | 0.03886434240575073 / 0.112 | 0.03391618689657242 / 0.112 |
| thick | diameter | 0.04178253205159916 / 0.278 | 84.9703 | 0.05221914907048993 / 0.278 | 0.05221914907048993 / 0.278 | 0.04093052576531864 / 0.278 |
| thick | change | 0.03367489072491216 / 0.106 | 68.2312 | 0.04872456521655902 / 0.106 | 0.04872456521655902 / 0.106 | 0.03877372093078585 / 0.106 |
| thick | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| thick | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| truncated_field_ends | missed | 0.010240788331357793 / 0.09991172719802217 | 89.7502 | 0.01216086535680916 / 0.09592545019131185 | 0.01216086535680916 / 0.09592545019131185 | 0.009396105909578949 / 0.09730256595908901 |
| truncated_field_ends | excess | 0.006110341002472291 / 0.09660736933491378 | 93.6751 | 0.011093187260860194 / 0.09507130771455267 | 0.011093187260860194 / 0.09507130771455267 | 0.009371792551138736 / 0.09728311527233684 |
| truncated_field_ends | center | 0.0244352236580685 / 0.112 | 78.1828 | 0.037635192158775074 / 0.112 | 0.037635192158775074 / 0.112 | 0.033777207178742046 / 0.112 |
| truncated_field_ends | diameter | 0.04108946096991132 / 0.278 | 85.2196 | 0.05361561507362522 / 0.278 | 0.05361561507362522 / 0.278 | 0.03910887571966287 / 0.278 |
| truncated_field_ends | change | 0.028104241178069384 / 0.106 | 73.4866 | 0.047634833510124514 / 0.106 | 0.047634833510124514 / 0.106 | 0.03696502478656366 / 0.106 |
| truncated_field_ends | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| truncated_field_ends | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| repeated_queries | missed | 0.010335490685257296 / 0.09993778808508161 | 89.6581 | 0.012760992220382118 / 0.09664557835738516 | 0.012760992220382118 / 0.09664557835738516 | 0.009104693841068523 / 0.09784414876292973 |
| repeated_queries | excess | 0.006077764893648005 / 0.09653160745179416 | 93.7039 | 0.010193027053268557 / 0.09459120622369431 | 0.010193027053268557 / 0.09459120622369431 | 0.008694814046337842 / 0.0975162449271452 |
| repeated_queries | center | 0.025430129783916653 / 0.112 | 77.2945 | 0.035120700920864015 / 0.112 | 0.035120700920864015 / 0.112 | 0.030916975279350174 / 0.112 |
| repeated_queries | diameter | 0.03708063982795273 / 0.278 | 86.6616 | 0.04926246500848884 / 0.278 | 0.04926246500848884 / 0.278 | 0.03541251095029647 / 0.278 |
| repeated_queries | change | 0.027152952055432344 / 0.106 | 74.384 | 0.04337820504536915 / 0.106 | 0.04337820504536915 / 0.106 | 0.03240101420534596 / 0.106 |
| repeated_queries | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| repeated_queries | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| motion | missed | 0.04636377431765837 / 0.09761597075214856 | 52.5039 | 0.015614609955016075 / 0.09287596005292965 | 0.015614609955016075 / 0.09287596005292965 | 0.04613794059393661 / 0.0944390622601655 |
| motion | excess | 0.008980036559814296 / 0.0677089805458733 | 86.7373 | 0.014905049933837936 / 0.09230831203598715 | 0.014905049933837936 / 0.09230831203598715 | 0.01295117217479312 / 0.06788964752485072 |
| motion | center | 0.03119938465272309 / 0.192 | 83.7503 | 0.044963965010244855 / 0.192 | 0.044963965010244855 / 0.192 | 0.043061939087872425 / 0.192 |
| motion | diameter | 0.05281620801678681 / 0.278 | 81.0014 | 0.07100794703067886 / 0.278 | 0.07100794703067886 / 0.278 | 0.053577302054180376 / 0.278 |
| motion | change | 0.03567955764737812 / 0.177 | 79.8421 | 0.05963707942996817 / 0.177 | 0.05963707942996817 / 0.177 | 0.04875881714445198 / 0.177 |
| motion | misses | 0.041666666666666664 / 0.05 | 16.6667 | 0.0 / 0.05 | 0.0 / 0.05 | 0.041666666666666664 / 0.05 |
| motion | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| oblique | missed | 0.012887530792793441 / 0.09814487854831924 | 86.8689 | 0.015585825015278767 / 0.09294965518248431 | 0.015585825015278767 / 0.09294965518248431 | 0.012142956160945595 / 0.09537486611322986 |
| oblique | excess | 0.008318901814600953 / 0.09448997536576526 | 91.196 | 0.014812931021894614 / 0.092331339987777 | 0.014812931021894614 / 0.092331339987777 | 0.011781417358462679 / 0.09508563507124353 |
| oblique | center | 0.03293364124377494 / 0.192 | 82.8471 | 0.04537313989941231 / 0.192 | 0.04537313989941231 / 0.192 | 0.04344095578363659 / 0.192 |
| oblique | diameter | 0.04475150281425179 / 0.278 | 83.9023 | 0.0676785773730444 / 0.278 | 0.0676785773730444 / 0.278 | 0.0431333023244209 / 0.278 |
| oblique | change | 0.034446094929932114 / 0.177 | 80.5389 | 0.06016198701824241 / 0.177 | 0.06016198701824241 / 0.177 | 0.04658209697115297 / 0.177 |
| oblique | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| oblique | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| streak | missed | 0.021670487810698538 / 0.08891613065965563 | 75.6282 | 0.035490950419749194 / 0.07070209251196645 | 0.035490950419749194 / 0.07070209251196645 | 0.02256771945008645 / 0.08458287254334249 |
| streak | excess | 0.019854836675430466 / 0.08746360975144117 | 77.2993 | 0.04262238436004194 / 0.07640723966420064 | 0.04262238436004194 / 0.07640723966420064 | 0.0252714093208219 / 0.08674582443993084 |
| streak | center | 0.07449947340188778 / 0.192 | 61.1982 | 0.14062194632897554 / 0.192 | 0.14062194632897554 / 0.192 | 0.0950283894259831 / 0.192 |
| streak | diameter | 0.08143402138787025 / 0.278 | 70.7072 | 0.15042822388904403 / 0.278 | 0.15042822388904403 / 0.278 | 0.08338709300026721 / 0.278 |
| streak | change | 0.06127502920270433 / 0.177 | 65.3813 | 0.1508032335283155 / 0.177 | 0.1508032335283155 / 0.177 | 0.0871575932471176 / 0.177 |
| streak | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| streak | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| low_contrast | missed | 0.016273792999448783 / 0.09720360306653274 | 83.258 | 0.019235754753435252 / 0.0902733409236176 | 0.019235754753435252 / 0.0902733409236176 | 0.015816673827215515 / 0.09424704106643117 |
| low_contrast | excess | 0.00949549616683408 / 0.09178096560044098 | 89.6542 | 0.018158323845478004 / 0.0894113961972518 | 0.018158323845478004 / 0.0894113961972518 | 0.013191198666961038 / 0.09214666093822758 |
| low_contrast | center | 0.042947998725073544 / 0.192 | 77.6313 | 0.05993439005247182 / 0.192 | 0.05993439005247182 / 0.192 | 0.056161531715456126 / 0.192 |
| low_contrast | diameter | 0.056297261692866224 / 0.278 | 79.7492 | 0.08548511709331913 / 0.278 | 0.08548511709331913 / 0.278 | 0.0544466948801234 / 0.278 |
| low_contrast | change | 0.04321675424145971 / 0.177 | 75.5838 | 0.07766293853661851 / 0.177 | 0.07766293853661851 / 0.177 | 0.05748063293705282 / 0.177 |
| low_contrast | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| low_contrast | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| lateral_contact | missed | 0.021805758098110615 / 0.09966295135199534 | 78.1205 | 0.014871469213447517 / 0.0972548834088062 | 0.014871469213447517 / 0.0972548834088062 | 0.020760062455734925 / 0.09709173389685057 |
| lateral_contact | excess | 0.006421310810005845 / 0.08735539352151152 | 92.6492 | 0.009431395738992262 / 0.09290282462924199 | 0.009431395738992262 / 0.09290282462924199 | 0.009635332628936798 / 0.08819195003541207 |
| lateral_contact | center | 0.024522941550083693 / 0.192 | 87.2276 | 0.03643013428737672 / 0.192 | 0.03643013428737672 / 0.192 | 0.03211095886121393 / 0.192 |
| lateral_contact | diameter | 0.04588275640413442 / 0.278 | 83.4954 | 0.05361243228259513 / 0.278 | 0.05361243228259513 / 0.278 | 0.04455707554143764 / 0.278 |
| lateral_contact | change | 0.03145514464680327 / 0.177 | 82.2287 | 0.045041556116149385 / 0.177 | 0.045041556116149385 / 0.177 | 0.03896693894801242 / 0.177 |
| lateral_contact | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| lateral_contact | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| serial | missed | 0.011648259787088234 / 0.09910840925320774 | 88.247 | 0.3487963766781347 / 0.0951429606281903 | 0.028009955818241866 / 0.09516145047195093 | 0.010424713568154059 / 0.0968011635701663 |
| serial | excess | 0.007114488433490324 / 0.09548139217032942 | 92.5488 | 0.012071299214762132 / -0.17423710134250775 | 0.012048186910061334 / 0.08239203534540651 | 0.00999854553729213 / 0.09646022914547676 |
| serial | center | 0.028716332593836647 / 0.192 | 85.0436 | 0.04175294694420685 / 0.192 | 0.03980325809725217 / 0.192 | 0.03560205926159579 / 0.192 |
| serial | diameter | 0.044130673828176974 / 0.278 | 84.1257 | 0.059424113783683896 / 0.278 | 0.05957863759279722 / 0.278 | 0.04244576968084065 / 0.278 |
| serial | change | 0.029801124216686375 / 0.177 | 83.1632 | 0.05584241939521301 / 0.177 | 0.053627299341884344 / 0.177 | 0.038371287433663005 / 0.177 |
| serial | misses | 0.0 / 0.05 | 100.0 | 0.3333333333333333 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| serial | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| defocus | missed | 0.020458729628065157 / 0.09285220985461054 | 77.9664 | 0.021819038253885033 / 0.08512937675830884 | 0.021819038253885033 / 0.08512937675830884 | 0.020302370917102963 / 0.0893527320176186 |
| defocus | excess | 0.014934737681736844 / 0.08843301629754788 | 83.1118 | 0.02458827905211396 / 0.08734476939689198 | 0.02458827905211396 / 0.08734476939689198 | 0.019309084977976745 / 0.08855810326631763 |
| defocus | center | 0.049829178311246655 / 0.192 | 74.0473 | 0.0727301195980911 / 0.192 | 0.0727301195980911 / 0.192 | 0.06537498799227474 / 0.192 |
| defocus | diameter | 0.07159492381855026 / 0.278 | 74.2464 | 0.10783212871977749 / 0.278 | 0.10783212871977749 / 0.278 | 0.07267970084185761 / 0.278 |
| defocus | change | 0.04969651138779128 / 0.177 | 71.9229 | 0.09670609280956657 / 0.177 | 0.09670609280956657 / 0.177 | 0.06776019498784487 / 0.177 |
| defocus | misses | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| defocus | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| pooled | missed | 0.01673152369696857 / 0.0432 | 61.2696 | 0.043561838556213976 / 0.0432 | 0.01724805388857639 / 0.0432 | 0.015961976349363808 / 0.0432 |
| pooled | excess | 0.00905858638967143 / 0.0385 | 76.4712 | 0.0161186610593609 / 0.0385 | 0.01600873487749363 / 0.0385 | 0.012509592979040255 / 0.0385 |
| pooled | center | 0.03379770324488568 / 0.129 | 73.8002 | 0.05152047757078216 / 0.129 | 0.051101854237658166 / 0.129 | 0.043701890154579724 / 0.129 |
| pooled | diameter | 0.04909590089115712 / 0.183 | 73.1716 | 0.07084677761396489 / 0.183 | 0.07055433044923964 / 0.183 | 0.048481603701349754 / 0.183 |
| pooled | change | 0.035514969336881606 / 0.112 | 68.2902 | 0.06417116567810287 / 0.112 | 0.06377232336109293 / 0.112 | 0.04645369106159008 / 0.112 |
| pooled | misses | 0.003472222222222222 / 0.05 | 93.0556 | 0.027777777777777776 / 0.05 | 0.0 / 0.05 | 0.003472222222222222 / 0.05 |
| pooled | fp | 0.0 / 0.05 | 100.0 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
