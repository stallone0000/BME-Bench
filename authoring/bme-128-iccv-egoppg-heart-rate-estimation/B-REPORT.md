# Independent verification after repair

The public handoff matched all eight SHA-256 digests. No identifying paper, repository, account, host, mirror or internal path appeared in the public files. The authorized neuro-signal arm64 image inherits root. The task is offline CPU signal reconstruction. Its timing, sign, report windows, normalization, motion scan and inclusive limits are specified. Full-record processing is allowed. The contract defines valid inputs only, so malformed data checks target submissions and returned arrays.

## Independence and physical path

I moved the existing tests unread to b-controls/independent/previous-tests. The complete initial suite and hashes in initial/ predate solution inspection. After that freeze I checked the source mapping against the upstream spatial modules and attention forward path. The final suite adds stdout enforcement and calibrates only the noise scale of the renderer. Seeds, captures, formulas and public thresholds stayed fixed. The initial low-noise run left over 39% margin everywhere. In private stress pilots, 10 and 12 counts RMS at nominal 2000 counts with 14 and 16 for vibration caused 1 and 6 ceiling failures respectively. The 6.5 and 7 count pilots with 12 for vibration cleared the 15% reserve. The final suite uses 7 and 12. These are simulation choices, not measured device specifications. The final native oracle reproduced all 65 pilot means exactly.

The parent checks the sensor digest and both changed regular files, regenerates each capture, runs sensor.acquire, and integrates the submitted increments with sensor.integrate. No cached predictions enter scoring. A crossing probe recorded one call each to ChannelPool, Conv2d, SpatialAttentionGate and MultiheadAttention. Undoing the gains recovered the standardized raw differences. Feeding negative latent pulse increments through the integrator yielded Wave 1.10e-8 and exact reference rates gave zero Rate and Change. See probe.py and probe.log.

Each regime contains four 10 Hz and four 30 Hz captures. The renderer combines varying exposure, a stationary trim, spatial shading, pulsatile tissue, eye motion, blinks, localized reflections, noisy acceleration and delayed skin movement before quantization. The 12 regimes emphasize rest, low rate, sustained effort, cadence crossing, long delay, camera tilt, glare, frequent blinks, illumination flicker, quadratic coupling, changing coupling and broadband vibration. There are three submission checks, 96 capture validity checks, two zero-weight exact replays at different rates, 65 accuracy ceilings and one memory check. Early failures report only attempted checks.

The two stages use separate unprivileged processes with a binary array protocol. The verifier checks type, shape, finite values, terminal zero, nondegenerate BVP, clinical rate bounds and repeatability. A 540 s guard leaves a default zero on timeout. The memory monitor samples cgroup anonymous and shared memory every 50 ms against 3 GiB. It excludes file cache and can miss shorter peaks. The process separation does not guarantee isolation against hostile native code.

## Native Harbor 0.28.0 and controls

Both Docker jobs completed with zero exceptions. Native verification took 28.679722 s for oracle and 1.710691 s for nop. The 600 s budget gives 20.92× the oracle time. The table uses internal grader seconds.

|Run|Pass|Fail|Attempted|Reward|Seconds|Peak bytes|
|---|---:|---:|---:|---:|---:|---:|
|oracle|167|0|167|1.0|26.3660|579063808|
|nop|1|2|3|0.0|0.0012|65171456|
|bypass|102|65|167|0.0|9.6476|429506560|
|static|102|65|167|0.0|11.8590|489107456|
|strong|108|59|167|0.0|16.1576|574562304|
|archived|104|63|167|0.0|15.7678|585412608|
|sparse|165|2|167|0.0|14.4369|590540800|
|crash|3|1|4|0.0|1.3879|372662272|
|invalid|3|1|4|0.0|2.1480|380334080|

The four mandatory controls are the unchanged starter, a standalone 75 bpm synthesizer, a median optical trace with one global periodogram estimate, and a robust classical estimator. The strong estimator reconstructs intensities, divides out trim exposure, rejects unstable pixels, iterates Huber spatial pooling, fits delayed quadratic and time-varying inertial regression above the pulse band, then demodulates local Hilbert phase. The sparse variant selects a common mechanical delay by high-frequency coherence. The extra sparse control misses only Motion, in effort and pooled. Its errors are 0.031063665100088848 against 0.025 and 0.01774639979056173 against 0.01615. The archived row replays the exact round-0 winning optical and phase modules. Crash exits with code 17 and invalid returns NaNs.

## Oracle margins

Margin is 100 times one minus error divided by ceiling. The largest regime mean gives the smallest local margin for each axis. All comparisons use unrounded values.

|Axis|Pooled|Limit|Margin|Worst regime|Error|Limit|Margin|
|---|---:|---:|---:|---|---:|---:|---:|
|Wave|0.0577902047|0.08|27.762%|quadratic|0.0860372978|0.111|22.489%|
|Burst|0.0737100061|0.1|26.290%|quadratic|0.1124197460|0.146|23.000%|
|Motion|0.0125684452|0.01615|22.177%|lag|0.0212045640|0.025|15.182%|
|Rate|0.0831291923|0.114|27.080%|quadratic|0.1305045659|0.19|31.313%|
|Change|0.1176216365|0.164|28.279%|quadratic|0.1825414720|0.274|33.379%|

## Reproducible comparison

The final verifier manifest, control modules, raw JSON and rewards are in b-controls/independent. From the benchmark root, build the environment with the prescribed verify tag, then run final-run.sh with bash and run.sh sparse with bash in that directory using root-relative script paths. The native jobs are in synth/b-verify-jobs with the task ID and oracle or nop suffix. Each row below uses the same eight seeds per regime, or all 96 for pooled.

|Regime and axis|Oracle|Strong|Sparse|Archived|Ceiling|
|---|---:|---:|---:|---:|---:|
|rest/Wave|0.05070774562391481|0.25449173859885427|0.05783358628595307|0.18974633303267743|0.111|
|rest/Burst|0.0650116728528265|0.34719615683938554|0.07731895965745852|0.23585162500630455|0.146|
|rest/Motion|0.010179890736433285|0.18109383788757294|0.018377234551304116|0.14047421359631154|0.025|
|rest/Rate|0.0699089637906063|0.7635015515124884|0.08100453271052563|0.2713007358899397|0.19|
|rest/Change|0.09812413667878558|0.8712876795341671|0.11316842215759622|0.39590184273526713|0.274|
|slow/Wave|0.05020613788551136|0.09733194779226612|0.045152848254482236|0.29392525594716823|0.111|
|slow/Burst|0.06585944164885994|0.1282646567736465|0.05641686095188891|0.38666580255714644|0.146|
|slow/Motion|0.01309176632452033|0.05869808281723437|0.010695007125077049|0.22485696689369727|0.025|
|slow/Rate|0.055561001876449884|0.07337608193496858|0.05027376222767662|0.17978390093689395|0.19|
|slow/Change|0.0837424634113601|0.11445315728679495|0.0813682777174895|0.2627307023444859|0.274|
|effort/Wave|0.04583404726121049|0.21822726388291872|0.078897036664922|0.41395086564982825|0.111|
|effort/Burst|0.05523902792682135|0.2951986542112071|0.10709133386748425|0.5558196248984163|0.146|
|effort/Motion|0.004139288201569769|0.12336556771862217|0.031063665100088848|0.31376137935912146|0.025|
|effort/Rate|0.07262308101673443|0.2503621720209757|0.09249531696841767|1.921572891257123|0.19|
|effort/Change|0.10783995797810714|0.348120838388241|0.133362554916885|1.9478885729454323|0.274|
|crossing/Wave|0.05000854992646107|0.15854582150381924|0.051326724828384254|0.45285535154642786|0.111|
|crossing/Burst|0.06276686155404795|0.2301488367870369|0.061466207435024636|0.6128931886428953|0.146|
|crossing/Motion|0.01021267894404113|0.10067566932104702|0.01406977723348668|0.3457255250812757|0.025|
|crossing/Rate|0.07034762240707278|0.23110667114601893|0.06691972506653818|0.8977730856735474|0.19|
|crossing/Change|0.09304996430994898|0.3494069517853806|0.09058462328382608|1.2757395501737128|0.274|
|lag/Wave|0.06463093875063147|0.23307410013742821|0.05914307885719494|0.49887989212280537|0.111|
|lag/Burst|0.08497056370825468|0.3034399081611845|0.07561153082545544|0.6607981269895983|0.146|
|lag/Motion|0.021204564046917562|0.14533457419404502|0.021674100292594946|0.36994159840551677|0.025|
|lag/Rate|0.10444366062813772|0.4188804786279548|0.08395915077253649|1.269466498365802|0.19|
|lag/Change|0.15055886925333165|0.6274863640511077|0.12666400663135005|1.6486688165752905|0.274|
|tilt/Wave|0.05501973864383705|0.19178015073881544|0.05902241255034737|0.3207432867258141|0.111|
|tilt/Burst|0.06981550502429208|0.27211887126453815|0.07449587150478318|0.41860483435443013|0.146|
|tilt/Motion|0.013844011402173478|0.1105959880512796|0.02238609275080572|0.2504730946295923|0.025|
|tilt/Rate|0.07645074181156308|0.2752458604544733|0.0815390088311258|0.46572686932778423|0.19|
|tilt/Change|0.10661468591138987|0.36069972596872396|0.1154033024815752|0.6152915849691347|0.274|
|glare/Wave|0.055397647624731684|0.12122804569275196|0.05142370503310263|0.3526908906037835|0.111|
|glare/Burst|0.07030771990470139|0.16567096936943412|0.0640912377461691|0.46095764206793927|0.146|
|glare/Motion|0.014745702478086101|0.07157583328887727|0.013870917751973718|0.26461448387380515|0.025|
|glare/Rate|0.08245862434539455|0.1691520950716773|0.06392869916366911|0.5503624336701093|0.19|
|glare/Change|0.11663966080170841|0.24151346894843648|0.09235013958995796|0.7595466851475756|0.274|
|blink/Wave|0.05423750853583139|0.17706482056114817|0.04919932735149755|0.3911601177873872|0.111|
|blink/Burst|0.06962408675468623|0.24762281574731218|0.060145071705463495|0.5082681028464461|0.146|
|blink/Motion|0.01028867680091682|0.1035287428944705|0.013101014318688133|0.30373200551048873|0.025|
|blink/Rate|0.08103494784448957|0.24371136695512424|0.06459654525387129|0.6367762885370238|0.19|
|blink/Change|0.10904499302677984|0.35287974982328874|0.08540527459114969|0.8326985672007885|0.274|
|illumination/Wave|0.052147945379695866|0.17002695835691695|0.05031985382161004|0.3330019572942185|0.111|
|illumination/Burst|0.06592612280931057|0.2337009064547617|0.06327063745973163|0.4230687479392499|0.146|
|illumination/Motion|0.009845714098571925|0.10797936043447624|0.013021629906848017|0.25939775494609774|0.025|
|illumination/Rate|0.07512054113683189|0.23350369081662756|0.06285723540787656|0.5301736205961957|0.19|
|illumination/Change|0.10165401703089619|0.3268742428687622|0.08543656794696845|0.7555832125198265|0.274|
|quadratic/Wave|0.08603729783908162|0.20141047842827448|0.06293157417588989|0.4205720335152276|0.111|
|quadratic/Burst|0.11241974596168207|0.2804429860214047|0.08148174933545284|0.5321189157858008|0.146|
|quadratic/Motion|0.01652506987413898|0.10490427607262741|0.018321569187988683|0.31548323804974665|0.025|
|quadratic/Rate|0.1305045659274138|0.2832248929829462|0.07923614081355294|0.6383773934952177|0.19|
|quadratic/Change|0.18254147197083564|0.42304695353795146|0.110684215300485|0.9141817179929184|0.274|
|drift/Wave|0.05318271127571667|0.24694445926973763|0.09593115681351587|0.5462230981270625|0.111|
|drift/Burst|0.06731413457342143|0.3445504521296348|0.12863562560691105|0.7173386868208774|0.146|
|drift/Motion|0.011661720722008747|0.12626921311432412|0.020060410493150417|0.3990614067304683|0.025|
|drift/Rate|0.07281257465456141|0.294361955099522|0.11281993086278866|2.5381116354873554|0.19|
|drift/Change|0.09883743620682578|0.42075746482557996|0.15735369840661442|2.8130070974792676|0.274|
|vibration/Wave|0.07607218772906364|0.16131859497608167|0.08140291791593098|0.683111643332363|0.111|
|vibration/Burst|0.09526519032246994|0.21275397113806446|0.09536275750944381|0.8801252204754657|0.146|
|vibration/Motion|0.015082258315456858|0.06518254062203445|0.016315378774734438|0.49064751843741616|0.025|
|vibration/Rate|0.10628398161099784|0.2036649432910857|0.10590281121040561|5.008975722442574|0.19|
|vibration/Change|0.16281198164644448|0.2963792610947024|0.1584898369268179|4.160893734432572|0.274|
|pooled/Wave|0.057790204706307254|0.18595369832825107|0.061882018546069235|0.4080717271403969|0.08|
|pooled/Burst|0.07371000608678116|0.25509243207480087|0.0787823203004389|0.5327092098653808|0.1|
|pooled/Motion|0.012568445162069583|0.10826697386805094|0.01774639979056173|0.30651409879279484|0.01615|
|pooled/Rate|0.08312919225418776|0.2866743133261552|0.0787944049407487|1.2423667563066305|0.114|
|pooled/Change|0.11762163651886781|0.39440882150942796|0.1125225766625596|1.3651776737096892|0.164|
