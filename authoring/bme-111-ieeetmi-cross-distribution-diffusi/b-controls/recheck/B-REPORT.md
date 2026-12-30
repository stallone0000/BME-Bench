# Role B independent verification, Round 1

**Needs Role A repair.** The frozen oracle fails on in-domain, registered paired sections. Keep the public score fixed during reproduction. The section error alone prevents acceptance.

## Blind design and scope

All 13 public digests matched. The public text, sources and flat float32 weights showed no attribution, local identity, URL or internal path leaks. The authorized arm64 imaging base inherits root. The task explicitly specifies CPU and zero GPUs. The real fan geometry, FlowNet weights, guidance and ICPlan sampler execute in the controller or its adapter. The older tests and controls were moved aside unopened. The independent workload and checker were frozen before reading the solution. A subsequent shell cleanup change restored readability of the Harbor log directory. Final hashes are in `b-controls/freeze.sha256`.

The verifier rebuilds clean inputs, checks immutable digests and runs only the two submissions with the supplied worker and geometry under UID 65534. Each stage sends a fresh image, checks bounds and locks, probes both full unmasked operators and executes the frozen prior. No future epoch is sent before commitment. Truth and estimate carry independent reservoirs, including through locked pulses. The score uses signed differences, concatenated drift grids, both bias estimates and their change, and complete noiseless readouts. A process RSS monitor samples about every 100 ms. A 585 s timeout and prewritten failing result cover hangs. No additional clinical or speed score applies.

Four equal-weight acquisition groups cross three anatomy variants each. The groups alternate extreme fluence and spectrum, mix immediate and long persistence, lose whole views plus bins, or combine clipped drift with saturated channel bias. The variants cover bilateral enhancement, single-section enhancement and washout with 48 or 56 pixels, 40 baseline views and 32 to 36 follow-up views. Each scan includes impulses and Gaussian noise. Construction checks the two ordinary-sample minima and the 700 inverse-bin bound. Every exam has weight 1/12 in each pooled error and its own hard ceiling. There are 96 stage checks, 192 operator checks, 60 examination errors, five pooled checks and three integrity, exit and resource checks.

## Control matrix

| Run | Pass | Fail | Total | Reward | Peak RSS bytes |
|---|---:|---:|---:|---:|---:|
| nop | 99 | 257 | 356 | 0.0 | 971436032 |
| standalone-bypass | 99 | 257 | 356 | 0.0 | 961097728 |
| static | 291 | 65 | 356 | 0.0 | 969760768 |
| strong | 293 | 63 | 356 | 0.0 | 1032540160 |
| r0_winner | 291 | 65 | 356 | 0.0 | 1031761920 |
| malformed | 1 | 2 | 3 | 0.0 | 824332288 |
| Harbor oracle | 339 | 17 | 356 | 0.0 | 1001832448 |
| Harbor nop | 99 | 257 | 356 | 0.0 | 978935808 |

The standalone control emits a fixed mask and zero probes. The static control runs normalized iterative reconstruction with encoder drift, omitting spectral and reservoir coupling. The strong control uses bounded joint L-BFGS-B, causal convolution and its transpose, robust residuals, spatial and through-plane TV, temporal and flat-field coupling and prior correction. The archived Round 0 winning modules were copied unchanged from `a-controls/r0_winner`. The extra malformed control sends NaN guidance and ends early. Its counts include only attempted checks.

Independent scalar pulse replay agreed within 3.56e-14. The strong solver passed 288 directional derivative checks across both epochs and all stages with maximum scaled discrepancy 1.04e-6 or less.

## Native Harbor 0.28.0

| Agent | Verifier seconds | Harbor errors | 600 s / time |
|---|---:|---:|---:|
| oracle | 109.684750 | 0 | 5.470 |
| nop | 12.563610 | 0 | 47.757 |

## Error comparison

Headroom is 100 × (ceiling − oracle) / ceiling. The worst row for each metric takes the largest individual value separately for each solver.

| Error | Oracle | Strong | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|
| mean attenuation | 0.001760721281661018 | 0.005900835313452867 | 0.0017 | -3.572% |
| worst attenuation | 0.0018829508248270484 | 0.010445668674483537 | 0.0018 | -4.608% |
| mean temporal | 0.0007447431374981049 | 0.0016396531223396777 | 0.0009 | 17.251% |
| worst temporal | 0.0008563863741508277 | 0.0032581467198976467 | 0.001092 | 21.576% |
| mean section | 0.0015183136249411423 | 0.00646270104196639 | 0.000855 | -77.581% |
| worst section | 0.0015873266900633882 | 0.010533405703671497 | 0.000934 | -69.949% |
| mean calibration | 0.0014280324255850595 | 0.01642890706745831 | 0.00174 | 17.929% |
| worst calibration | 0.001841206847555271 | 0.03714742050778858 | 0.002023 | 8.986% |
| mean projection | 0.009708599261166417 | 0.015123570378549249 | 0.01065 | 8.839% |
| worst projection | 0.011792900985148045 | 0.020104067761822816 | 0.0119 | 0.900% |

## Counterexample and full breakdown

From the benchmark root run `sha256sum -c authoring/bme-111-ieeetmi-cross-distribution-diffusi/b-controls/freeze.sha256`. Reproduce with the native commands in `b-controls/native.sh` after saving any existing jobs with the same names. For manual replay build the environment with tag `bmebench-b-bme-111-ieeetmi-cross-distribution-diffusi:verify`, then invoke `b-controls/run.sh strong` via its repository-relative path. The first case uses `scans.examination(0,0)`, seed 603710, N 48, B 79, V 40 then 35, spread 0.19. Its adjacent sections differ in outer contour, internal boundary and attenuation. Inspect the final prior residual separately in each slice before differencing. Validate the repair across all groups and preserve discrimination against the strong control. Aim for oracle values at most 85% of each ceiling.

| Exam and error | Oracle | Strong | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|
| spectrum/0/attenuation | 0.0018408824495511407 | 0.004909286372280264 | 0.0018 | -2.271% |
| spectrum/0/temporal | 0.0008107866116574218 | 0.0011971823470605036 | 0.001092 | 25.752% |
| spectrum/0/section | 0.0015406831874959944 | 0.005897970268451186 | 0.000934 | -64.955% |
| spectrum/0/calibration | 0.0011501580678925042 | 0.0073289247940659785 | 0.002023 | 43.146% |
| spectrum/0/projection | 0.010531070449856322 | 0.014904739094390867 | 0.0119 | 11.504% |
| spectrum/1/attenuation | 0.0017816041175292164 | 0.005163610172218364 | 0.0018 | 1.022% |
| spectrum/1/temporal | 0.0007563650251697266 | 0.001203434336990922 | 0.001092 | 30.736% |
| spectrum/1/section | 0.0014930431154559917 | 0.006363979265337263 | 0.000934 | -59.855% |
| spectrum/1/calibration | 0.0011641414269538963 | 0.009864573892943516 | 0.002023 | 42.455% |
| spectrum/1/projection | 0.009285068421997266 | 0.013685882553158389 | 0.0119 | 21.974% |
| spectrum/2/attenuation | 0.0017013771355588309 | 0.0031111826464131124 | 0.0018 | 5.479% |
| spectrum/2/temporal | 0.000694027179010166 | 0.0009361607293075945 | 0.001092 | 36.444% |
| spectrum/2/section | 0.0014451296468223063 | 0.003518769207621666 | 0.000934 | -54.725% |
| spectrum/2/calibration | 0.0010413468865468583 | 0.005433417312361551 | 0.002023 | 48.525% |
| spectrum/2/projection | 0.011792900985148045 | 0.01419582116966399 | 0.0119 | 0.900% |
| persistence/0/attenuation | 0.0018829508248270484 | 0.010445668674483537 | 0.0018 | -4.608% |
| persistence/0/temporal | 0.0008563863741508277 | 0.0032581467198976467 | 0.001092 | 21.576% |
| persistence/0/section | 0.0015757361639202288 | 0.010108815138758723 | 0.000934 | -68.708% |
| persistence/0/calibration | 0.001841206847555271 | 0.03714742050778858 | 0.002023 | 8.986% |
| persistence/0/projection | 0.008494442829041392 | 0.020104067761822816 | 0.0119 | 28.618% |
| persistence/1/attenuation | 0.0017612795988347168 | 0.010258207152511103 | 0.0018 | 2.151% |
| persistence/1/temporal | 0.0007652638165475038 | 0.0023286767316841174 | 0.001092 | 29.921% |
| persistence/1/section | 0.0015462660407432308 | 0.010533405703671497 | 0.000934 | -65.553% |
| persistence/1/calibration | 0.0015178088871687897 | 0.029196296248212683 | 0.002023 | 24.972% |
| persistence/1/projection | 0.007539346918886363 | 0.01726618210959082 | 0.0119 | 36.644% |
| persistence/2/attenuation | 0.0016455275711470113 | 0.006000563541129894 | 0.0018 | 8.582% |
| persistence/2/temporal | 0.0006899311725249403 | 0.0016286807869945574 | 0.001092 | 36.819% |
| persistence/2/section | 0.0014348198578136373 | 0.007375998926512864 | 0.000934 | -53.621% |
| persistence/2/calibration | 0.0016054367408480765 | 0.019775048126285735 | 0.002023 | 20.641% |
| persistence/2/projection | 0.009259964872622891 | 0.014829889827339213 | 0.0119 | 22.185% |
| dropout/0/attenuation | 0.0018441566968258566 | 0.007265314146758893 | 0.0018 | -2.453% |
| dropout/0/temporal | 0.0008138005153323092 | 0.0021167492065120082 | 0.001092 | 25.476% |
| dropout/0/section | 0.0015276299468826584 | 0.0076687825690354245 | 0.000934 | -63.558% |
| dropout/0/calibration | 0.0017164008410440103 | 0.023211130750193494 | 0.002023 | 15.156% |
| dropout/0/projection | 0.009794171565075336 | 0.018205861377269966 | 0.0119 | 17.696% |
| dropout/1/attenuation | 0.0017335649205925108 | 0.006517681823238789 | 0.0018 | 3.691% |
| dropout/1/temporal | 0.0007289990593227603 | 0.0018913980716558927 | 0.001092 | 33.242% |
| dropout/1/section | 0.0015873266900633882 | 0.007207690201313319 | 0.000934 | -69.949% |
| dropout/1/calibration | 0.0016902804518458508 | 0.021122285328310335 | 0.002023 | 16.447% |
| dropout/1/projection | 0.00888543544957991 | 0.014756067929695181 | 0.0119 | 25.332% |
| dropout/2/attenuation | 0.0016614865248752693 | 0.00404274333210852 | 0.0018 | 7.695% |
| dropout/2/temporal | 0.0006123937768780343 | 0.0013196157038793794 | 0.001092 | 43.920% |
| dropout/2/section | 0.0014172044242855297 | 0.004443157485122196 | 0.000934 | -51.735% |
| dropout/2/calibration | 0.0013087635717197684 | 0.015268515048696632 | 0.002023 | 35.306% |
| dropout/2/projection | 0.01106810279213718 | 0.01386861038106147 | 0.0119 | 6.991% |
| drift/0/attenuation | 0.001765583798073838 | 0.004525413840702275 | 0.0018 | 1.912% |
| drift/0/temporal | 0.000794407228850056 | 0.0013328602114310157 | 0.001092 | 27.252% |
| drift/0/section | 0.001531095507744472 | 0.004719229748110838 | 0.000934 | -63.929% |
| drift/0/calibration | 0.001295612508677987 | 0.011632265017485464 | 0.002023 | 35.956% |
| drift/0/projection | 0.009825322962462862 | 0.01379570553370362 | 0.0119 | 17.434% |
| drift/1/attenuation | 0.0017929281829315246 | 0.00518510311830814 | 0.0018 | 0.393% |
| drift/1/temporal | 0.0007466316401904241 | 0.0014411595110612235 | 0.001092 | 31.627% |
| drift/1/section | 0.0015788187464606314 | 0.005914780565847834 | 0.000934 | -69.038% |
| drift/1/calibration | 0.0014831573251793025 | 0.009382687409673775 | 0.002023 | 26.685% |
| drift/1/projection | 0.00844146931770446 | 0.012547812232685593 | 0.0119 | 29.063% |
| drift/2/attenuation | 0.001717313559185254 | 0.0033852489412815054 | 0.0018 | 4.594% |
| drift/2/temporal | 0.00066792525034309 | 0.0010217731116012748 | 0.001092 | 38.835% |
| drift/2/section | 0.001542010171605637 | 0.003799833423813881 | 0.000934 | -65.097% |
| drift/2/calibration | 0.0013220755515883972 | 0.007784320373481945 | 0.002023 | 34.648% |
| drift/2/projection | 0.011585894569484959 | 0.013322204572209066 | 0.0119 | 2.640% |
