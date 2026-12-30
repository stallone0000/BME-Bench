# Blind verification • repair required

The submitted oracle scores zero. Its respiratory-step center error exceeds the public adverse limit. No public threshold, seed or workload was changed after freezing. The original tests were moved unopened into the private unread directory. See b-controls/frozen.sha256. No prior round archive was present.

## Public checks and method

All nine handoff hashes matched. No identifying paper, author, host, mirror or repository strings were found on the public surface. The generic license and corporate notices remain. Docker inherits root from the authorized imaging base. The contract and task explicitly select CPU and zero GPUs. The adapted attention, reference box transform, query propagation, affinity and single-direction identity loop execute in PyTorch. The input is a physical HU phantom with a simulated encoder. There was no scoring ambiguity requiring a change.

Each family uses eight independent 18-plane scans with five targets each, one through-going vessel, random obliquity, shared motion, correlated background, Gaussian edge spread, partial volume, spurious proposals, duplicates and interior dropout. The first five families are standard. The rest stress blur, contrast, step motion, vessel confusion, lateral contact, consecutive support and streaks with missing proposals. The generator uses a correlated quadratic form whose coordinate projections are the sampled half-widths. Matching uses greedy volume IoU with the specified strict threshold and ID ordering. Sums and observation counts are pooled before division. The two area limits depend on the competing loss. No additional accuracy cutoffs apply.

The main-container verifier starts with a zero reward, uses fresh temporary inputs and passes no truth to the isolated Python inference process. It hashes the protected source, checks fixed bindings, wraps callback inputs for mutation detection and checks final support, bounds and overlap. The core checks malformed heads, assignments and corrections. A parent monitors inference peak RSS and the 480 s deadline. This detects ordinary bypasses and is not a security sandbox against malicious root code. Crash and structural failures mark all 96 cases failed. Otherwise each case inherits its regime and pooled gates.

## Harbor 0.28.0

| Agent | Reward | Pass / fail | Exceptions | Verifier s | Inference s | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 88 / 8 | 0 | 10.491677 | 7.639160 | 592088 |
| nop | 0.0 | 0 / 96 | 0 | 3.92534 | 1.705113 | 552460 |

The 600 s timeout exceeds four times the oracle duration (41.966708 s). The 3 GiB process limit and 480 s inference limit both have over 80% spare capacity. All raw results are retained in b-controls. Run native.sh for the native pair and run.sh for the three additional mandatory controls, then enhanced.sh and ablation.sh separately.

## Discrimination

| Control | Reward | Pass / fail | Finding |
|---|---:|---:|---|
| nop | 0.0 | 0 / 96 | All 480 targets missed, empty denominators |
| standalone-bypass | 0.0 | 0 / 96 | Compiled connected-component driver rejected by prefix hash |
| static | 0.0 | 0 / 96 | Unrefined anchors with association exceeded 48 live queries |
| strong | 0.0 | 0 / 96 | 11 of 12 regimes pass. Axial neighbors fail both area ceilings and miss rate. Pooled missed area fails |
| Strong with taper | 0.0 | 0 / 96 | thin, broad_psf, respiratory_step, lateral_contact, streak_dropout, pooled |

Strong uses robust Gauss–Newton fitting of a blurred oriented ellipse and local background plane, duplicate suppression, Hungarian assignment with size and affinity costs, and support-length rejection. It merges consecutive nodes and rejects the long result. The extra control closes tracks when the latest mean width drops below 84% of its maximum and 91% of the previous width after at least three observations.

## Motion counterexample

Reproduce with phantom.make(7, k) for k from 0 to 7, using seed components [735192, 7, k]. The shared sinusoidal translation gains an additional (2.9, −1.885) pixels on slabs 5 through 9. The center cap with 15% reserve is 0.1632 mm. The table shows center error sums in mm and observation counts. Individual scans have no independent accuracy threshold.

| k | Oracle sum | Common | Raw center sum | Common |
|---|---:|---:|---:|---:|
| 0 | 11.511556364839816 | 37.0 | 1.1411327107580835 | 37.0 |
| 1 | 4.027092480426317 | 29.0 | 1.0695342532361638 | 29.0 |
| 2 | 2.1372069592972456 | 37.0 | 1.328598268206353 | 37.0 |
| 3 | 1.965870658577659 | 34.0 | 1.1554759601361755 | 34.0 |
| 4 | 15.413270413995814 | 39.0 | 1.014788507790424 | 39.0 |
| 5 | 14.306345737717715 | 34.0 | 1.1517765863197724 | 34.0 |
| 6 | 6.758212895315966 | 34.0 | 1.3923612432592827 | 34.0 |
| 7 | 1.384333992175233 | 33.0 | 0.9973123048531672 | 33.0 |

In a private diagnostic run, replacing only the final smoothed center with the measured center passed 96/96, reward 1.0. This isolates the failure to finalization. Large shared displacements can receive small weights from the initial zero-shift estimate. Preserve reliable measured centers or robustly initialize common motion before downweighting. Recheck accuracy and discrimination together. The diagnostic run does not qualify as the submitted oracle.

## Observed values and ceilings

Each cell gives measured value / applicable ceiling. Headroom is 100 × (1 − value / ceiling) for the submitted oracle. Center, diameter and change are in mm. Other rows are fractions. Negative conditional ceilings mean the other area loss already precludes passing.

| Regime | Metric | Oracle | Reserve % | Strong | Strong with taper | Raw-center oracle |
|---|---|---:|---:|---:|---:|---:|
| routine | missed_area | 0.007237963164180837 / 0.09910511892757075 | 92.6967 | 0.009511856374152158 / 0.09740665425626889 | 0.07556045398963486 / 0.09794850165532422 | 0.007922748443207195 / 0.09855828715983368 |
| routine | excess_area | 0.0071186013405365785 / 0.09900962946865534 | 92.8102 | 0.009241682179663898 / 0.09719051490067829 | 0.00856437293084473 / 0.044351636808292114 | 0.007802141050207904 / 0.09846180124543424 |
| routine | center | 0.019650154912704602 / 0.112 | 82.4552 | 0.03207560350818925 / 0.112 | 0.031597366565170655 / 0.112 | 0.025063403388747015 / 0.112 |
| routine | diameter | 0.03723573481958243 / 0.278 | 86.6059 | 0.04025199715775461 / 0.278 | 0.03926356422579586 / 0.278 | 0.03723573481958241 / 0.278 |
| routine | change | 0.030349445458667117 / 0.106 | 71.3684 | 0.03904945473636954 / 0.106 | 0.03841028564934838 / 0.106 | 0.03471274594002242 / 0.106 |
| routine | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| routine | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| thin | missed_area | 0.0059722502236037615 / 0.10002140816258161 | 94.0290 | 0.006918321055518403 / 0.09877825267791125 | 0.11817228629129786 / 0.0994273799749325 | 0.00652724275494459 / 0.09957779565302469 |
| thin | excess_area | 0.005973239796773005 / 0.100022199821117 | 94.0281 | 0.00752718415261094 / 0.09926534315558529 | 0.006715775031334379 / 0.010262170966961715 | 0.006527755433719159 / 0.09957820579604433 |
| thin | center | 0.013661773141303605 / 0.112 | 87.8020 | 0.02384065240126269 / 0.112 | 0.023030687108440407 / 0.112 | 0.017936545268273332 / 0.112 |
| thin | diameter | 0.03304442310726111 / 0.278 | 88.1135 | 0.029896545847960986 / 0.278 | 0.02884316817264446 / 0.278 | 0.033044423107260995 / 0.278 |
| thin | change | 0.025416655684724516 / 0.106 | 76.0220 | 0.02854443849429411 / 0.106 | 0.02801357467383941 / 0.106 | 0.028566745440430346 / 0.106 |
| thin | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| thin | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| thick | missed_area | 0.007393268503409974 / 0.09948912587904028 | 92.5688 | 0.009460563750763071 / 0.09846491622462122 | 0.009460563750763071 / 0.09846491622462122 | 0.007812606169290878 / 0.09915479179949305 |
| thick | excess_area | 0.006638592651199649 / 0.09888538519727202 | 93.2866 | 0.00791885471922348 / 0.09723154899938954 | 0.00791885471922348 / 0.09723154899938954 | 0.007056510250633689 / 0.09854991506456731 |
| thick | center | 0.02339807620583759 / 0.112 | 79.1089 | 0.03250746545324122 / 0.112 | 0.03250746545324122 / 0.112 | 0.026207266961276565 / 0.112 |
| thick | diameter | 0.035445086222171907 / 0.278 | 87.2500 | 0.03881280930455568 / 0.278 | 0.03881280930455568 / 0.278 | 0.03544508622217185 / 0.278 |
| thick | change | 0.029920127993295194 / 0.106 | 71.7735 | 0.03868379789350073 / 0.106 | 0.03868379789350073 / 0.106 | 0.03311842649523255 / 0.106 |
| thick | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| thick | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| truncated_field_support | missed_area | 0.006535504214217668 / 0.09826859415346292 | 93.3493 | 0.008670959966698014 / 0.09616583099677911 | 0.0831864659437701 / 0.09707464308252786 | 0.00743612537804398 / 0.09754711856800317 |
| truncated_field_support | excess_area | 0.008164257308171345 / 0.09957159662862587 | 91.8006 | 0.010792711254026116 / 0.09786323202664159 | 0.009656696146840185 / 0.03825082724498392 | 0.009066101789996034 / 0.09885109969756482 |
| truncated_field_support | center | 0.018834848808025405 / 0.112 | 83.1832 | 0.03214100002226181 / 0.112 | 0.031469279097537335 / 0.112 | 0.025355369610444472 / 0.112 |
| truncated_field_support | diameter | 0.038909401101702636 / 0.278 | 86.0038 | 0.04213956202218674 / 0.278 | 0.039950018079086096 / 0.278 | 0.03890940110170246 / 0.278 |
| truncated_field_support | change | 0.031136841940929513 / 0.106 | 70.6256 | 0.03859347628784725 / 0.106 | 0.0375693240999713 / 0.106 | 0.03537063277818326 / 0.106 |
| truncated_field_support | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| truncated_field_support | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| duplicate_peaks | missed_area | 0.007158943142477449 / 0.09852376749045838 | 92.7338 | 0.008765450457927143 / 0.0961410977291955 | 0.0894364841165357 / 0.09682475519743913 | 0.00787288512394303 / 0.09795076602676799 |
| duplicate_peaks | excess_area | 0.00784529063692703 / 0.09907284548601805 | 92.0813 | 0.010823627838505632 / 0.09778763963365829 | 0.009969056003201087 / 0.03325081270677145 | 0.008561542466540015 / 0.09850169190084558 |
| duplicate_peaks | center | 0.019880901157831903 / 0.112 | 82.2492 | 0.030785348138667196 / 0.112 | 0.030514397623806637 / 0.112 | 0.02507948005692254 / 0.112 |
| duplicate_peaks | diameter | 0.03772503540715991 / 0.278 | 86.4298 | 0.04249746008825793 / 0.278 | 0.04108801480187382 / 0.278 | 0.03772503540715988 / 0.278 |
| duplicate_peaks | change | 0.029368992607163805 / 0.106 | 72.2934 | 0.03890153865896995 / 0.106 | 0.03804254384409748 / 0.106 | 0.03364094144297509 / 0.106 |
| duplicate_peaks | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| duplicate_peaks | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| broad_psf | missed_area | 0.009159849613987496 / 0.0957432328793098 | 90.4329 | 0.012442415608506395 / 0.09183177919940295 | 0.09340129101717944 / 0.09303009443511093 | 0.010186606686987015 / 0.09492197274367377 |
| broad_psf | excess_area | 0.011320958900862753 / 0.09747212030881 | 88.3854 | 0.016210276000746315 / 0.09484606751319488 | 0.014712381956111357 / 0.030078967186256456 | 0.012347534070407793 / 0.09665071465041039 |
| broad_psf | center | 0.028894014965646666 / 0.192 | 84.9510 | 0.04527699418874876 / 0.192 | 0.04491229097333426 / 0.192 | 0.037308946278696686 / 0.192 |
| broad_psf | diameter | 0.04656435507981151 / 0.278 | 83.2502 | 0.05815869573226039 / 0.278 | 0.0557222872798167 / 0.278 | 0.046564355079811375 / 0.278 |
| broad_psf | change | 0.03711742041160168 / 0.177 | 79.0297 | 0.0562367503825502 / 0.177 | 0.055360825248241416 / 0.177 | 0.044264978691026524 / 0.177 |
| broad_psf | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| broad_psf | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| low_enhancement | missed_area | 0.013304575187997549 / 0.09603020014621044 | 86.1454 | 0.01628129826329112 / 0.08934470522865058 | 0.08996815925166826 / 0.09089345568326482 | 0.015160229708968425 / 0.09454555041714144 |
| low_enhancement | excess_area | 0.010962249817236952 / 0.09415633984960196 | 88.3574 | 0.019319118464186786 / 0.09177496138936711 | 0.017383180395918976 / 0.032825472598665396 | 0.012818061978573218 / 0.09267181623282526 |
| low_enhancement | center | 0.03876774572308635 / 0.192 | 79.8085 | 0.058115948334804844 / 0.192 | 0.0586907547640489 / 0.192 | 0.05010831171286604 / 0.192 |
| low_enhancement | diameter | 0.05500212347835593 / 0.278 | 80.2151 | 0.0764219375701987 / 0.278 | 0.0735860024734308 / 0.278 | 0.05500212347835584 / 0.278 |
| low_enhancement | change | 0.044956344140733184 / 0.177 | 74.6009 | 0.07529689267109806 / 0.177 | 0.07424819200663231 / 0.177 | 0.05690290846430251 / 0.177 |
| low_enhancement | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| low_enhancement | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| respiratory_step | missed_area | 0.054542017355165714 / 0.06658390209818017 | 18.0853 | 0.021494029891946088 / 0.09469801904709212 | 0.10204749932363757 / 0.0957331362758078 | 0.017885853138117375 / 0.09625807029990048 |
| respiratory_step | excess_area | 0.04777012237727479 / 0.06116638611586743 | 21.9013 | 0.012627476191134851 / 0.08760477608644314 | 0.01133357965524025 / 0.023162000541089946 | 0.010677412125124403 / 0.0904913174895061 |
| respiratory_step | center | 0.20759526896153707 / 0.192 | -8.1225 | 0.03891922991140923 / 0.192 | 0.03807620783021501 / 0.192 | 0.033397039113932936 / 0.192 |
| respiratory_step | diameter | 0.049636378789134565 / 0.278 | 82.1452 | 0.05022228423548733 / 0.278 | 0.04757723191895994 / 0.278 | 0.04939011582033741 / 0.278 |
| respiratory_step | change | 0.14877505751596598 / 0.177 | 15.9463 | 0.04628016713135755 / 0.177 | 0.04421602123533392 / 0.177 | 0.04309701459296326 / 0.177 |
| respiratory_step | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| respiratory_step | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| vessel_bed | missed_area | 0.0105225938709153 / 0.09622855959707373 | 89.0650 | 0.01505150514462889 / 0.09280854404451824 | 0.0855816376245813 / 0.09337101953853827 | 0.01209050316045727 / 0.09497106761044996 |
| vessel_bed | excess_area | 0.01071430050365785 / 0.09638192490326777 | 88.8835 | 0.0149893199443522 / 0.09275879588429689 | 0.014286225576827164 / 0.03633468990033496 | 0.012286165486937551 / 0.09512759747163418 |
| vessel_bed | center | 0.03150956269187722 / 0.192 | 83.5888 | 0.0473992856290827 / 0.192 | 0.04676285542472358 / 0.192 | 0.04185490401103026 / 0.192 |
| vessel_bed | diameter | 0.04714321416897627 / 0.278 | 83.0420 | 0.062639099934169 / 0.278 | 0.06160665675681377 / 0.278 | 0.04714321416897641 / 0.278 |
| vessel_bed | change | 0.03699424314805887 / 0.177 | 79.0993 | 0.06069313652343279 / 0.177 | 0.05948025239984811 / 0.177 | 0.04757384404513054 / 0.177 |
| vessel_bed | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| vessel_bed | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| lateral_contact | missed_area | 0.00946502770259812 / 0.0951784784263945 | 90.0555 | 0.026867889997039963 / 0.08657232526433763 | 0.12948652175872996 / 0.08601899563239097 | 0.010707498460047914 / 0.09445870959173211 |
| lateral_contact | excess_area | 0.012026901967006889 / 0.0972279778379215 | 87.6302 | 0.022784593419577975 / 0.08330568800236804 | 0.023476255459511288 / 0.0012107825930160355 | 0.012926613010334867 / 0.09623400123196167 |
| lateral_contact | center | 0.027405427792572414 / 0.192 | 85.7263 | 0.046757766903782284 / 0.192 | 0.04738143698425942 / 0.192 | 0.04122635864277061 / 0.192 |
| lateral_contact | diameter | 0.06500346945495677 / 0.278 | 76.6175 | 0.07065863568186322 / 0.278 | 0.07122611560789405 / 0.278 | 0.0627530116938728 / 0.278 |
| lateral_contact | change | 0.04054306151383433 / 0.177 | 77.0943 | 0.06060812381258814 / 0.177 | 0.06138505387190107 / 0.177 | 0.04975778198474031 / 0.177 |
| lateral_contact | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| lateral_contact | fp | 0.0 / 0.05 | 100.0000 | 0.025 / 0.05 | 0.025 / 0.05 | 0.0 / 0.05 |
| axial_neighbors | missed_area | 0.009092583349144633 / 0.09924652802040482 | 90.8384 | 0.4034038041781487 / 0.09711354140555542 | 0.06792243444084556 / 0.09804944503862496 | 0.009701006284007593 / 0.09875799594188288 |
| axial_neighbors | excess_area | 0.0069418399744939855 / 0.0975259333206843 | 92.8821 | 0.009608073243055733 / -0.21792304334251894 | 0.008438193701718803 / 0.05046205244732356 | 0.0075525050726464055 / 0.09703919497279392 |
| axial_neighbors | center | 0.02251584331752232 / 0.192 | 88.2730 | 0.03377555896777606 / 0.192 | 0.0337155781839886 / 0.192 | 0.02759450771130385 / 0.192 |
| axial_neighbors | diameter | 0.04135296902828353 / 0.278 | 85.1248 | 0.04713391227839553 / 0.278 | 0.04440554052073395 / 0.278 | 0.04135296902828336 / 0.278 |
| axial_neighbors | change | 0.03225292433412328 / 0.177 | 81.7780 | 0.04241915723586103 / 0.177 | 0.04201777084503584 / 0.177 | 0.0367252335971877 / 0.177 |
| axial_neighbors | miss | 0.0 / 0.05 | 100.0000 | 0.4 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| axial_neighbors | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| streak_dropout | missed_area | 0.017054893288645588 / 0.09393211309519742 | 81.8434 | 0.03501221649985031 / 0.08183845824225779 | 0.11931419922049988 / 0.08243950828228981 | 0.019861927568976888 / 0.09166582057286406 |
| streak_dropout | excess_area | 0.01358485863100323 / 0.09115608536908353 | 85.0971 | 0.028701927197177773 / 0.07679022680011975 | 0.027950614647137745 / 0.009348640623600102 | 0.016417724283919934 / 0.08891045794481849 |
| streak_dropout | center | 0.0508437103113591 / 0.192 | 73.5189 | 0.11567510572697492 / 0.192 | 0.11557816352245581 / 0.192 | 0.07161110812044455 / 0.192 |
| streak_dropout | diameter | 0.06615048542459798 / 0.278 | 76.2049 | 0.12121028620065559 / 0.278 | 0.11820419491694159 / 0.278 | 0.06615048542459824 / 0.278 |
| streak_dropout | change | 0.052954399079629386 / 0.177 | 70.0823 | 0.13213177959672076 / 0.177 | 0.13278596606466633 / 0.177 | 0.07482768124457817 / 0.177 |
| streak_dropout | miss | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| streak_dropout | fp | 0.0 / 0.05 | 100.0000 | 0.0 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| pooled | missed_area | 0.013356058700302343 / 0.0432 | 69.0832 | 0.045451358315450635 / 0.0432 | 0.09259634763153547 / 0.0432 | 0.01116455962092807 / 0.0432 |
| pooled | excess_area | 0.012672701888649916 / 0.0385 | 67.0839 | 0.014592453055336052 / 0.0385 | 0.013532253529195725 / 0.0385 | 0.010435546517929672 / 0.0385 |
| pooled | center | 0.04264007423871973 / 0.129 | 66.9457 | 0.04540329051617837 / 0.129 | 0.04469846541623955 / 0.129 | 0.035363170775096174 / 0.129 |
| pooled | diameter | 0.04647069719638612 / 0.183 | 74.6062 | 0.057386320831467726 / 0.183 | 0.05529152424104151 / 0.183 | 0.04623872638463814 / 0.183 |
| pooled | change | 0.04567678816001406 / 0.112 | 59.2172 | 0.05556677918577552 / 0.112 | 0.05444683529448756 / 0.112 | 0.043466280367472306 / 0.112 |
| pooled | miss | 0.0 / 0.05 | 100.0000 | 0.03333333333333333 / 0.05 | 0.0 / 0.05 | 0.0 / 0.05 |
| pooled | fp | 0.0 / 0.05 | 100.0000 | 0.0020833333333333333 / 0.05 | 0.0020833333333333333 / 0.05 | 0.0 / 0.05 |
