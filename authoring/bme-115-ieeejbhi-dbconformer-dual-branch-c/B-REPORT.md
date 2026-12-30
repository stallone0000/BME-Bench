# Round 4 independent verification

**Needs Role A repair.** Both native rewards and discrimination meet the specification. Eight of 52 fidelity comparisons miss the 15% clearance requirement. The largest shortfall is combined erased error at 5.1142% clearance. With the current ceiling of 0.075 the oracle must reach 0.06375 or lower. The observed error was 0.07116437656822337. The archived winner scored 0.11240170512275814.

Keep the frozen workloads for regression. Improve reconstruction through complete and partial gaps or revise the public limits and the corresponding grader constants together. For a ceiling change apply the largest flagged minimum in each shared category and axis. In particular the ordinary erased ceiling covers both blackout and dense. The final table identifies every affected comparison. Recheck independent draws and the archived solver after repair.

## Independence and system checks

All ten public digests matched. No prohibited attribution, host, user, internal path or mirror was found in the visible files. The notice links to the anonymous license. The neuro-signal arm64 image inherits root. The CPU task uses a calibrated dual-branch EEG monitor and online covariance alignment. No contract ambiguity blocked implementation. The old tests were moved unread to blind-backup.yOwSjj. The new tests were hashed in b-independent.sha256 before inspecting the solution or private controls. No seeds, workloads or thresholds were changed after freeze. Post-freeze AST comparison matched nine model classes and EA_online to checkout 02cf63206087045c5cd0e8fa882831102e6fd01b.

The 70 mandatory cases comprise five source checks, twelve six-window integration and decision checks, 48 session limits, four pooled limits and one resource check. An unavailable comparison fails closed. Scores weight every window equally within each applicable RMS. A separate process generates clean signals and replays the frozen graph. Each fresh subject worker receives only one packet before committing its response. The verifier checks EA calls and chronological references, spectral and spatial support, gain knots and carry, whitening, model state and types, six traced inputs and outputs, and exported tensors. The clean margin reached the confident threshold in 55 windows. RSS sampling every 50 ms includes the launcher, supervisor, judge and worker group and can miss shorter spikes. The 600 s timeout exceeds four times native oracle verification (143.443188 s). The internal limit is 540 s. No additional syscall restrictions were imposed.

Subjects in seed order cover bridging, settling transients, eight-sample outages, large delay, bank loss, rebound, gain dispersion, dense bridging with transients, eye pickup, muscle pickup, both witnesses and combined stress. The independent array audit found 72 windows, RMS 3.8617–4.1395 µV, missing fractions 0.18003–0.21914 and true gain 0.79239–1.54255. The generator uses one spatial span per subject, a second reset at window 2, 3 or 4 and continuous analog memory between resets.

## Reproduction and interpretation

From the repository root run the following commands. The native script replaces the two named Harbor job directories. Native trial records are under synth/b-verify-jobs with the task ID followed by -oracle or -nop. Manual logs are under each control's logs directory.

```bash
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=authoring/$id/b-controls/independent
sha256sum -c authoring/$id/b-independent.sha256
bash "$b/native.sh"
bash "$b/run.sh" nop standalone-bypass static strong weighted malformed
docker rmi -f bmebench-b-$id:verify || true
python3 "$b/report.py"
```

For the smallest clearance use session(11), seed 718321, all six packets in order, with resets at 0 and 4. Restrict each squared error ratio to that packet's unavailable entries before averaging and taking the square root. Pooled comparisons require all seeds 718310 through 718321.

The private controls reuse the archived Role B implementations. Nop fails source checks. The standalone model fails Backbone validation. Static witness regression with spectral projection and unit gain fails every fidelity comparison. Strong uses three stages of robust joint nonlinear fitting. Weighted is the stronger four-stage noise-weighted L-BFGS-B solver with spectral regularization, analog detector gradients and chronological carry. It is the byte-identical round 3 winning submission. It passes integration but fails 16 limits across seven subjects and the pooled score. The malformed control injects NaN gains and is rejected at the output boundary. The continuous failure count below includes only computed scores.

## Native Harbor 0.28.0 on Docker

| Agent | Reward | Pass | Fail | Exceptions | Verifier seconds | Peak sampled RSS bytes |
|---|---|---|---|---|---|---|
 | oracle | 1.0 | 70 | 0 | 0 | 35.860797 | 1823551488 | 
 | nop | 0.0 | 4 | 66 | 0 | 3.392497 | 530112512 | 

## Private controls

| Control | Reward | Pass | Fail | Seconds | Failed continuous comparisons |
|---|---|---|---|---|---|
 | nop | 0.0 | 4 | 66 | 1.9355 | 0 | 
 | standalone-bypass | 0.0 | 6 | 64 | 12.9701 | 0 | 
 | static | 0.0 | 18 | 52 | 15.3057 | 52 | 
 | strong | 0.0 | 18 | 52 | 51.7759 | 52 | 
 | weighted | 0.0 | 54 | 16 | 74.2652 | 16 | 
 | malformed | 0.0 | 6 | 64 | 22.7772 | 0 | 

## All continuous comparisons

Headroom uses 100 × (1 − oracle / ceiling). The last column flags each shortfall with the minimum ceiling required for 15% clearance, rounded upward to 12 decimal places. Scores use round-trip precision.

| Session | Axis | Oracle | Weighted round 3 winner | Ceiling | Headroom % | Minimum if short |
|---|---|---|---|---|---|---|
 | bridge | Field | 0.019551965375189415 | 0.026984655265153853 | 0.0278 | 29.6692 |  | 
 | bridge | Erased | 0.03047084635586124 | 0.04558999479632822 | 0.045 | 32.287 |  | 
 | bridge | Gain | 0.0055040562228794755 | 0.006094192853765232 | 0.0083 | 33.6861 |  | 
 | bridge | Weights | 8.39860040048169e-06 | 1.0447898977509374e-05 | 1.54e-05 | 45.4636 |  | 
 | settling | Field | 0.01895300286049542 | 0.045341832214407386 | 0.0278 | 31.8237 |  | 
 | settling | Erased | 0.03264408802613303 | 0.08217410703844504 | 0.045 | 27.4576 |  | 
 | settling | Gain | 0.004173232690054337 | 0.004304440586230927 | 0.0083 | 49.7201 |  | 
 | settling | Weights | 7.752933037510392e-06 | 1.4994046157095631e-05 | 1.54e-05 | 49.6563 |  | 
 | blackout | Field | 0.022650181139333717 | 0.029002188115026997 | 0.0278 | 18.5245 |  | 
 | blackout | Erased | 0.04174084768763951 | 0.055152225637235354 | 0.045 | 7.2426 | 0.049106879633 | 
 | blackout | Gain | 0.005882791149203646 | 0.0062497167517112096 | 0.0083 | 29.123 |  | 
 | blackout | Weights | 1.0496334968367269e-05 | 1.157181000106146e-05 | 1.54e-05 | 31.842 |  | 
 | delay | Field | 0.01843332033396191 | 0.020672279127230832 | 0.0278 | 33.6931 |  | 
 | delay | Erased | 0.030543446877460755 | 0.03444988132657876 | 0.045 | 32.1257 |  | 
 | delay | Gain | 0.00570249883282361 | 0.005677635162818914 | 0.0083 | 31.2952 |  | 
 | delay | Weights | 8.521101343097148e-06 | 9.733684817964802e-06 | 1.54e-05 | 44.6682 |  | 
 | banks | Field | 0.020705510318337002 | 0.03391357283280785 | 0.037 | 44.0392 |  | 
 | banks | Erased | 0.036024972795731296 | 0.05701787136825533 | 0.071 | 49.2606 |  | 
 | banks | Gain | 0.0044542470848606755 | 0.00580288823436446 | 0.009 | 50.5084 |  | 
 | banks | Weights | 6.8316452931131795e-06 | 1.0200258702693916e-05 | 1.88e-05 | 63.6615 |  | 
 | rebound | Field | 0.01858209828692589 | 0.02558896171034964 | 0.0278 | 33.1579 |  | 
 | rebound | Erased | 0.031245164160636316 | 0.04622851257262167 | 0.045 | 30.5663 |  | 
 | rebound | Gain | 0.005343465106840962 | 0.006326586828117911 | 0.0083 | 35.6209 |  | 
 | rebound | Weights | 8.632738156959264e-06 | 1.0781528045122838e-05 | 1.54e-05 | 43.9433 |  | 
 | dispersion | Field | 0.018522878875286402 | 0.020780187432681983 | 0.0278 | 33.3709 |  | 
 | dispersion | Erased | 0.030807511983576473 | 0.033638632160891684 | 0.045 | 31.5389 |  | 
 | dispersion | Gain | 0.003910829373558438 | 0.0038413977679119795 | 0.0083 | 52.8816 |  | 
 | dispersion | Weights | 8.614924977518522e-06 | 9.318964898518977e-06 | 1.54e-05 | 44.0589 |  | 
 | dense | Field | 0.0240503377396736 | 0.0411263633324905 | 0.0278 | 13.488 | 0.028294514988 | 
 | dense | Erased | 0.040943975723705894 | 0.06623158618672835 | 0.045 | 9.0134 | 0.048169383205 | 
 | dense | Gain | 0.003666994000234912 | 0.00396899689045523 | 0.0083 | 55.8193 |  | 
 | dense | Weights | 1.0239523845107543e-05 | 1.2429497258091546e-05 | 1.54e-05 | 33.5096 |  | 
 | eye | Field | 0.018284925683015367 | 0.021632999133636425 | 0.0255 | 28.2944 |  | 
 | eye | Erased | 0.030026444695563276 | 0.034907172305542106 | 0.045 | 33.2746 |  | 
 | eye | Gain | 0.006144134578300106 | 0.00563705522472139 | 0.0087 | 29.3778 |  | 
 | eye | Weights | 8.38375526403775e-06 | 8.945010221619752e-06 | 1.4e-05 | 40.116 |  | 
 | muscle | Field | 0.01988579259961316 | 0.0326559393827257 | 0.0255 | 22.0165 |  | 
 | muscle | Erased | 0.03259706499260973 | 0.054446278981072 | 0.045 | 27.5621 |  | 
 | muscle | Gain | 0.006135905855629309 | 0.00626724981151856 | 0.0087 | 29.4723 |  | 
 | muscle | Weights | 7.812019914950993e-06 | 1.2263579702364776e-05 | 1.4e-05 | 44.1999 |  | 
 | coupled | Field | 0.018162968858719458 | 0.02337477261449004 | 0.0255 | 28.7727 |  | 
 | coupled | Erased | 0.02927981498208369 | 0.037541510942801136 | 0.045 | 34.9337 |  | 
 | coupled | Gain | 0.006102819741272969 | 0.006495962442687357 | 0.0087 | 29.8526 |  | 
 | coupled | Weights | 7.504268596967461e-06 | 8.38139065250662e-06 | 1.4e-05 | 46.3981 |  | 
 | combined | Field | 0.038420988388208135 | 0.064129584489628 | 0.042 | 8.5215 | 0.04520116281 | 
 | combined | Erased | 0.07116437656822337 | 0.11240170512275814 | 0.075 | 5.1142 | 0.083722795963 | 
 | combined | Gain | 0.005725920745275593 | 0.007452288312688659 | 0.0087 | 34.1848 |  | 
 | combined | Weights | 1.5830824758641962e-05 | 2.1634901480287628e-05 | 1.78e-05 | 11.0628 | 1.86245e-05 | 
 | pooled | Field | 0.022033480270919774 | 0.03436813370524741 | 0.02582 | 14.6651 | 0.025921741496 | 
 | pooled | Erased | 0.03813868601291042 | 0.05929608176584841 | 0.04302 | 11.3466 | 0.044869042369 | 
 | pooled | Gain | 0.005302522245925207 | 0.0057732091210085405 | 0.00666 | 20.3825 |  | 
 | pooled | Weights | 9.362741180124824e-06 | 1.2223538835012482e-05 | 1.195e-05 | 21.6507 |  | 
