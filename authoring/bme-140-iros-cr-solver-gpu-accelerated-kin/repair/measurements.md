|Run|Pass|Reward|Seconds|Peak MiB|SHA-256 of results.json|
|---|---:|---:|---:|---:|---|
|regression|13/13|1.0|8.075|100.93|1d62aed1cf9e91c32b385688dd9094fe77d777fa10acdde5c9841ff6cfa68f2f|
|release1|19/19|1.0|9.520|110.37|773b6b271ca4df36537a8efcb2ab2efb09f3ea3bb5aa5ee8f40330e101c8851b|
|release2|19/19|1.0|10.009|110.23|773b6b271ca4df36537a8efcb2ab2efb09f3ea3bb5aa5ee8f40330e101c8851b|
|unseen1|19/19|1.0|10.675|110.72|7fb758e86d15ad453afba2c2338f7fda93e80de2f3cdd22f04bdf4f91c885c18|
|unseen2|19/19|1.0|10.268|111.50|7fb758e86d15ad453afba2c2338f7fda93e80de2f3cdd22f04bdf4f91c885c18|
|blind1|19/19|1.0|11.638|110.20|f07119ea08de66483ac313de02cd8f2540275ac5fc364a969b57d5db06613b3c|
|blind2|19/19|1.0|10.072|109.45|f07119ea08de66483ac313de02cd8f2540275ac5fc364a969b57d5db06613b3c|
|retry|19/19|1.0|10.940|109.22|c055d6f87591eb09165d12e17f70ffd229afd40d0db7f2896b399093d077345e|
|oracle-uncapped|19/19|1.0|10.981|108.79|faf122fdb583653b90428bc53006bc6759ccbe9c51eed9e22580bee2e8be4c97|

## Oracle margins

These are threshold-relative percentages computed before rounding. Use 100 × (limit − value) / limit for ceilings and reverse the subtraction for clearance floors. Each scan row takes the worst of eighteen values. The pooled scores use all scalar samples. The mechanical units are rad, mm, degrees and seconds as in the contract. P and R use fourth powers. V, A and J use second powers.

|Axis|Limit|release1|Margin|unseen1|Margin|blind1|Margin|retry|Margin|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| peak command | ≤ 1.78|1.403857|21.13%|1.387623|22.04%|1.381766|22.37%|1.416297|20.43%|
| peak realized | ≤ 1.78|1.415143|20.50%|1.391708|21.81%|1.388247|22.01%|1.430143|19.65%|
| peak speed | ≤ 3.83|3.028377|20.93%|2.911555|23.98%|3.024759|21.02%|3.140722|18.00%|
| peak accel | ≤ 13.95|11.152580|20.05%|10.936447|21.60%|11.155863|20.03%|10.956099|21.46%|
| peak position | ≤ 1.96|1.567421|20.03%|1.520214|22.44%|1.576825|19.55%|1.492974|23.83%|
| peak rotation | ≤ 1.59|1.262208|20.62%|1.263652|20.53%|1.254978|21.07%|1.256880|20.95%|
| peak obstacle | ≥ 0.54|0.657480|21.76%|0.658096|21.87%|0.658182|21.89%|0.655780|21.44%|
| peak selfgap | ≥ 3.8|4.558125|19.95%|4.560959|20.03%|4.561198|20.03%|4.554642|19.86%|
| scan P | ≤ 1.12|0.889709|20.56%|0.871478|22.19%|0.891394|20.41%|0.855023|23.66%|
| scan R | ≤ 0.88|0.700331|20.42%|0.685744|22.07%|0.687422|21.88%|0.682076|22.49%|
| scan V | ≤ 1.42|1.133627|20.17%|1.126525|20.67%|1.093077|23.02%|1.108133|21.96%|
| scan A | ≤ 4.84|3.873757|19.96%|3.891488|19.60%|3.731502|22.90%|3.826944|20.93%|
| scan J | ≤ 25.3|20.186268|20.21%|20.322131|19.68%|19.441005|23.16%|20.065631|20.69%|
| pooled P | ≤ 0.795|0.632281|20.47%|0.629534|20.81%|0.628366|20.96%|0.621443|21.83%|
| pooled R | ≤ 0.67|0.535005|20.15%|0.532289|20.55%|0.527757|21.23%|0.527541|21.26%|
| pooled V | ≤ 1.13|0.909434|19.52%|0.917143|18.84%|0.903016|20.09%|0.900909|20.27%|
| pooled A | ≤ 2.95|2.356059|20.13%|2.378872|19.36%|2.327897|21.09%|2.325924|21.16%|
| pooled J | ≤ 12.85|10.235298|20.35%|10.174797|20.82%|9.904047|22.93%|10.023515|22.00%|

All release and unseen runs passed 18/18 scan checks, 54/54 response histories, both fixed files, endpoint and finite-array checks, response, disk, rotation and cable checks on plans and ramps, 90/90 local limits, and 5/5 pooled limits. Binary checks have no percentage margin.

## Controls

The starter and standalone tests leave the package unchanged. The latter runs the numerical planner outside arm with a separate exponential-map model and validates a finite saved trajectory. The decoupled control fits each knot with nonlinear least squares using nominal lag and gain and a continuity residual. The strong control installs Role B's exact response and optimizer, including finite-difference pose derivatives, exact two-tap Jacobians, full-horizon motor operators, swept collision gradients, damping and line search. Its trajectory source SHA-256 is a57da290c59d2deddadaf99a1a825acf3a8089fb890fc56c51f81d3c18b21368. It earned 13/13 on the previous test, reproduced in repair/strong-original. An additional retuned variant updates its five scales and penalty onsets to reflect the revised contract. Both variants fail the same four scans.

|Control|Pass|Reward|Seconds|Peak MiB|Pooled P, R, V, A, J|Failed pooled axes|
|---|---:|---:|---:|---:|---|---|
|nop|0/19|0.0|0.698|82.02|25.079966, 23.021388, 0.083946, 0.000000, 0.000000|P, R|
|standalone_bypass|0/19|0.0|0.757|82.79|25.079966, 23.021388, 0.083946, 0.000000, 0.000000|P, R|
|decoupled_or_static|0/19|0.0|3.714|100.46|3.986842, 4.095350, 1.663444, 18.157888, 273.281648|P, R, V, A, J|
|retuned|14/19|0.0|13.930|128.85|9.337644, 5.339118, 1.081316, 4.432405, 38.465299|P, R, A, J|
|strong_competent_baseline|14/19|0.0|12.463|128.36|9.356540, 5.785293, 1.077306, 4.432856, 38.456353|P, R, A, J|

|Strong scan|Family|P|R|V|A|J|Obstacle gap|Failed checks|
|---|---|---:|---:|---:|---:|---:|---:|---|
|12|rolling throat|17.721588|10.817811|1.394889|8.373972|86.944160|-4.227726|speed, accel, position, rotation, P, R, A, J, obstacle|
|14|long roll|6.149958|2.583047|1.607910|7.462737|60.942199|-3.545870|speed, accel, position, rotation, P, R, V, A, J, obstacle|
|16|cross bend|12.735817|8.871336|1.702245|9.150448|85.128612|-4.887970|command, speed, accel, position, rotation, P, R, V, A, J, obstacle|
|17|rapid reversal|10.373932|3.894032|1.499980|8.426183|81.822606|-3.123422|speed, accel, position, rotation, P, R, V, A, J, obstacle|
