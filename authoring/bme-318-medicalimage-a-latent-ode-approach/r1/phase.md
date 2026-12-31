### Contour stream

Let D(t) be the displacement from ed at the slice's actual time τ(t) for nominal time t. For each slice, a tracker restart divides its nominal frames into two contiguous runs with at least three frames each. Within a run, both cavities use the same unreported weight w in [0.16,0.46] and signed time shift δ with |δ| in [0.045,0.085] beats. The pre-noise position is

`ed + (1−w) D(t) + w [decode(τ(t)+δ) − ed]`.

Here decode uses the same periodic bank, with no second clock correction. The following effects are added to these positions only.

