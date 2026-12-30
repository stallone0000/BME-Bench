# Compile a rolling DNA attention cache

A laboratory replays a bidirectional DNA encoder as successive batches of masked reads arrive for one locus. The accelerator has five banks, a limited supply of address updates and a second block that reuses previously committed key/value inputs. Evicted positions cannot return during that scan. Each cached row carries interval evidence from the time it was written. Address writes also restrict subsequent changes to attention coefficients. The system must preserve both the encoder response and the paths by which attention reaches annotated intervals.

Implement the static method `MultiHeadAttention.plan(panel)` inside the compiler markers in `/workspace/layers.py`. Return the common token positions and log weights for the current batch. The evaluator owns the cache and independently replays both attention blocks and the vocabulary head.

Read `/workspace/CONTRACT.md` for the interface, state transitions, conservation rules and scoring. Run `python3 smoke.py` from `/workspace` for an interface check. Work offline on CPU. All sequences and weights are synthetic. The task measures numerical fidelity and makes no claim about biological prediction accuracy.
