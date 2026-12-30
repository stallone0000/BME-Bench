## Harbor 0.28.0 and control results

Native Docker shared-container jobs under `synth/b-verify-jobs` used the task ID with -oracle and -nop suffixes. Both finished with zero exceptions. Trial XZgv4Cb took 60.284861 s in verification, and JkhabxK took 2.200076 s. The 600 s timeout exceeds four times the slower verification time of 241.139444 s. The first corrected pair in the corrected subdirectory took 44.113728 and 2.446235 s, also with zero exceptions and both rewards 0.0. All 129 oracle case records were identical across runs. Peak sampled oracle RSS across both was 1,184,260,096 bytes. The matrix uses the requested job directory. Run `python3 "$b/summary.py"` to regenerate the tables.

