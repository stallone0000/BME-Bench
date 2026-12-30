# Exact previous winning submission

The original Harbor result is 36/36 and reward 1.0 in the job bme-sol-bme-206-neurips-brainpro-r0-a1-1798620844, trial bme-206-neurips-brainpro-process__yJSoy3s. The archived job did not include a workspace snapshot. The transcript contains every final source line.

Run extract.py with the trial's agent/codex.txt, the archived Round 0 environment/spatial.py and the trial's agent/sessions/2026/12/30/rollout-*.jsonl, in that order. It uses the untouched first 74 lines, the full numbered listing from item 49 through EOF and both subsequent successful patches (items 51 and 59). It verifies the overlapping frozen prefix, line continuity and the 20,897-byte intermediate file recorded by the final directory listing before the last import edit. The final 20,979 bytes include the early SciPy load for threadpoolctl. The installer copies this source verbatim. There is no API adapter.

| Evidence | SHA-256 |
| --- | --- |
| codex.txt | 11973acb7bb5135f9621466aabc942897ac91e526ca27e14dabfdd01da5ebb6a |
| rollout | f0da06379e4f7b2ca5c06568fe0dec9de1aae4ad0823d7da33a87952b7205fa1 |
| spatial.py | 1a2c8392462b4307721485245bb53b46bb54c0913e318e9c18a3ec59cf1bf9e2 |
