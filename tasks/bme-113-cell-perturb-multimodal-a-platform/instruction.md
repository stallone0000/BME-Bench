Repair the multiplexed fluorescence tile pipeline in `/workspace/processing`. The instrument records the same tissue in multiple imaging rounds. A small registration error can combine signals from different emitters into a plausible but incorrect label. Dense clusters and dim spots must both survive reconstruction.

Implement the registration and spot extraction entry points in `registration.py` and `spot_decoding.py`. The fixed pipeline applies your geometric corrections, decodes your calibrated traces and measures the resulting per-cell profiles. Preserve those interfaces. Only the two edited modules are collected.

Read `/workspace/CONTRACT.md` for the acquisition model, coordinate conventions, validity rules and numerical limits. Use `python3 smoke.py` from `/workspace` to check the interface. The smoke check gives no estimate of reconstruction quality. Use the installed CPU libraries and make the implementation deterministic and offline.
