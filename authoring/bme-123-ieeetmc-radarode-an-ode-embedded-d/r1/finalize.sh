#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
a="$(dirname "$PWD")"
t="$(realpath "$a/../../tasks/$(basename "$a")")"
(cd "$t" && sha256sum -c "$a/r1/freeze.sha256" && sha256sum -c "$a/r1/public.sha256")
(cd "$a/a-controls/r0_winner" && sha256sum -c files.sha256)
python3 check_switch.py
python3 -B evidence.py
cat intro.md conclusion.md tables.md appendix.md >"$a/A-REPORT.md"
cp status.json "$a/A-STATUS.json"
(
    cd "$a"
    find a-controls/{r0_winner,decoupled_or_static,nop,standalone_bypass,strong_competent_baseline} r1/{dev-*,repeat-*,validation-oracle,replay} -type f | sort | xargs sha256sum
) >receipts.sha256
