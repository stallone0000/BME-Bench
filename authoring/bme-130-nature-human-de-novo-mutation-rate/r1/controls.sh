#!/bin/bash
set -euo pipefail
r=$(dirname "$(realpath "$0")")
"$r/check.sh"
"$r/run.sh" standalone_bypass standalone_bypass
"$r/run.sh" nop nop
"$r/run.sh" decoupled_or_static decoupled_or_static & p1=$!
"$r/run.sh" r0_winner r0_winner & p2=$!
"$r/run.sh" local_confirmation local_confirmation & p3=$!
wait "$p1"; wait "$p2"; wait "$p3"
