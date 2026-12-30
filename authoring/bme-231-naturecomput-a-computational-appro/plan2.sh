#!/bin/bash
set -eu
cd "$(dirname "$0")"
case "$1" in
  verification) ./run2.sh dev fresh62901863 fresh31850947 repeat >positive2.log 2>&1;;
  old) ./run2.sh r1_winner one_shot >winner2.log 2>&1;;
  bridge) ./run2.sh r1_reconnected registered_two_stage >bridge2.log 2>&1;;
  negative) ./run2.sh strong_competent_baseline nop decoupled_or_static standalone_bypass >negative2.log 2>&1;;
esac
