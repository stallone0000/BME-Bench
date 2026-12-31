#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
case "$1" in
  one)
    ./verify.sh oracle oracle_dev
    ./verify.sh strong_competent_baseline strong
    ./verify.sh oracle oracle_fresh_repeat holdout
    ./verify.sh event_agnostic event_agnostic
    ;;
  two)
    ./verify.sh oracle oracle_fresh holdout
    ./verify.sh decoupled_or_static decoupled_or_static
    ./verify.sh oracle oracle_dev_repeat
    ./verify.sh standalone_bypass standalone_bypass
    ./verify.sh nop nop
    ./check.sh
    ;;
esac
