#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
case "$1" in
 dev) set -- dev1 dev2 ;;
 stress) set -- stress1 stress2 ;;
 holdout) set -- holdout1 holdout2 ;;
 controls) set -- nop standalone_bypass decoupled_or_static strong_competent_baseline ;;
 group) set -- group_huber ;;
esac
for name in "$@"; do
    cmd=("$name")
    case "$name" in holdout*) cmd=(oracle "$PWD/holdout");; dev*) cmd=(oracle);; stress*) cmd=(oracle "$PWD/stress");; esac
    start=$(date +%s)
    ./trial.sh "${cmd[@]}" >release/"$name".log 2>&1
    echo $(($(date +%s)-start)) >release/"$name".seconds
    echo "$name" "$(tail -2 release/"$name".log)"
done
