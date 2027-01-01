#!/bin/bash
# mk.sh FROM SCRIPT "NAME ARGS" ... : copies engine FROM, edits each copy with SCRIPT, builds all at once. Stops if anything fails.
cd $(cd "$(git rev-parse --git-common-dir)/.." && pwd)/build/climb-058; F=$1; S=$2; shift 2; names=()
for a in "$@"; do set -- $a; n=$1; shift; names+=($n); rm -rf $n; mkdir -p $n/windows/build $n/windows/src; cp $F/windows/build.cmd $n/windows/; cp $F/windows/src/* $n/windows/src/; python $S $n/windows/src "$@" || exit 1; done
for n in ${names[@]}; do cmd //c "$(cygpath -w $PWD/$n/windows/build.cmd)" > $n/log 2>&1 & done; wait
for n in ${names[@]}; do [ -f $n/windows/build/dory.exe ] || { echo "$n did not build"; grep -i "error" $n/log | head -5; exit 1; }; done; echo "built ${names[@]}"
