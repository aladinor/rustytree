#!/bin/bash
# Local-store equality: the 12 fpall.sh configurations under main and under
# each prototype flag set, then fp.py diff of every pair.
# usage: eqall.sh STORE OUTDIR "name=flags" ...
HERE=$(cd $(dirname $0) && pwd); PY=$HERE/../../../.venv/bin/python; S=$1; OUT=$2; shift 2
bash $HERE/../fpall.sh $S $OUT/base "" > /dev/null
for nv in "$@"; do
  name=${nv%%=*}; flags=${nv#*=}
  bash $HERE/../fpall.sh $S $OUT/$name "$flags" > /dev/null
  bad=0; n=0
  for f in $OUT/base/*.pkl; do
    n=$((n+1)); b=$(basename $f)
    if ! $PY $HERE/../fp.py diff $f $OUT/$name/$b > $OUT/$name/$b.diff 2>&1; then bad=$((bad+1)); echo "DIFF $name $b"; head -5 $OUT/$name/$b.diff; fi
  done
  echo "$name [$flags]: $n configurations, $bad with differences"
done
