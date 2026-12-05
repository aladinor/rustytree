#!/bin/bash
# Fingerprint the local synthetic store in fresh processes under RT_PROTO=$2.
# usage: fpall.sh STORE OUTDIR FLAGS
HERE=$(cd $(dirname $0) && pwd); PY=$HERE/../../.venv/bin/python; S=$1; OUT=$2
export RT_PROTO=$3
mkdir -p $OUT
i=0
for kw in '{}' '{"decode_times": false}' '{"mask_and_scale": false}' '{"decode_coords": false}' '{"decode_coords": "all"}' '{"drop_variables": ["DBZH","vcp_time","azimuth"]}' '{"group_filter": "*/sweep_1"}' '{"create_default_indexes": false}' '{"concat_characters": false}' '{"decode_timedelta": false}'; do
  i=$((i+1)); $PY $HERE/fp.py dump $S $OUT/lazy_$i.pkl --lazy --kw "$kw" 2>&1 | grep -v "WARN\|lib.rs\|^$\|wrote\|icechunk\|at \|^ *$"
done
$PY $HERE/fp.py dump $S $OUT/lazy_group.pkl --lazy --group VCP-101 2>&1 | grep -v "WARN\|lib.rs\|^$\|wrote\|icechunk\|at "
$PY $HERE/fp.py dump $S $OUT/default.pkl 2>&1 | grep -v "WARN\|lib.rs\|^$\|wrote\|icechunk\|at "
ls $OUT | wc -l
