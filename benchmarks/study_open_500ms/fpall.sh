#!/bin/bash
# usage: fpall.sh OUTDIR
PY=~/python/rustytree-open-500ms/.venv/bin/python; S=/tmp/claude-1000/s/869196560382/scratchpad/synth/tree185.icechunk
mkdir -p $1
i=0
for kw in '{}' '{"decode_times": false}' '{"mask_and_scale": false}' '{"decode_coords": false}' '{"decode_coords": "all"}' '{"drop_variables": ["DBZH","vcp_time","azimuth"]}' '{"group_filter": "*/sweep_1"}' '{"create_default_indexes": false}' '{"concat_characters": false}' '{"decode_timedelta": false}'; do
  i=$((i+1)); $PY fp.py dump $S $1/lazy_$i.pkl --lazy --kw "$kw" 2>&1 | grep -v "WARN\|lib.rs\|^$\|wrote" 
done
$PY fp.py dump $S $1/lazy_group.pkl --lazy --group VCP-101 2>&1 | grep -v "WARN\|lib.rs\|^$\|wrote"
$PY fp.py dump $S $1/default.pkl 2>&1 | grep -v "WARN\|lib.rs\|^$\|wrote"
ls $1 | wc -l
