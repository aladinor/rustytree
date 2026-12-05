#!/bin/bash
# Parallel range download of one object with N curl processes; prints wall seconds.
U=$1; SIZE=$2; N=$3
PART=$(( (SIZE + N - 1) / N ))
start=$(date +%s.%N)
for ((i=0;i<N;i++)); do
  a=$((i*PART)); b=$((a+PART-1)); [ $b -ge $SIZE ] && b=$((SIZE-1))
  curl -s -o /dev/null -r $a-$b $U &
done
wait
end=$(date +%s.%N)
echo "$N $(echo "$end - $start" | bc)"
