#!/bin/bash
set -eu
set -o pipefail
out="$(dirname "$0")/rae_refit_daily"
mkdir -p "$out"
for f in "${CTF_DATASETS:-$HOME/ai/datasets}"/RAE/house*_subs_blk*.csv; do
 name=$(basename "$f" .csv)
 house=${name:5:1}
 rg --no-filename '^[0-9]{8}(00|20|40|60|80),' "$f" | LC_ALL=C awk -F, -v house="$house" 'function flush(){if(n==(house==1?24:2)) print last "," p "," q} $1%60==0 && (house==1 || $2==1 || $2==2){if ($1!=last){flush();p=0;q=0;n=0;last=$1}p+=$8;q+=$9;n++}END{flush()}' > "$out/ctf_${name}_minute.csv"
done
