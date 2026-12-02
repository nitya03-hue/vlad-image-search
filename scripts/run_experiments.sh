#!/bin/bash
# Runs every experiment on the Holidays images and saves the outputs in results/.
# Usage (from the project folder):  bash scripts/run_experiments.sh [image folder]

IMAGES=${1:-data/holidays/jpg}
BIN=./build/vlad_search
OUT=results/experiments
mkdir -p "$OUT"

N=$(ls "$IMAGES"/*.jpg 2>/dev/null | wc -l | tr -d ' ')
echo "Running experiments on $N images in $IMAGES"
echo

run() {
  local name=$1; shift
  echo "=== $name ==="
  "$@" | tee "$OUT/$name.txt"
  echo
}

$BIN extract --images "$IMAGES" | tee "$OUT/00_extract.txt"

for K in 16 32 64 128 256 1000; do
  $BIN vocab --images "$IMAGES" --k $K > /dev/null
done
$BIN vocab --images "$IMAGES" --k 64 --rootsift > /dev/null

for K in 16 32 64 128 256; do
  run "vlad_k$K" $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k$K.yml
done

run "bow_k1000" $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k1000.yml --method bow
run "bow_k64"   $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k64.yml --method bow

run "vlad_k64_no_power" $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k64.yml --power 1
run "vlad_k64_intra"    $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k64.yml --intra
run "vlad_k64_rootsift" $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k64_rootsift.yml --rootsift

run "vlad_k64_rerank20" $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k64.yml --rerank 20 \
    --csv "$OUT/vlad_k64_rerank20_per_query.csv"
run "vlad_k64_rootsift_rerank20" $BIN evaluate --images "$IMAGES" --vocab cache/vocab_k64_rootsift.yml --rootsift --rerank 20 \
    --csv "$OUT/vlad_k64_rootsift_rerank20_per_query.csv"

for Q in 100000 100500 101000; do
  if [ -f "$IMAGES/$Q.jpg" ]; then
    $BIN search --images "$IMAGES" --vocab cache/vocab_k64.yml --query $Q.jpg --out "$OUT/search_${Q}_vlad.jpg" > /dev/null
    $BIN search --images "$IMAGES" --vocab cache/vocab_k64.yml --query $Q.jpg --rerank 20 --out "$OUT/search_${Q}_rerank.jpg" > /dev/null
  fi
done

{
  echo "| Experiment | mAP | precision@5 |"
  echo "|---|---|---|"
  for f in "$OUT"/*.txt; do
    name=$(basename "$f" .txt)
    [ "$name" = "00_extract" ] && continue
    map=$(grep -m1 "mAP:" "$f" | awk '{print $2}')
    p5=$(grep -m1 "precision@5:" "$f" | awk '{print $2}')
    echo "| $name | $map | $p5 |"
    if grep -q "re-ranking" "$f"; then
      map2=$(grep "mAP:" "$f" | sed -n 2p | awk '{print $2}')
      p52=$(grep "precision@5:" "$f" | sed -n 2p | awk '{print $2}')
      echo "| $name (after re-ranking) | $map2 | $p52 |"
    fi
  done
} > "$OUT/summary.md"

echo "=== Summary ($N images) ==="
cat "$OUT/summary.md"
