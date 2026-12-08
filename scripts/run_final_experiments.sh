#!/bin/bash
set -euo pipefail

BIN=./build/vlad_search
IMAGES=data/holidays/jpg
TRAIN=data/raw/training
CACHE=cache/final
OUT=results/final

mkdir -p "$OUT"

run() {
    local name=$1
    shift
    echo "=== $name ==="
    "$@" | tee "$OUT/$name.txt"
}

# Train remaining vocabularies.
for K in 16 32 128 256 1000; do
    run "train_k$K" "$BIN" vocab --images "$IMAGES" \
        --train-images "$TRAIN" --cache "$CACHE" \
        --k "$K" --sample 100000
done

run train_rootsift "$BIN" vocab --images "$IMAGES" \
    --train-images "$TRAIN" --cache "$CACHE" \
    --k 64 --sample 100000 --rootsift

# Compare vocabulary sizes.
for K in 16 32 128 256; do
    run "vlad_k$K" "$BIN" evaluate --images "$IMAGES" \
        --cache "$CACHE" --vocab "$CACHE/vocab_k$K.yml"
done

# Bag-of-Words comparison.
for K in 64 1000; do
    run "bow_k$K" "$BIN" evaluate --images "$IMAGES" \
        --cache "$CACHE" --vocab "$CACHE/vocab_k$K.yml" \
        --method bow
done

# Normalization experiments.
run vlad_no_power "$BIN" evaluate --images "$IMAGES" \
    --cache "$CACHE" --vocab "$CACHE/vocab_k64.yml" --power 1

run vlad_intra "$BIN" evaluate --images "$IMAGES" \
    --cache "$CACHE" --vocab "$CACHE/vocab_k64.yml" --intra

# RootSIFT comparison.
run rootsift_rerank20 "$BIN" evaluate --images "$IMAGES" \
    --cache "$CACHE" --vocab "$CACHE/vocab_k64_rootsift.yml" \
    --rootsift --rerank 20

# Compare geometric verification models.
run fundamental_rerank20 "$BIN" evaluate --images "$IMAGES" \
    --cache "$CACHE" --vocab "$CACHE/vocab_k64.yml" \
    --rerank 20 --fundamental

run ratio_score_rerank20 "$BIN" evaluate --images "$IMAGES" \
    --cache "$CACHE" --vocab "$CACHE/vocab_k64.yml" \
    --rerank 20 --ratio-score

# Compare re-ranking shortlist sizes.
for R in 5 10 50; do
    run "vlad_rerank$R" "$BIN" evaluate --images "$IMAGES" \
        --cache "$CACHE" --vocab "$CACHE/vocab_k64.yml" \
        --rerank "$R"
done

echo "All final experiments completed."