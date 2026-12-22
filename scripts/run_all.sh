#!/usr/bin/env sh
# Full benchmark: every size, both engines, one DB stack at a time.
# Resumable: finished builds (results/bench/<engine>/<size>/<case>_b<N>.json) are skipped.
#   usage: scripts/run_all.sh [sizes...]        (default: 1k 10k 100k 1m)
# Builds per case (the first is always the warm-up and dropped): BUILDS (6) at
# 1K and 10K, BUILDS_100K (3) and BUILDS_1M (2), where a single build of the
# four cases takes ~1 h and ~6 h. Query sets always run 6 times per build.
set -eu
cd "$(dirname "$0")/.."

SIZES="${*:-1k 10k 100k 1m}"
for size in $SIZES; do
  case "$size" in
    100k) builds="${BUILDS_100K:-3}" ;;
    1m)   builds="${BUILDS_1M:-2}" ;;
    *)    builds="${BUILDS:-6}" ;;
  esac
  for engine in qdrant pgvector; do
    compose="docker compose -f docker-compose.${engine}.yml"
    $compose up -d --wait --force-recreate "$engine"
    $compose run --rm bench python scripts/bench.py "$engine" "$size" --builds "$builds"
    $compose down
  done
done
docker compose -f docker-compose.qdrant.yml run --rm --no-deps bench python scripts/summarize.py
