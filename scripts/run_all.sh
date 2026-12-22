#!/usr/bin/env sh
# Full benchmark: every size, both engines, one DB stack at a time.
# Resumable: finished builds (results/bench/<engine>/<size>/<case>_b<N>.json) are skipped.
#   usage: scripts/run_all.sh [sizes...]        (default: 1k 10k 100k 500k)
# One build (upload + index) per case; every query set runs RUNS times (default
# 4), the first run is the warm-up and dropped. Set BUILDS to repeat the builds.
set -eu
cd "$(dirname "$0")/.."

SIZES="${*:-1k 10k 100k 500k}"
for size in $SIZES; do
  for engine in qdrant pgvector; do
    compose="docker compose -f docker-compose.${engine}.yml"
    $compose up -d --wait --force-recreate "$engine"
    $compose run --rm bench python scripts/bench.py "$engine" "$size" --builds "${BUILDS:-1}" --runs "${RUNS:-4}"
    $compose down
  done
done
docker compose -f docker-compose.qdrant.yml run --rm --no-deps bench python scripts/summarize.py
