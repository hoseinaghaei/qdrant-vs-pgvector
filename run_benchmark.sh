#!/usr/bin/env bash
# Qdrant vs pgvector: the whole benchmark in one command.
#
#   ./run_benchmark.sh [options] <size> [size ...]
#
#   sizes   1k 10k 100k 500k 1m   (1m = all 975,000 vectors; any multiple of 100 up to 975000 works)
#
# What it does, for every size given:
#   1. Preflight: Docker running, Compose v2, memory and disk for the requested sizes.
#   2. Benchmark image: built once if missing.
#   3. Data: downloads the raw DBpedia-OpenAI set (5.1 GB) if missing, then builds the size's
#      subset with exact top-100 ground truth, and the `label` field with filtered ground truth.
#   4. Qdrant, then pgvector (one database at a time, 4 CPUs / 4 GB each), four cases each:
#      full | full_pidx (+ payload index) | sq_pidx (+ scalar quantization) | bq_pidx (+ binary)
#      Flow per case (VectorDBBench's): restart DB -> upload -> payload index -> HNSW build ->
#      wait until fully indexed -> concurrent search (1/5/10/20 clients x 30 s) ->
#      serial search (unfiltered + label < 1/10/50/90 %, every set run RUNS times, first dropped).
#   5. Report: results/bench/summary.html (+ .md, CSVs, charts), optional VectorDBBench cross-check.
#
# Progress is printed with timestamps and saved to logs/run_benchmark_<date>.log.
# Resumable: cases that already have a result are skipped; rerun the same command after a stop.
#
# Options:
#   --runs N            serial runs per query set, first dropped (default 4)
#   --queries N         test queries per run, max 1000 (default 1000)
#   --cases LIST        default full,full_pidx,sq_pidx,bq_pidx
#   --engines LIST      default qdrant,pgvector
#   --concurrency LIST  default 1,5,10,20
#   --conc-duration S   seconds per concurrency level (default 30, as VectorDBBench)
#   --pg-share-table M  auto|yes|no: pgvector loads one table for all four cases (default auto = yes
#                       from 500k up; its HNSW index doesn't depend on the btree, so this is valid)
#   --vdbb              also run VectorDBBench itself on each size, as a cross-check
#   --fresh             delete earlier results for the requested sizes first
#   -y, --yes           don't ask before downloading data or starting long runs
#   -h, --help
#
# Requirements: Docker Desktop (or Docker Engine) with Compose v2; give Docker >= 10 GB RAM and
# 8 CPUs. Nothing else is installed on the host.
set -euo pipefail
cd "$(dirname "$0")"

IMAGE="qdrant-vs-pgvector-bench:latest"
RUNS=4; QUERIES=1000; CASES="full,full_pidx,sq_pidx,bq_pidx"; ENGINES="qdrant,pgvector"
CONCURRENCY="1,5,10,20"; CONC_DURATION=30; PG_SHARE="auto"; VDBB=0; FRESH=0; YES=0; SIZES=()
ARGS="$*"
# Containers log in the host's time zone, so every timestamp in the log matches.
if [ -z "${TZ:-}" ]; then
  TZ=$(readlink /etc/localtime 2>/dev/null | sed -n 's#.*/zoneinfo/##p')
  [ -n "$TZ" ] || TZ=$(cat /etc/timezone 2>/dev/null || echo UTC)
fi
export TZ

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --queries) QUERIES="$2"; shift 2 ;;
    --cases) CASES="$2"; shift 2 ;;
    --engines) ENGINES="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --conc-duration) CONC_DURATION="$2"; shift 2 ;;
    --pg-share-table) PG_SHARE="$2"; shift 2 ;;
    --vdbb) VDBB=1; shift ;;
    --fresh) FRESH=1; shift ;;
    -y|--yes) YES=1; shift ;;
    -h|--help) usage 0 ;;
    -*) echo "unknown option: $1" >&2; usage 1 ;;
    *) SIZES+=("$1"); shift ;;
  esac
done
[ ${#SIZES[@]} -gt 0 ] || { echo "error: give at least one size, e.g. ./run_benchmark.sh 10k 100k" >&2; usage 1; }

mkdir -p logs results
LOG="logs/run_benchmark_$(date +%Y%m%d-%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

ts()   { date '+%Y-%m-%d %H:%M:%S'; }
say()  { echo "[$(ts)] $*"; }
step() { echo; echo "[$(ts)] ==================== $* ===================="; }
warn() { echo "[$(ts)] WARNING: $*"; }
die()  { echo "[$(ts)] ERROR: $*"; exit 1; }
dur()  { local s=$1; printf '%dh%02dm%02ds' $((s / 3600)) $((s % 3600 / 60)) $((s % 60)); }
ask()  {  # ask "question" -> returns 0 for yes
  [ "$YES" = 1 ] && return 0
  [ -t 0 ] || die "$1 -- rerun with -y to confirm non-interactively"
  read -r -p "[$(ts)] $1 [y/N] " a; [[ "$a" =~ ^[Yy] ]]
}
compose() { docker compose --progress quiet -f "docker-compose.$1.yml" "${@:2}"; }
in_bench() { docker run --rm -e TZ -v "$PWD:/work" -w /work "$IMAGE" "$@"; }

cleanup() {
  local code=$?
  for e in qdrant pgvector; do compose "$e" down >/dev/null 2>&1 || true; done
  if [ $code -ne 0 ]; then
    echo "[$(ts)] stopped (exit $code). Finished cases are kept; rerun the same command to resume. Log: $LOG"
  fi
  exit $code
}
trap cleanup EXIT
trap 'exit 130' INT TERM

START=$SECONDS
step "Qdrant vs pgvector benchmark"
say "command : $0 $ARGS"
say "log     : $LOG"
say "settings: runs=$RUNS (first dropped) queries=$QUERIES cases=$CASES engines=$ENGINES"
say "          concurrency=$CONCURRENCY x ${CONC_DURATION}s pg-share-table=$PG_SHARE vdbb=$VDBB"
say "          HNSW m=${HNSW_M:-16} ef_construct=${HNSW_EF_CONSTRUCTION:-200} ef_search=${HNSW_EF_SEARCH:-128}," \
    "k=100, oversampling=${OVERSAMPLING:-3.0}; each DB 4 CPU / 4 GB, no swap"

# ------------------------------------------------------------------ 1. preflight
step "1/5 preflight checks"
command -v docker >/dev/null || die "docker not found. Install Docker Desktop: https://docs.docker.com/get-docker/"
docker info >/dev/null 2>&1 || die "Docker is not running. Start Docker Desktop and try again."
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 not found ('docker compose ...')."
say "docker     : $(docker version --format 'engine {{.Server.Version}}'), $(docker compose version --short 2>/dev/null || echo compose v2)"
MEM_GB=$(( $(docker info --format '{{.MemTotal}}') / 1024 / 1024 / 1024 ))
CPUS=$(docker info --format '{{.NCPU}}')
say "docker VM  : ${CPUS} CPUs, ${MEM_GB} GB RAM"
[ "$MEM_GB" -ge 9 ] || warn "Docker has ${MEM_GB} GB RAM; the DB (4 GB) and the client (4 GB) need ~9 GB. Raise it in Docker Desktop > Settings > Resources."
[ "$CPUS" -ge 8 ] || warn "Docker has ${CPUS} CPUs; the DB and the client are limited to 4 each, 8 avoids contention."
AVAIL_GB=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1024 / 1024 ))
say "disk free  : ${AVAIL_GB} GB here ($(pwd))"

# ------------------------------------------------------------------ 2. image
step "2/5 benchmark image"
if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  say "image $IMAGE present"
else
  say "building $IMAGE (one time, ~3 min)"
  compose qdrant build bench
fi

# Validate sizes with the shared parser (same rules the Python scripts use).
PARSED=$(in_bench python -c '
import sys; sys.path.insert(0, "scripts")
from sizes import parse
for t in sys.argv[1:]:
    try: print(*parse(t))
    except ValueError as e: print("ERROR", e)' "${SIZES[@]}") || die "could not parse sizes"
echo "$PARSED" | grep -q '^ERROR' && die "$(echo "$PARSED" | grep '^ERROR' | head -1 | cut -d' ' -f2-)"
NAMES=(); NS=()
while read -r name n; do
  case " ${NAMES[*]:-} " in *" $name "*) continue ;; esac   # drop duplicates
  NAMES+=("$name"); NS+=("$n")
done <<< "$(echo "$PARSED" | sort -k2,2n)"
say "sizes      : $(for i in "${!NAMES[@]}"; do printf '%s (%s vectors)  ' "${NAMES[$i]}" "${NS[$i]}"; done)"

# Rough time and disk needs, from our runs on an M1 laptop (4 CPU / 4 GB per DB).
EST_MIN=0; NEED_GB=0
for n in "${NS[@]}"; do
  if   [ "$n" -le 1000 ];   then m=20
  elif [ "$n" -le 10000 ];  then m=30
  elif [ "$n" -le 100000 ]; then m=120
  elif [ "$n" -le 500000 ]; then m=600
  else m=1800; fi
  EST_MIN=$((EST_MIN + m)); NEED_GB=$((NEED_GB + n * 25 / 1000000 + 1))   # subset + both DBs
done
[ -f datasets/raw/vectors.npy ] || NEED_GB=$((NEED_GB + 12))              # download + extract
say "estimate   : ~$((EST_MIN / 60))h$((EST_MIN % 60))m total, ~${NEED_GB} GB free disk needed (rough)"
[ "$AVAIL_GB" -ge "$NEED_GB" ] || warn "only ${AVAIL_GB} GB free; this run may need ~${NEED_GB} GB."
if [ "$EST_MIN" -ge 240 ]; then
  ask "This run will take several hours (~$((EST_MIN / 60))h). Start?" || die "cancelled"
fi

# ------------------------------------------------------------------ 3. data
step "3/5 data"
if [ -f datasets/raw/vectors.npy ] && [ -f datasets/raw/tests.jsonl ]; then
  say "raw dataset present: datasets/raw/vectors.npy ($(du -h datasets/raw/vectors.npy | cut -f1)), tests.jsonl"
else
  ask "Raw dataset missing. Download DBpedia-OpenAI (5.1 GB) into datasets/raw?" || die "cancelled: data is required"
  say "downloading + extracting (5.1 GB; time depends on your connection)"
  compose qdrant run --rm --no-deps bench python scripts/download_dataset.py
fi
for i in "${!NAMES[@]}"; do
  name=${NAMES[$i]}; d="datasets/dbpedia_openai_$name"
  missing=0
  for f in train.parquet test.parquet neighbors.parquet orig_ids.npy; do [ -f "$d/$f" ] || missing=1; done
  if [ $missing = 0 ]; then
    say "$name: subset + ground truth present ($d)"
  else
    say "$name: building subset + exact top-100 ground truth"
    t=$SECONDS; compose qdrant run --rm --no-deps bench python scripts/make_subsets.py "$name"
    say "$name: subset done in $(dur $((SECONDS - t)))"
  fi
  missing=0
  for f in labels.npy neighbors_label_lt1.parquet neighbors_label_lt10.parquet \
           neighbors_label_lt50.parquet neighbors_label_lt90.parquet; do [ -f "$d/$f" ] || missing=1; done
  if [ $missing = 0 ]; then
    say "$name: labels + filtered ground truth present"
  else
    say "$name: building label field + filtered ground truth (label < 1/10/50/90 %)"
    t=$SECONDS; compose qdrant run --rm --no-deps bench python scripts/make_filters.py "$name"
    say "$name: filters done in $(dur $((SECONDS - t)))"
  fi
done

# ------------------------------------------------------------------ 4. benchmark
step "4/5 benchmark"
IFS=',' read -r -a ENGINE_LIST <<< "$ENGINES"
TOTAL_STAGES=$(( ${#NAMES[@]} * ${#ENGINE_LIST[@]} )); STAGE=0
for i in "${!NAMES[@]}"; do
  name=${NAMES[$i]}; n=${NS[$i]}
  if [ "$FRESH" = 1 ]; then
    say "$name: --fresh, removing earlier results"
    for e in "${ENGINE_LIST[@]}"; do rm -rf "results/bench/$e/$name"; done
  fi
  for e in "${ENGINE_LIST[@]}"; do
    STAGE=$((STAGE + 1))
    step "stage $STAGE/$TOTAL_STAGES: $e $name ($n vectors)"
    extra=()
    if [ "$e" = pgvector ]; then
      case "$PG_SHARE" in
        yes) extra+=(--share-table) ;;
        auto) if [ "$n" -ge 500000 ]; then
                extra+=(--share-table)
                say "pgvector: one shared table for all cases (--pg-share-table auto, >= 500k)"
              fi ;;
      esac
    fi
    t=$SECONDS
    say "starting $e (4 CPU / 4 GB)"
    compose "$e" up -d --wait --force-recreate "$e"
    compose "$e" run --rm bench python scripts/bench.py "$e" "$name" --cases "$CASES" --runs "$RUNS" \
      --queries "$QUERIES" --concurrency "$CONCURRENCY" --conc-duration "$CONC_DURATION" ${extra[@]+"${extra[@]}"}
    compose "$e" down -v
    say "stage $STAGE/$TOTAL_STAGES done in $(dur $((SECONDS - t))); total so far $(dur $((SECONDS - START)))"
    in_bench python scripts/stage_report.py "$e" "$name"
  done
  if [ "$VDBB" = 1 ]; then
    for e in "${ENGINE_LIST[@]}"; do
      step "VectorDBBench cross-check: $e $name"
      t=$SECONDS
      compose "$e" up -d --wait --force-recreate "$e"
      compose "$e" run --rm bench scripts/run_vdbb.sh "$e" "$name"
      compose "$e" down -v
      say "VectorDBBench $e $name done in $(dur $((SECONDS - t)))"
    done
  fi
done

# ------------------------------------------------------------------ 5. report
step "5/5 report"
in_bench python scripts/summarize.py
if [ "$VDBB" = 1 ]; then in_bench python scripts/vdbb_compare.py; fi
say "finished in $(dur $((SECONDS - START)))"
say "results : results/bench/summary.html (open in a browser), results/bench/summary.md, results/bench/*.csv"
say "charts  : results/bench/charts/"
say "raw     : results/bench/<engine>/<size>/<case>_b0.json"
if [ "$VDBB" = 1 ]; then say "VectorDBBench cross-check: results/vdbb_crosscheck.md"; fi
say "log     : $LOG"
