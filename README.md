# Qdrant vs pgvector — Vector DBMS Benchmark

Advanced Databases course project. We compare two vector database systems on the same workload:

- **Qdrant**: a database built specifically for vector search
- **pgvector**: a PostgreSQL extension that adds vector search to a relational database

The goal is to measure how each one scales from 1K to 500K vectors (linear or worse?) and how it holds up as the data approaches the 4 GB memory limit. 500K vectors are about 2.9 GB of raw float32; we dropped the full 975K set, because a single build of all cases there takes many hours on a laptop.

**Everything runs in Docker.** Nothing is installed on the host apart from Docker itself.

## Quick start: one command

The only requirement is Docker (Docker Desktop with ≥ 10 GB RAM and 8 CPUs). Everything else runs in containers.

```bash
./run_benchmark.sh 10k 100k        # any of: 1k 10k 100k 500k 1m (1m = all 975K vectors)
./run_benchmark.sh --help          # all options
```

**What the script does:**
1. Checks Docker, memory and disk.
2. Builds the benchmark image if it is missing.
3. Checks the data. It downloads the raw dataset (5.1 GB) if missing, and builds each size's subset, exact ground truth and filter labels.
4. Runs **Qdrant, then pgvector**, four cases each, following VectorDBBench's flow.
5. Writes the report.

**While it runs**, it prints timestamped progress for every stage: upload %, index build, each query run with recall and latency, and a summary table after each database. Everything is also saved to `logs/run_benchmark_<date>.log`. If it is interrupted, rerun the same command; finished cases are skipped.

**Results** go to `results/bench/summary.html`.

**Rough durations on an M1 laptop**, both databases, all four cases:

| Size | Time |
|---|---|
| 1K | ~20 min |
| 10K | ~30 min |
| 100K | ~2 h |
| 500K | ~10 h |
| 1M | more than a day |

**Useful options:**
- `--runs 4` and `--queries 1000`: query repetitions and how many test queries.
- `--cases full,bq_pidx`: run only some cases.
- `--engines qdrant`: run only one database.
- `--vdbb`: also run VectorDBBench itself as a cross-check.
- `--fresh`: redo sizes that were already run.
- `-y`: don't ask before downloading or before long runs.

## Results

- **[docs/benchmark-comparison.md](docs/benchmark-comparison.md):** the written comparison (findings, tables, where each engine is good or bad, caveats). Section 13 lists the full execution details: machine, Docker, database and client configuration, run parameters per size, how each metric is measured, timeline and commands.
- **`results/bench/summary.html`** (open locally) and **[summary.md](results/bench/summary.md):** every number, with charts in `results/bench/charts/`.
- **Raw data:** `results/bench/<engine>/<size>/<case>_b0.json`, one file per build.
- **VectorDBBench cross-check (1K–100K):** [results/vdbb_crosscheck.md](results/vdbb_crosscheck.md), from `scripts/vdbb_compare.py`. Recall agrees with ours to within 0.002.

## Benchmark method

- **Tools:**
  - `scripts/bench.py`, our main benchmark. It follows [VectorDBBench](https://github.com/zilliztech/VectorDBBench) 2.0.0's flow and client settings, and adds the measurements VectorDBBench doesn't have (see below).
  - VectorDBBench itself (`scripts/run_vdbb.sh`), kept as a standard cross-check for unfiltered search.
- **Dataset:** [DBpedia entities × OpenAI `text-embedding-ada-002`](https://huggingface.co/datasets/KShivendu/dbpedia-entities-openai-1M): 1536 dimensions, cosine distance, real embeddings. We use Qdrant's packaged copy: <https://storage.googleapis.com/ann-filtered-benchmark/datasets/dbpedia_openai_1M.tgz> (975,000 vectors plus 5,000 separate test queries).
- **Filter field:** the dataset has no metadata, so `scripts/make_filters.py` adds an integer `label` (0–99, exactly 1% of rows per value, seeded). The filter `label < p` therefore matches exactly p% of the rows (we test 1, 10, 50 and 90%). Only this field is generated; the vectors are real. VectorDBBench and Qdrant's filtered benchmark build their filter cases the same way.
- **Repetitions:** each case is built once (upload plus index), so load times are single measurements. Inside that build, every query set runs 4 times; the first run warms the caches and is dropped, and the other 3 are averaged. Set `BUILDS` and `RUNS` in `scripts/run_all.sh` to change this.
- **pgvector at 500K (time budget):**
  - The four cases share one loaded table (`bench.py --reuse`), which is valid because a pgvector HNSW index does not depend on the btree.
  - Query sets use 300 queries × 2 runs (`--queries 300 --runs 2`).
  - See the deviations in the comparison doc.

### Flow (same as VectorDBBench)

For each case, each build goes through these steps in order:

1. Restart the DB container, so every build starts with empty caches.
2. Drop the collection or table.
3. Upload in batches of 100 points:
   - Qdrant: REST, 4 threads, indexing switched off during the upload.
   - pgvector: one connection, `COPY BINARY`, vectors stored inline with `STORAGE PLAIN`.
4. Build the payload index, if the case has one.
5. Build the HNSW index and wait until it is finished. For Qdrant, that means all points are in indexed segments and the optimizers are idle.
6. Settle (pgvector: `VACUUM (ANALYZE)`, `CHECKPOINT`, autovacuum off for the table), then verify readiness.
7. Concurrent search: 1, 5, 10 and 20 clients, 30 s each.
8. Serial search: each of the 5 query sets (unfiltered, then `label` < 1/10/50/90%) runs 4 times.

### Cases

| Case | Qdrant | pgvector |
|---|---|---|
| `full` | float32 vectors, no payload index | `vector` HNSW, no btree on `label` |
| `full_pidx` | + integer payload index on `label`, created **before** the HNSW build so the graph gets Qdrant's filter-aware extra links | + btree on `label` |
| `sq_pidx` | + int8 scalar quantization, `rescore=true`, `oversampling=3` | + HNSW on `embedding::halfvec`, fetch 3×k candidates, rerank by full-precision cosine |
| `bq_pidx` | + binary quantization, `rescore=true`, `oversampling=3` | + HNSW on `binary_quantize(embedding)::bit`, fetch 3×k candidates, rerank by full-precision cosine |

### Settings shared by every case and both engines

- **HNSW:** `m=16`, `ef_construction=200`, `ef_search=128`, `k=100`. Override with `HNSW_M`, `HNSW_EF_CONSTRUCTION`, `HNSW_EF_SEARCH` and `OVERSAMPLING`.
- **Quantized cases:** oversampling 3×, the starting point Qdrant's docs suggest for rescoring. Both engines fetch 300 candidates from the quantized index and rerank them with the original float32 vectors. pgvector gets 300 candidates out of an `ef_search=128` index through its iterative scan.
- **Readiness before searching:**
  - Qdrant: searches start only after every point is in an HNSW-indexed segment and the optimizers are idle (`green`, `indexed_vectors_count = points_count`, confirmed 3 polls in a row). Nothing is left in unindexed appendable segments.
  - pgvector: `CREATE INDEX` is synchronous. After it we run `VACUUM (ANALYZE)` and `CHECKPOINT`, then turn autovacuum off for the table so it can't start during the query runs.
  - Both: readiness is checked again and saved with every build (`ready`, `ready_after_concurrent`). A build that isn't fully indexed fails instead of being measured.
- **Memory:** 4 GB and 4 CPUs per database container.
- **Storage:**
  - Vectors and indexes are persisted on disk in a named Docker volume and held in RAM only as an evictable cache.
  - PostgreSQL caches them in `shared_buffers` and the OS page cache.
  - Qdrant uses the `cached` memory tier (OS page cache), set explicitly on every component: original vectors, HNSW graph, quantized vectors and payload index.
  - Neither engine pins anything in RAM; under the 4 GB limit both evict.
  - Qdrant's `cold` tier reads through a slower path. In a 100K probe it took 506 s to build instead of 298 s, and queries went from 6.5 ms to 9.8 ms. So `cold` is not the equivalent of how PostgreSQL stores data.
- **pgvector:** `hnsw.iterative_scan = relaxed_order`, the VectorDBBench default.

### Metrics

- **Load:**
  - upload time, payload index build time and HNSW build time
  - on-disk size: vectors, HNSW index, payload index, quantized vectors and WAL
- **Search:**
  - recall@10 and recall@100
  - avg, p50, p75, p95 and p99 latency, and serial QPS
  - QPS and latency at each concurrency level
- **Memory:** DB container memory, as `docker stats` reports it (anon, file cache and shared memory included), sampled every 0.5 s. We report the peak for each phase: upload, payload index, index build and each query set.
- **Query plans:** for pgvector, the access path the planner chose (`hnsw`, `btree` or `seqscan`). On small tables Postgres often skips the HNSW index and does an exact scan.

## Docker setup

| File | What it runs |
|---|---|
| `docker-compose.qdrant.yml` | `qdrant/qdrant:v1.20.4` plus the `bench` client |
| `docker-compose.pgvector.yml` | `pgvector/pgvector:1.0.0-pg18` (PostgreSQL 18) plus the `bench` client |
| `docker/bench.yml` | Shared `bench` service, extended by both compose files |
| `docker/bench/Dockerfile` | Python 3.12 image with VectorDBBench and the data-preparation tools |
| `docker/pgvector/init.sql` | Runs `CREATE EXTENSION vector` on first start |

**Resource limits**
- The database containers are limited equally: `DB_CPUS=4` and `DB_MEMORY=4g` by default.
- The benchmark client gets `BENCH_CPUS=4` and `BENCH_MEMORY=4g`.
- Every limit can be overridden with an environment variable or a `.env` file.
- The `bench` container mounts the Docker socket. It uses it to read the DB container's memory and to restart the DB between builds. The Qdrant stack also mounts Qdrant's storage volume read-only, to measure index sizes.

**Running**
- Run one database stack at a time, so the two never compete for the machine.
- Database storage lives in named Docker volumes (`qdrant_storage`, `pgvector_data`).
- The repository is mounted at `/work` in the `bench` container, so datasets, results and logs end up in this folder.

**PostgreSQL tuning for the 4 GB limit** (set in `docker-compose.pgvector.yml`)
- `shared_buffers=1GB`, the usual 25% of RAM
- `effective_cache_size=3GB`
- `maintenance_work_mem=1GB`. A pgvector HNSW index holds full vectors (about 3.9 GB at 500K), so at that size the graph is not expected to fit in it, and pgvector builds the rest on disk.
- 3 parallel maintenance workers

## Dataset subsets

`scripts/make_subsets.py` shuffles the 975K vectors once (seed 42) and takes prefixes of that order, so the subsets are nested and only the size changes. `scripts/make_filters.py` then adds the `label` field and the filtered ground truth:

| Name | Vectors | Queries | Ground truth |
|---|---|---|---|
| `dbpedia_openai_1k` | 1,000 | 1,000 | exact top-100 |
| `dbpedia_openai_10k` | 10,000 | 1,000 | exact top-100 |
| `dbpedia_openai_100k` | 100,000 | 1,000 | exact top-100 |
| `dbpedia_openai_500k` | 500,000 | 1,000 | exact top-100 |

- **Ground truth:** computed exactly by brute force for each subset (vectors are unit-norm, so inner product = cosine). Built over the full 975K set, it agreed 100% with the top-10 shipped with the dataset (`logs/make_subsets.log`); `python scripts/make_subsets.py dbpedia_openai_1m` still builds that set.
- **Output format:** each folder follows VectorDBBench's custom-dataset format: `train.parquet` (`id`, `emb`), `test.parquet` (`id`, `emb`), `neighbors.parquet` (`id`, `neighbors_id`), plus `orig_ids.npy`, which maps each new id to its row in the original `vectors.npy`.

## Reproduce

```bash
# Short aliases for the two stacks (bash and zsh)
alias qd="docker compose -f docker-compose.qdrant.yml"
alias pg="docker compose -f docker-compose.pgvector.yml"

# 1. Build the benchmark image
qd build bench

# 2. Download the raw dataset (~5.1 GB), build the subsets + ground truth (~2 min on an M1),
#    then add the label field and the filtered ground truth (~2 min)
qd run --rm --no-deps bench python scripts/download_dataset.py
qd run --rm --no-deps bench python scripts/make_subsets.py
qd run --rm --no-deps bench python scripts/make_filters.py

# 3. Full benchmark: all sizes, both engines, one stack at a time; resumable.
#    Writes results/bench/<engine>/<size>/<case>_b<N>.json, then summary.md + charts/
scripts/run_all.sh                 # or e.g. scripts/run_all.sh 1k 10k

# One engine / size / case by hand:
qd up -d --wait qdrant
qd run --rm bench python scripts/bench.py qdrant 10k --cases full_pidx
qd down

# VectorDBBench cross-check (unfiltered):
qd up -d --wait qdrant
qd run --rm bench scripts/run_vdbb.sh qdrant 1k
qd down

pg up -d --wait pgvector
pg run --rm bench scripts/run_vdbb.sh pgvector 1k
pg down

# Wipe the database volumes as well: add -v to `down`
```

- **`run_vdbb.sh` arguments:** anything after the size is passed straight to VectorDBBench, e.g. `--num-concurrency 1,5,10 --concurrency-duration 30`. VectorDBBench writes its results to `results/<Engine>/`.
- **Summary only:** `qd run --rm --no-deps bench python scripts/summarize.py` rebuilds `results/bench/summary.md`, the CSVs and the charts from the JSON files.
- **Git:** `datasets/` is git-ignored because it is several GB and fully re-creatable with step 2.

## Repository layout

```
docker-compose.qdrant.yml    Qdrant stack
docker-compose.pgvector.yml  PostgreSQL + pgvector stack
docker/                      bench image, shared bench service, Postgres init
run_benchmark.sh             one-command entry point (checks, data, both engines, report)
docs/                        study guide and the benchmark comparison
scripts/                     download, subsets, filters, bench.py, summarize.py, runners
results/bench/               our benchmark: per-build JSONs, summary.md, CSVs, charts/
results/<Engine>/            VectorDBBench result JSONs
logs/                        run logs kept for the report
datasets/                    raw data and generated subsets (git-ignored)
```
