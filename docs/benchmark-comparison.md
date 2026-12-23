# Qdrant vs pgvector: benchmark comparison

Qdrant v1.20.4 vs pgvector 1.0.0 (PostgreSQL 18), on real DBpedia OpenAI embeddings (1536 dimensions, cosine), at 1K, 10K, 100K and 500K vectors. Every number comes from `results/bench/` (JSON per run; tables and charts in `summary.html`).

## 1. Setup in one page

| | Qdrant | pgvector |
|---|---|---|
| Image | `qdrant/qdrant:v1.20.4` | `pgvector/pgvector:1.0.0-pg18` |
| Resources | 4 CPU, **4 GB RAM, no swap** | 4 CPU, **4 GB RAM, no swap** |
| Storage | on disk (Docker volume), memory tier `cached` (OS page cache) for vectors, graph, quantized data, payload index | on disk (Docker volume), `shared_buffers=1GB` + OS page cache |
| HNSW | m=16, ef_construct=200, ef_search=128 | m=16, ef_construction=200, ef_search=128 |
| Search | k=100, REST (as VectorDBBench) | k=100, binary prepared statements, `iterative_scan=relaxed_order` (as VectorDBBench) |
| Upload | batches of 100, 4 threads, indexing off during upload | batches of 100, `COPY BINARY`, 1 connection, `STORAGE PLAIN` |

**Flow per build (VectorDBBench's performance-case flow):**

1. Restart the database.
2. Upload.
3. Build the payload index, in the cases that have one.
4. Build HNSW and wait until it is fully indexed. For Qdrant that means no unindexed appendable segments and the old segments deleted.
5. Settle (pgvector: VACUUM ANALYZE + CHECKPOINT).
6. Concurrent search: 1, 5, 10 and 20 clients, 30 s each.
7. Serial search: each query set runs 4 times; the first run is dropped and the other 3 are averaged.

**Cases:**
- `full`: float32, no payload index.
- `full_pidx`: float32 plus a payload index on `label` (Qdrant integer index; pgvector btree).
- `sq_pidx`: scalar quantization plus the payload index.
  - Qdrant: int8, with rescoring.
  - pgvector: halfvec (fp16) HNSW, then a rerank on float32.
- `bq_pidx`: binary quantization plus the payload index.
  - Qdrant: binary, with rescoring.
  - pgvector: bit HNSW, then a rerank on float32.
- Both quantized cases oversample 3× (300 candidates) for k=100, the starting point Qdrant's docs suggest.

**Filters:** `label < p` matches exactly p% of rows, for p = 1, 10, 50 and 90. The label is a generated field; the vectors are real.

**Deviations, so the numbers are read correctly:**
- Each case is built once.
- At 500K, pgvector's four cases share one loaded table. A pgvector HNSW index doesn't depend on the btree, so `full_pidx` is the same table plus a btree, and `sq` and `bq` swap only the vector index. Their upload time and the `full`/`full_pidx` HNSW build time come from that single build.
- At 500K, pgvector's query sets use 300 queries × 2 runs (first dropped), to fit the time budget. Recall over 300 queries is still a solid estimate; its p99 is less precise.

## 2. Headline findings

1. **While the data fits in RAM (≤ 100K), pgvector answers unfiltered queries about 2× faster than Qdrant at the same recall.** At 100K: pgvector 4.9 ms vs Qdrant 10.0 ms with a payload index (6.3 ms without), recall@100 ≈ 0.97 for both. Part of the gap is client protocol: Qdrant over REST/JSON pays about 1.3 ms per query that pgvector's binary protocol does not (see Caveats).
2. **Once the data outgrows memory (500K, 4 GB limit), Qdrant wins clearly.**
   - pgvector stores each vector twice, in the heap and in the HNSW index: 7.8 GB on disk against Qdrant's 3.1 GB.
   - Under the same 4 GB limit, pgvector's unfiltered search falls to 27–79 ms (depending on the cache) with recall 0.958, against Qdrant's 10–11 ms with recall 0.984–0.988.
   - pgvector's HNSW build takes 101 min, against Qdrant's 26 min.
3. **Filtered search is where the two designs differ most.**
   - Qdrant with a payload index is fast and accurate at every selectivity: at 500K, 5–12 ms with recall ≥ 0.98.
   - pgvector relies on the planner. With a btree, a 1% filter is very fast (exact btree scan: 1.3 ms at 100K, 7.5 ms at 500K). At 10–50%, HNSW with iterative scan is its weak spot: 31 ms at 100K, about 1.1 s at 500K.
   - Without a btree at 500K, a 1% filter takes 3.8 s per query, with recall 0.77.
4. **A payload index is mandatory for Qdrant filtering.** Without one, a 10% filter drops recall to 0.38–0.39 at 100K and 500K: the graph search cannot route through non-matching points.
   - The price: the HNSW build takes about 1.7–2× longer (extra filter-aware links). Unfiltered queries also get slower: 10.0 vs 6.3 ms at 100K.
5. **Quantization strongly favours Qdrant.**
   - Binary quantization with 3× oversampling and rescoring makes Qdrant the fastest configuration overall: 2.8 ms at 100K, 3.6 ms at 500K.
   - It also cuts Qdrant's HNSW build 17–26× (122 s vs 3,196 s at 500K).
   - Scalar int8 gives recall 0.996–0.997 at about half the latency of float32.
   - In pgvector, quantization saves index size, but the rerank has to fetch 300 full vectors from the heap, so latency does not improve: halfvec is 2× *slower* than float32 at 100K.
6. **Write path:**
   - pgvector's `COPY` uploads faster: 6.9 vs 18.3 s at 100K, 82 vs 114 s at 500K.
   - pgvector also builds faster while the graph fits in `maintenance_work_mem`: 107 vs 285 s at 100K.
   - Past that point its build slows sharply: 6,064 s at 500K, against Qdrant's 1,534 s.
7. **Growth (10K → 500K, log-log slope):**
   - Upload grows about linearly (Qdrant 1.04–1.09, pgvector 1.26).
   - Qdrant's HNSW build grows like n·log n (1.1–1.3). pgvector's is super-linear (1.5–1.7), because the build spills to disk.
   - Query latency is sub-linear for Qdrant (0.1–0.3). pgvector's is 0.3–0.8, because of its jump at 500K once the data no longer fits in memory.

## 3. Load: upload, payload index and HNSW build

Seconds. Single build per case.

| Size | Upload Q / pg | Payload idx Q / pg | HNSW `full` Q / pg | HNSW `full_pidx` Q / pg | HNSW `sq` Q / pg | HNSW `bq` Q / pg |
|---|---|---|---|---|---|---|
| 1K | 0.3 / 0.1 | 0.07 / 0.00 | 1.0 / 0.5 | 1.0 / 0.5 | 0.5 / 0.5 | 0.5 / 0.3 |
| 10K | 1.9 / 0.6 | 0.15 / 0.01 | 20 / 6.8 | 23 / 7.1 | 2.0 / 5.6 | 1.5 / 1.4 |
| 100K | 18 / 6.9 | 0.42 / 4.1 | 285 / 107 | 495 / 104 | 48 / 84 | 17 / 20 |
| 500K | 114 / 82 | 4.8 / 1.8 | 1,534 / 6,064 | 3,196 / *same index* | 326 / 1,806 | 122 / 155 |

- **pgvector** builds the graph in parallel and in memory while it fits in `maintenance_work_mem` (1 GB).
  - At 500K the index holds 3.9 GB of vectors, so most of the build runs single-threaded against disk, at about 3K rows per minute.
  - That's the jump from 107 s to 6,064 s.
- **Qdrant** builds each segment's graph with up to 3 threads. Quantized vectors make that build much cheaper.
  - The payload index adds Qdrant's filter-aware links, roughly doubling the build.
  - In pgvector, a btree costs nothing extra for the HNSW index.

## 4. Disk footprint

MB, without WAL. Cases with a payload index.

| Size | Qdrant total | of which vectors / HNSW / payload idx / quantized | pgvector total | of which heap / HNSW / btree |
|---|---|---|---|---|
| 1K | 6 | 6 / 0.0 / 0.1 / – | 16 | 8 / 8 / 0.0 |
| 10K | 61 | 59 / 0.4 / 0.8 / – | 157 | 78 / 78 / 0.1 |
| 100K | 621 | 586 / 13 / 6.6 / – | 1,564 | 781 / 781 / 0.7 |
| 500K | 3,116 | 2,930 / 74 / 33 / – | 7,817 | 3,906 / 3,906 / 3.3 |
| 500K SQ | 3,850 | + 734 int8 | 5,864 | 3,906 heap + 1,953 halfvec index |
| 500K BQ | 3,214 | + 92 binary | 4,150 | 3,906 heap + 239 bit index |

- pgvector stores every vector twice. The heap holds one row per 8 KB page (`STORAGE PLAIN`), and the HNSW index holds full vectors.
- Qdrant's graph is stored compressed (74 MB for 500K points). Its quantized copies are additional data, alongside the original vectors.

## 5. Memory (4 GB limit, no swap)

- **≤ 10K:** both engines use well under 1 GB.
- **100K:** peak usage, page cache included, reaches the 4 GB limit for pgvector during the `full` HNSW build. About 2 GB of that is shared memory (`shared_buffers` plus the parallel build). Qdrant peaks at about 2–2.3 GB.
- **500K:** both engines fill the 4 GB limit with page cache during the build. The difference shows in what still fits afterwards:
  - **Qdrant:** 3.0 GB of vectors (+ 0.1 GB graph) mostly stays cached, so unfiltered queries take 10–11 ms.
  - **pgvector:** 7.8 GB of heap plus index cannot fit. Every query reads from disk: the 1% no-btree query set alone read about 1.7 TB from disk.
- **Cold start:** right after a restart, both engines are slow until the cache warms up. The first concurrency level at 500K: Qdrant 26 QPS (`full_pidx`), pgvector 3 QPS (`full`).

## 6. Unfiltered search

Average ms / recall@100 (serial, k=100).

| Size | Qdrant `full` | Qdrant `full_pidx` | pgvector `full` | pgvector `full_pidx` | pg plan |
|---|---|---|---|---|---|
| 1K | 3.5 / 1.000 | 3.6 / 1.000 | 0.9 / 1.000 | 0.9 / 1.000 | seqscan (exact) |
| 10K | 5.6 / 0.983 | 5.5 / 0.984 | 2.6 / 0.986 | 2.6 / 0.986 | HNSW |
| 100K | 6.3 / 0.964 | 10.0 / 0.976 | 4.7 / 0.970 | 4.9 / 0.970 | HNSW |
| 500K | 10.2 / 0.984 | 11.4 / 0.988 | 27.4 / 0.958 | 78.8 / 0.958 † | HNSW |

† At 500K, pgvector's `full` and `full_pidx` use the *same* HNSW index (one shared table). The difference between 27 and 79 ms is purely the page-cache state after the restart: the data no longer fits in 4 GB, so the latency depends on what happens to be cached.

Latency percentiles at 100K (`full_pidx`, ms):

| | avg | p50 | p75 | p95 | p99 |
|---|---|---|---|---|---|
| Qdrant | 10.0 | 9.9 | 10.1 | 10.7 | 11.7 |
| pgvector | 4.9 | 4.9 | 5.6 | 6.9 | 8.7 |

**Throughput with concurrent clients** (`full_pidx`, QPS at 1 / 5 / 10 / 20 clients):

| Size | Qdrant | pgvector |
|---|---|---|
| 1K | 292 / 1,168 / 1,454 / 1,570 | 1,099 / 4,092 / 2,969 / 2,935 |
| 100K | 100 / 422 / 406 / 399 | 189 / 618 / 525 / 494 |
| 500K | 26 / 138 / 134 / 134 | 1 / 79 / 31 / 69 |

- **Qdrant** throughput holds steady as clients are added, and keeps rising with binary quantization: 1,429 QPS at 20 clients for 100K.
- **pgvector** peaks at 5 clients and then drops, with p99 reaching 50–110 ms. That's process-per-connection contention on 4 CPUs. Levels above 5 clients are partly limited by this laptop (see Caveats).

## 7. Filtered search

Average ms / recall@100, by the share of rows the filter matches.

**100K**

| Filter | Qdrant, no payload idx | Qdrant + payload idx | pgvector, no btree | pgvector + btree | pg plan (+ btree) |
|---|---|---|---|---|---|
| 1% | 30.8 / 1.000 | 3.5 / 1.000 | 100.7 / 0.832 | 1.3 / 1.000 | btree (exact) |
| 10% | 3.9 / **0.378** | 7.6 / 0.984 | 30.4 / 0.985 | 31.4 / 0.985 | HNSW iterative |
| 50% | 5.7 / 0.893 | 9.8 / 0.966 | 8.5 / 0.981 | 8.5 / 0.981 | HNSW iterative |
| 90% | 7.2 / 0.958 | 10.1 / 0.974 | 4.6 / 0.967 | 4.6 / 0.967 | HNSW iterative |

**500K** (pgvector: 300 queries × 2 runs)

| Filter | Qdrant, no payload idx | Qdrant + payload idx | pgvector, no btree | pgvector + btree |
|---|---|---|---|---|
| 1% | 59.6 / 1.000 | 5.4 / 1.000 | **3,757 / 0.774** | 7.5 / 1.000 |
| 10% | 6.0 / **0.392** | 9.9 / 0.994 | 558 / 0.980 | **1,126 / 0.980** |
| 50% | 7.4 / 0.941 | 12.5 / 0.981 | 206 / 0.970 | 153 / 0.970 |
| 90% | 16.8 / 0.981 | 12.4 / 0.987 | 29.8 / 0.955 | 17.6 / 0.955 |

**What the tables show:**
- **Qdrant** (filterable HNSW plus a query planner):
  - With a payload index, latency is flat and recall high at every selectivity.
  - For very selective filters, the planner switches to exact search over the payload index (1%, recall 1.0).
  - Without a payload index, mid-selectivity filters break graph connectivity and recall collapses (0.38 at 10%).
- **pgvector** (PostgreSQL's cost-based planner):
  - It chooses between btree + sort (exact) and HNSW with iterative scan.
  - Iterative scan keeps fetching candidates until enough of them match the filter, up to `hnsw.max_scan_tuples` = 20,000.
  - At 1% without a btree it hits that limit, which is why recall drops to 0.77–0.83.
  - At 10% it has to scan about 10× the candidates, which is why 10% is its slowest filter with a btree.
  - On a disk-bound table, every extra candidate is a disk read, so this gets much worse at 500K.

## 8. Quantization with oversampling and rescoring

Unfiltered, average ms / recall@100. Both quantized variants oversample 3× and rerank on float32.

| Size | Qdrant float32 (+pidx) | Qdrant SQ int8 | Qdrant BQ | pgvector float32 (+btree) | pgvector halfvec | pgvector bit |
|---|---|---|---|---|---|---|
| 10K | 5.5 / 0.984 | 4.4 / 0.998 | 2.5 / 0.930 | 2.6 / 0.986 | 6.0 / 0.999 | 2.5 / 0.930 |
| 100K | 10.0 / 0.976 | 4.8 / 0.996 | 2.8 / 0.909 | 4.9 / 0.970 | 9.3 / 0.995 | 4.7 / 0.909 |
| 500K | 11.4 / 0.988 | 13.2 / 0.997 | 3.6 / 0.979 | 27–79 / 0.958 † | 57.5 / 0.992 | 7.9 / 0.895 |

- **Recall above float32.** The quantized cases can beat float32 on recall because they consider 300 candidates against `ef_search` = 128. This is the oversampling effect, not better precision.
- **Binary quantization** gives identical recall on both engines at 10K and 100K (0.930 and 0.909). Both rerank the same 300 Hamming neighbours, so the HNSW results agree.
- **pgvector halfvec at 500K** gets recall 0.992 but takes 57.5 ms. Its 1.95 GB index plus the reranked heap rows no longer fit in the 4 GB limit. Qdrant's int8 case reaches recall 0.997 at 13.2 ms.
- **pgvector BQ at 500K** is its fastest configuration (7.9 ms, 4.2 GB on disk). Its index is small enough to cache, and only the 300 reranked heap rows come from disk. Its recall stays at 0.895, while Qdrant's reaches 0.979 at 3.6 ms.
- **At 500K, Qdrant BQ recall rises to 0.979.** Likely reason: the collection has 4 segments there, against 2 below 500K. Oversampling applies per segment, so more candidates get rescored.
- **Qdrant SQ at 500K** shows a heavy tail (p99 104 ms). Original vectors plus the int8 copy, 3.7 GB, compete for the 4 GB page cache during rescoring.
- **pgvector halfvec is slower than float32 here.** The fp16 index is only half the size, and the rerank fetches 300 heap rows per query.

## 9. Growth with data size (linear or worse?)

Log-log slope from 10K to 500K: 1 means linear growth, below 1 sub-linear, above 1 super-linear.

| | Upload | HNSW build | Avg latency (unfiltered) |
|---|---|---|---|
| Qdrant `full` | 1.04 | 1.11 | 0.15 |
| Qdrant `full_pidx` | 1.09 | 1.27 | 0.19 |
| Qdrant `sq_pidx` | 1.05 | 1.30 | 0.27 |
| Qdrant `bq_pidx` | 1.04 | 1.12 | 0.09 |
| pgvector `full` | 1.26 | 1.70 | 0.58 |
| pgvector `full_pidx` | 1.26 | 1.69 | 0.83 |
| pgvector `sq_pidx` | 1.25 | 1.46 | 0.55 |
| pgvector `bq_pidx` | 1.27 | 1.20 | 0.29 |

pgvector's slopes include its 500K jump, where the data stops fitting in memory. Its slopes between 10K and 100K alone are close to Qdrant's.

- **Upload** grows linearly for Qdrant (slope 1.04–1.09). For pgvector it's slightly super-linear (1.26), because the 500K load also pays for WAL and checkpoints under memory pressure.
- **HNSW build** grows slightly faster than linear for Qdrant (n·log n, slope 1.1–1.3). For pgvector the growth is clearly super-linear (1.5–1.7), because the build spills out of `maintenance_work_mem` at 500K. Binary quantization keeps pgvector's index small enough to stay near linear (1.20).
- **Query latency** grows logarithmically, as HNSW should, until the working set leaves RAM.
  - Qdrant's latency slope is 0.1–0.3, because its data still fits at 500K.
  - pgvector's is 0.3–0.8: its doubled storage makes latency jump at 500K, except with the small bit index.

## 10. Where each engine is good or bad

**Qdrant is good at:**
- Datasets near or above RAM: one copy of the vectors, a compressed graph, and quantized copies that stay in memory.
- Filtered search at any selectivity, *with a payload index*.
- Quantization: binary quantization with rescoring is the fastest configuration measured here, and it builds the index 10–25× faster.
- Throughput under many concurrent clients.

**Qdrant is bad at:**
- Filtering on a field without a payload index (recall collapses).
- Build time when there is a payload index and no quantization (2× longer).
- Small-data latency over REST (about 1.3 ms protocol floor).

**pgvector is good at:**
- Small and medium datasets that fit in memory: lowest latency, fast `COPY` upload, fast parallel index build.
- Very selective filters with a btree (exact and sub-millisecond, like an ordinary SQL query).
- Everything else Postgres offers: SQL, joins, transactions, one system to operate.

**pgvector is bad at:**
- Datasets larger than RAM. Vectors are stored twice, and the index build spills to disk and goes single-threaded.
- Mid-selectivity filters (about 10%) that force a long iterative scan.
- Filters without a btree on large tables (seconds per query, and recall drops).
- Quantization: it shrinks the index but doesn't reduce latency, because of heap reranking.

## 11. Caveats

- **Protocol:**
  - Qdrant is queried over REST/JSON, as VectorDBBench does it; pgvector over binary prepared statements.
  - Qdrant's latency floor is about 1.3 ms; pgvector's is about 0.1 ms. That dominates at 1K and is about 20–35% of Qdrant's latency at 100K.
  - gRPC would narrow the gap. In a probe at 100K it saved about 0.6 ms per query.
- **Hardware:**
  - This is a MacBook (M1, Docker VM with 8 CPUs).
  - Each DB is capped at 4 CPUs and 4 GB, and the Python benchmark client at 4 CPUs.
  - Concurrency levels above 5 clients are partly limited by the client and host.
- **Repetitions:**
  - Each case is built once, so load times are single measurements; repeated runs varied by up to about 20%.
  - Query sets ran 4 times with the first dropped. pgvector at 500K: 300 queries × 2 runs (time budget).
- **pgvector 500K shares one table:** the four cases share one loaded table. This is valid for pgvector, whose HNSW index doesn't depend on the btree. The `full_pidx` index is therefore the same as `full`.
- **Cache state:** at 500K, pgvector's results depend strongly on what is in the page cache. Its first, colder attempt measured 65 ms unfiltered; the reported, warmer run measured 27 ms.
- **1K is effectively brute force for both engines.** pgvector uses seqscan, and Qdrant is below its full-scan threshold, so 1K results mostly measure overhead.
- **pgvector query plans** come from `EXPLAIN` of the first query. The timed queries are prepared statements and may use a generic plan.
- **pgvector recall@10** is slightly understated with `relaxed_order` (results can come back out of order). Recall@100 is unaffected.
- **Filters:** the filter field is generated (exact selectivity); the vectors are real. Real metadata is often correlated with the vectors, and that can change filtered results.

## 12. Cross-check with VectorDBBench

To validate our script, we also ran VectorDBBench 2.0.0 itself (`scripts/run_vdbb.sh`) at 1K, 10K and 100K, on both engines, with the same data, HNSW parameters, 4 GB limits and concurrency levels (1/5/10/20 × 30 s).
- VectorDBBench's Qdrant client creates an integer payload index on `id` before loading, so it matches our `full_pidx` case.
- Its pgvector client adds no extra index, so it matches our `full`.

The table is generated by `scripts/vdbb_compare.py` into `results/vdbb_crosscheck.md`. The raw files are in `results/QdrantLocal/` and `results/PgVector/`.

| Engine | Size | Source | Insert s | Optimize s | Recall@100 | p50 ms | p95 ms | p99 ms | QPS 1 / 5 / 10 / 20 clients |
|---|---|---|---|---|---|---|---|---|---|
| qdrant | 1k | VectorDBBench | 16.3 | 5.1 | 1.0000 | 3.70 | 7.90 | 14.50 | 271 / 1,030 / 1,215 / 717 |
| qdrant | 1k | ours (full_pidx) | 0.3 | 1.0 | 1.0000 | 3.46 | 4.08 | 5.12 | 292 / 1,168 / 1,454 / 1,570 |
| qdrant | 10k | VectorDBBench | 7.1 | 25.1 | 0.9843 | 6.10 | 7.60 | 10.60 | 168 / 593 / 659 / 536 |
| qdrant | 10k | ours (full_pidx) | 2.0 | 22.7 | 0.9838 | 5.55 | 6.19 | 6.50 | 171 / 536 / 712 / 768 |
| qdrant | 100k | VectorDBBench | 30.7 | 511.7 | 0.9761 | 10.30 | 12.80 | 28.50 | 88 / 390 / 376 / 285 |
| qdrant | 100k | ours (full_pidx) | 19.5 | 495.1 | 0.9760 | 9.90 | 10.74 | 11.72 | 100 / 422 / 406 / 399 |
| pgvector | 1k | VectorDBBench | 2.1 | 0.7 | 1.0000 | 1.00 | 1.30 | 1.80 | 987 / 2,345 / 2,728 / 2,726 |
| pgvector | 1k | ours (full) | 0.1 | 0.5 | 1.0000 | 0.89 | 1.02 | 1.23 | 1,107 / 4,130 / 2,902 / 3,005 |
| pgvector | 10k | VectorDBBench | 3.5 | 8.2 | 0.9863 | 3.00 | 4.00 | 5.00 | 336 / 1,117 / 819 / 701 |
| pgvector | 10k | ours (full) | 0.6 | 6.8 | 0.9864 | 2.58 | 3.24 | 3.77 | 368 / 1,186 / 852 / 830 |
| pgvector | 100k | VectorDBBench | 18.8 | 142.8 | 0.9699 | 7.20 | 17.70 | 30.00 | 166 / 472 / 443 / 415 |
| pgvector | 100k | ours (full) | 6.9 | 107.3 | 0.9696 | 4.67 | 6.34 | 7.59 | 195 / 703 / 529 / 481 |

**How to read it:**
- **Recall agrees to within 0.002 everywhere:** Qdrant 100K 0.9761 vs 0.9760, pgvector 100K 0.9699 vs 0.9696. Both scripts build and query the same indexes.
- **Index build time agrees:** Qdrant 100K 512 vs 495 s, pgvector 143 vs 107 s.
  - VectorDBBench polls the build every 5 s, and its pgvector optimize step also sets parallel-build parameters per session.
- **VectorDBBench's insert time is longer.** It includes its own dataset loading and batching overhead. For Qdrant it also includes indexing that starts during the insert, because VectorDBBench re-enables indexing at the end of each batch call. Our split between upload and index build is the cleaner one.
- **VectorDBBench's latency and QPS are 5–40% worse**, with a much heavier p99: Qdrant 100K p99 28.5 vs 11.7 ms.
  - Its client converts each query to a Python list and runs serial and concurrent searches in separate processes.
  - Ours keeps the queries in NumPy and reuses one client.
- **The engine ranking and every trend are the same in both tools:** pgvector faster at ≤ 100K in memory, Qdrant flatter under concurrency.


## 13. Execution environment and run configuration

### 13.1 Machine

| | |
|---|---|
| Host | MacBook Pro (`MacBookPro17,1`), Apple M1 |
| CPU | 8 cores: 4 performance + 4 efficiency |
| RAM | 16 GB |
| Disk | internal SSD (Apple Fabric), APFS |
| OS | macOS 27.2.1 (build 26B131), on AC power, kept awake with `caffeinate` during long runs |
| Docker | Docker Desktop, client/engine 29.8.1 |
| Docker VM | LinuxKit kernel 7.0.14, 8 vCPUs, 11.7 GiB RAM, 4 GiB swap, cgroup v2, overlay2 storage |

### 13.2 Containers and limits

Only one database stack ran at a time. Each run used either `docker-compose.qdrant.yml` or `docker-compose.pgvector.yml`.

| Container | Image | CPU | Memory | Swap |
|---|---|---|---|---|
| Qdrant | `qdrant/qdrant:v1.20.4` (`sha256:ba94fec75f20…`) | 4 | 4 GB | none (`memswap_limit` = 4 GB) |
| PostgreSQL + pgvector | `pgvector/pgvector:1.0.0-pg18`: PostgreSQL 18.7 (Debian 18.7-1.pgdg13+5), pgvector 1.0.0 (`sha256:5cd38f31c8a5…`) | 4 | 4 GB | none (`memswap_limit` = 4 GB) |
| Benchmark client | `qdrant-vs-pgvector-bench` (built from `docker/bench/Dockerfile`) | 4 | 4 GB | default |

- **Data storage:** named Docker volumes (`bench-qdrant_qdrant_storage`, `bench-pgvector_pgvector_data`) on the VM's disk.
- **Client mounts:**
  - The project folder at `/work`.
  - The Docker socket, used for memory sampling and restarting the database.
  - For Qdrant, the storage volume read-only, used to measure sizes on disk.

### 13.3 Database configuration

**Qdrant** runs with its defaults except for the settings below.

- **Server:** `QDRANT__TELEMETRY_DISABLED=true`.
- **Collection:**
  - `size=1536`, `distance=Cosine`.
  - `memory=cached` on the vectors, the HNSW graph, the quantized vectors and the payload index.
  - `hnsw_config: m=16, ef_construct=200` (`full_scan_threshold` 10,000 KB, `max_indexing_threads` 0 = auto, `payload_m` = m).
  - `optimizers_config: indexing_threshold=0` during upload, then 100 (KB) to start indexing. Other optimizer settings are defaults (`default_segment_number` auto).
- **Resulting segments:** 2 at 1K–100K, 4 at 500K.
- **Quantization:**
  - SQ: `scalar int8, quantile=0.99`.
  - BQ: `binary` (default encoding).
- **Search:** `hnsw_ef=128`, `exact=false`.
  - Quantized cases add `rescore=true, oversampling=3.0`.
  - `with_payload=false`, `with_vectors=false`, `limit=100`.
- **Payload index:** `integer`, with `lookup=true`, `range=true`.

**PostgreSQL** server settings, from `docker-compose.pgvector.yml`:

| Setting | Value |
|---|---|
| `shared_buffers` | 1GB |
| `effective_cache_size` | 3GB |
| `maintenance_work_mem` | 1GB |
| `max_parallel_maintenance_workers` | 3 |
| `max_parallel_workers` | 4 |
| `work_mem` | 64MB |
| `max_connections` | 200 |
| `shm_size` (container) | 2g |

- **Table:** `items (id bigint, label int, embedding vector(1536))`, with the embedding column set to `STORAGE PLAIN`. There is no primary key.
- **HNSW index**, per case:
  - `full`: `USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=200)`.
  - SQ: `USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)`.
  - BQ: `USING hnsw ((binary_quantize(embedding)::bit(1536)) bit_hamming_ops)`.
- **Btree:** `CREATE INDEX items_label_idx ON items (label)`.
- **Session settings:** `hnsw.ef_search=128` and `hnsw.iterative_scan=relaxed_order`. `hnsw.max_scan_tuples` stays at its default of 20,000.
- **Query, float32:** `SELECT id FROM items [WHERE label < p] ORDER BY embedding <=> $q LIMIT 100`.
- **Query, quantized:** an inner `ORDER BY <quantized distance> LIMIT 300`, then an outer `ORDER BY embedding <=> $q LIMIT 100`.
- **Statements:** prepared, with binary parameters.
- **After the build:** `VACUUM (ANALYZE) items; CHECKPOINT;` and `ALTER TABLE items SET (autovacuum_enabled=false)`.

### 13.4 Benchmark client

- **Software:**
  - Python 3.12.16.
  - qdrant-client 1.20.0, over REST on port 6333.
  - psycopg 3.3.8 (binary) and pgvector-python 0.5.1.
  - numpy 2.5.4, pyarrow 26.0.1, pandas 3.1.1, matplotlib 3.11.2.
  - vectordb-bench 2.0.0, used for the cross-check.
- **Upload:**
  - Batches of 100 points read from `train.parquet`.
  - Qdrant: `upsert(wait=true)` on 4 threads, with at most 8 batches in flight.
  - pgvector: one `COPY … FROM STDIN (FORMAT BINARY)` per batch, each in its own transaction, on one connection.
- **Serial search:** one client sends the 1,000 test queries in order; one pass is one run.
- **Concurrent search:** N forked processes, each with its own client. Each starts at a random query and loops for 30 s; QPS = total queries ÷ elapsed time.

### 13.5 Run parameters by size

| Size | Vectors | Builds per case | Test queries | Serial runs per query set (first dropped) | Concurrency | Notes |
|---|---|---|---|---|---|---|
| 1K | 1,000 | 1 | 1,000 | 4 | 1/5/10/20 × 30 s | |
| 10K | 10,000 | 1 | 1,000 | 4 | 1/5/10/20 × 30 s | |
| 100K | 100,000 | 1 | 1,000 | 4 | 1/5/10/20 × 30 s | |
| 500K | 500,000 | 1 | 1,000 (Qdrant) / 300 (pgvector) | 4 (Qdrant) / 2 (pgvector) | 1/5/10/20 × 30 s | See note below |

**pgvector at 500K** used a single table for all four cases:
- It was loaded once (upload 81.9 s, `full` HNSW build 6,063.5 s), then run with `--reuse 81.9 6063.5 --queries 300 --runs 2`.
- `full_pidx` added the btree to that table.
- `sq_pidx` and `bq_pidx` each replaced the HNSW index.

**Fixed parameters for every run:** k=100, m=16, ef_construct=200, ef_search=128, oversampling 3.0 for the quantized cases, and filters `label < {1, 10, 50, 90}`.

### 13.6 How each metric is measured

| Metric | Method |
|---|---|
| Upload time | wall-clock time from the first batch until the last one is acknowledged |
| Payload index time | `create_payload_index(wait=true)` / `CREATE INDEX … (label)` |
| HNSW build time | Qdrant: from enabling indexing until every point is in an indexed segment and the optimizers are idle (polled every 0.5 s; time taken at the first poll of 3 consecutive successes). pgvector: the duration of `CREATE INDEX` |
| Readiness | checked before searching and again after the concurrent stage; a build fails if it is not fully indexed |
| Latency | measured in the client with `perf_counter` around each call (includes the network round trip and serialization); avg, p50, p75, p95 and p99 over all queries of a run |
| Recall@k | \|returned ∩ exact top-k\| ÷ min(k, number of matching rows), against brute-force ground truth over the same subset and filter |
| QPS | serial: queries ÷ run time; concurrent: total ÷ 30 s |
| Memory | Docker stats API on the DB container every 0.5 s and at every phase boundary. Reported: `used` (as `docker stats` shows it, without inactive page cache) and `usage` (including page cache); peak per phase |
| Disk | Qdrant: bytes allocated in the collection folder (`st_blocks`), split by component, without WAL. pgvector: `pg_relation_size` for the heap and each index |
| pgvector plan | `EXPLAIN` of query 0 for each query set: whether it uses HNSW, the btree, or a seq scan |

### 13.7 Timeline

| When (CET) | What |
|---|---|
| 22 Dec 19:30 | Final code for 1K–100K (commit `65598d7`) |
| 19:33 – 21:29 | 1K, 10K, 100K, Qdrant then pgvector at each size |
| 21:34 – 21:38 | 1M attempt stopped (client ran out of memory, then fixed); 1M replaced by 500K |
| 22:14 – 23:36 | Qdrant 500K, all four cases |
| 23:40 – 03:15 | pgvector 500K `full` loaded and built (6,064 s), then its queries ran until the time budget forced a change |
| 23 Dec 03:18 – 05:27 | pgvector 500K: all four cases on the shared table, 300 queries × 2 runs |
| 05:34 – 06:05 | VectorDBBench cross-check, 1K–100K, both engines |

### 13.8 Commands

```bash
# data (once)
qd run --rm --no-deps bench python scripts/download_dataset.py
qd run --rm --no-deps bench python scripts/make_subsets.py              # 1k 10k 100k 500k
qd run --rm --no-deps bench python scripts/make_filters.py

# our benchmark (1K–500K, both engines, one stack at a time)
scripts/run_all.sh 1k 10k 100k 500k
#   pgvector 500K as actually run (time budget):
pg run --rm bench python scripts/bench.py pgvector 500k --reuse 81.9 6063.5 --queries 300 --runs 2

# VectorDBBench cross-check
qd run --rm bench scripts/run_vdbb.sh qdrant   <1k|10k|100k>
pg run --rm bench scripts/run_vdbb.sh pgvector <1k|10k|100k>

# tables, charts, cross-check
qd run --rm --no-deps bench python scripts/summarize.py
python3 scripts/vdbb_compare.py
```
