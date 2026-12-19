# Qdrant: From Basics to Internals — Study Guide

This guide takes Qdrant from its data model up to its storage engine. Its goal is to prepare part 2 of the presentation and to predict where Qdrant should beat or lose to pgvector in our benchmark.

- **Sections 1–3** are the basics: what Qdrant is, how data is stored, and what approximate search means.
- **Sections 4–8** are the internals: HNSW, filtering, segments and optimizers, advanced features, and distributed mode.
- **Sections 9–12** turn that into practice: strong and weak cases, tuning knobs, hypotheses for our benchmark, and a slide plan.

Comment anywhere a point is unclear, wrong for our use case, or worth a slide. Facts follow Qdrant 1.20.4 and pgvector 1.0.0 on PostgreSQL 18, the versions in our Docker setup.

## 1. What Qdrant is

Qdrant is an open-source database built only for vector search, written in Rust and served over REST (port 6333) and gRPC (port 6334). Every design choice serves one query: “find the points whose vectors are closest to this one, among those whose payload matches this filter”.

That makes it the opposite of pgvector, which adds a vector type and indexes to a general relational database.

| Aspect | Qdrant | pgvector |
| --- | --- | --- |
| Kind of system | Dedicated vector DBMS | Extension inside PostgreSQL |
| Storage engine | Own segments, WAL and mmap files | PostgreSQL heap pages, WAL and buffer pool |
| Vector index | HNSW, filter-aware | HNSW or IVFFlat, as Postgres index access methods |
| Filtering | Payload indexes fed into the HNSW search | SQL `WHERE` plus B-tree/GIN indexes, planned by the Postgres optimizer |
| Query language | REST/gRPC JSON API (Query API) | SQL |
| Transactions and joins | None; single-point operations are atomic | Full ACID, joins, aggregates |
| Scale-out | Built-in sharding and replication (Raft) | Postgres replication; sharding needs extra tools (e.g. Citus) |

The central trade-off for the presentation: Qdrant gives up SQL, joins and transactions to get a storage layout, index and planner tuned for vector search.

## 2. Core data model

A Qdrant **collection** is a set of **points**, and each point is an ID, one or more vectors, and an optional JSON payload. Every vector in a collection has a fixed size and a distance metric, set when the collection is created.

| Concept | What it is | Relational analogy |
| --- | --- | --- |
| Collection | Named set of points with one vector config | Table |
| Point | ID + vector(s) + payload | Row |
| Point ID | 64-bit unsigned integer or UUID | Primary key |
| Dense vector | Fixed-length float array, e.g. 1536 floats | A `vector(1536)` column |
| Named vectors | Several vectors per point, each with its own size and metric (e.g. `title`, `image`) | Several vector columns |
| Sparse vector | Index→weight pairs, mostly zeros (BM25, SPLADE) | No direct equivalent |
| Multivector | A matrix of vectors per point (ColBERT token embeddings) | No direct equivalent |
| Payload | Free-form JSON: strings, numbers, arrays, geo points, dates | Other columns, but schemaless |
| Payload index | Index on one payload field, created explicitly | B-tree or GIN index |

**Distance metrics:**

- **Cosine:** angle between vectors. Qdrant normalises vectors on insert and then uses dot product, so cosine costs the same as dot.
- **Dot:** inner product; higher means more similar.
- **Euclid:** straight-line (L2) distance.
- **Manhattan:** L1 distance (since v1.7).

Our DBpedia-OpenAI vectors are already unit length, so cosine and dot give identical rankings.

**Basic operations:** upsert (insert or overwrite by ID), delete by ID or by filter, set/overwrite payload, retrieve by ID, scroll (page through points with a filter), count, and query (similarity search). Every write goes through the write-ahead log first, so it is durable once acknowledged.

## 3. Vector search fundamentals

Exact nearest-neighbour search compares the query with every stored vector, so its cost grows linearly with the data. Approximate search (ANN) visits only a small part of the data and accepts missing a few true neighbours.

**Cost of exact search:** one query costs n × d multiply-adds. On our largest subset that is 975,000 × 1536 ≈ 1.5 billion operations per query. Our ground-truth script did exactly this, for 1,000 queries in about 70 seconds on the M1.

**Recall** measures how much the approximation loses:

```latex
\text{recall@}k = \frac{|\,\text{ANN top-}k \cap \text{exact top-}k\,|}{k}
```

Every ANN index trades recall against speed through a search-time parameter. A fair comparison therefore reports QPS *at the same recall*, never QPS alone.

**Why trees and hashing fail in high dimensions:** in 1536 dimensions, distances between random points concentrate around the same value (the curse of dimensionality). Space-partitioning trees such as k-d trees then end up checking almost every branch, so they decay into brute force. Graph indexes like HNSW avoid this by following links between nearby points instead of partitioning space.

**Main ANN index families:**

| Family | Idea | Used by |
| --- | --- | --- |
| Graph (HNSW) | Greedy walk over a proximity graph | Qdrant, pgvector `hnsw` |
| Clustering (IVF) | Search only the nearest clusters | pgvector `ivfflat` |
| Quantization (PQ, binary) | Compare compressed codes, rescore the best | Qdrant quantization, combined with HNSW |
| Disk graph (DiskANN/Vamana) | Graph laid out for SSD reads | pgvectorscale, Milvus |

## 4. HNSW: the vector index

HNSW (Hierarchical Navigable Small World, Malkov & Yashunin 2016) is a layered graph: a few long-range links at the top, dense short-range links at the bottom. A search drops greedily from the top layer to layer 0, then explores the best `ef` candidates there. Both Qdrant and pgvector use it, so differences between them come from *around* the graph, not from the algorithm.

**How it is built:**

1. Each new point draws a random top layer; the chance of reaching each higher layer falls exponentially, so upper layers hold few points.
2. From the entry point, the insert walks greedily down to the point’s top layer.
3. On each layer from there down, it searches `ef_construct` candidates and links the point to its best `m` neighbours (`2m` on layer 0), with a heuristic that prefers neighbours in different directions.

**How a query runs:**

1. Start at the single entry point on the top layer.
2. On each upper layer, move to whichever neighbour is closer to the query, until none is.
3. On layer 0, keep a candidate list of size `ef` and expand the best one until the list stops improving; return the top `k`.

![HNSW search · three layers](img/qdrant-hnsw-layers.png)

Upper layers make long jumps across the data; layer 0 holds every point and does the fine search with `ef` candidates.

**The three parameters:**

| Parameter | Qdrant default | Raising it | Our benchmark |
| --- | --- | --- | --- |
| `m` (links per node) | 16 | Higher recall, more memory, slower build | 16 |
| `ef_construct` (build beam width) | 100 | Better graph, slower build | 200 |
| `hnsw_ef` (search beam width) | `ef_construct` if unset | Higher recall, slower query | 128 |

**Costs on our data:** the links take about n × 2m × 4 bytes on layer 0, so roughly 125 MB for 975K points. The vectors themselves take 975K × 1536 × 4 bytes ≈ 6 GB. Memory is therefore driven by vectors, not by the graph — which is why quantization (section 7) matters more than `m`.

**What is specific to Qdrant:**

- **One graph per segment, not per collection.** A query searches every segment’s graph and merges the results, so many small segments cost more than a few large ones.
- **Small segments get no graph.** A segment is indexed only after it exceeds `indexing_threshold` (10,000 KB). One of our vectors is 6 KB, so that is about 1,700 points: our 1K subset may be served by plain brute force.
- **Filters are part of the graph** (section 5), not applied afterwards.

## 5. Filtering: payload indexes and the query planner

Filtered vector search is Qdrant’s main design target: it checks the filter *during* the graph walk instead of before or after it. This is the feature most likely to separate it from pgvector in a benchmark.

**Why the naive approaches fail:**

- **Post-filtering** (run HNSW, then drop non-matching results): with a selective filter, most of the top `ef` candidates are dropped, so the query returns fewer than `k` results or must over-fetch heavily.
- **Pre-filtering** (find matching points, then brute-force them): exact and fast when few points match, but becomes a full scan when many match.
- **Filtering inside plain HNSW** (skip non-matching nodes during the walk): when the filter keeps only a small share of nodes, the graph breaks into disconnected islands and the walk gets stuck.

The last failure has a precise threshold from percolation theory. In a random graph with average degree ⟨k⟩, the graph fragments once the kept fraction of nodes falls below about 1/⟨k⟩. Larger `m` pushes this threshold down but cannot remove it.

**Qdrant’s three tools:**

1. **Payload indexes** on the filtered fields: `keyword`, `integer`, `float`, `bool`, `geo`, `datetime`, `uuid` and full-text `text`. They answer “which points match?” and estimate how many.
2. **Filterable HNSW:** for each indexed payload value, Qdrant adds extra links (controlled by `payload_m`) so the sub-graph of points sharing that value stays connected. These links are only built if the payload index exists *before* the data is indexed.
3. **ACORN** (since v1.16): during the walk it also explores neighbours of neighbours, which keeps the search connected under selective filters that the extra links do not cover (e.g. combinations of conditions).

**The query planner** runs per segment and uses the payload index’s cardinality estimate to choose a strategy:

| Estimated matching points | Strategy |
| --- | --- |
| Few (below `full_scan_threshold`, 10,000 KB of vectors) | Read the matching IDs from the payload index and score them exactly |
| Many, filter covered by extra links | Filterable HNSW walk |
| Many, but selective or a combined filter | HNSW walk with ACORN, if enabled |
| No filter | Plain HNSW walk |

**Multitenancy** is a special case: marking a field `is_tenant` makes Qdrant store each tenant’s points together on disk and build per-tenant graph links, so one collection can serve thousands of customers.

**pgvector’s equivalent:** the PostgreSQL planner chooses between the HNSW index (filtering after the walk) and a B-tree index plus exact sort. Since pgvector 1.0.0, iterative index scans are on by default (`hnsw.iterative_scan = strict_order`): the HNSW scan keeps walking until enough rows pass the `WHERE` clause, up to `hnsw.max_scan_tuples` (20,000). That fixes too-few results, but the filter is still checked after each step rather than built into the graph, so selective filters cost extra graph steps.

## 6. Storage internals: segments, WAL and optimizers

Qdrant stores each collection as a set of **segments**: small, self-contained mini-databases that are written fast while mutable and indexed in the background once sealed. This log-structured design is the key to how Qdrant handles writes, and it differs fundamentally from PostgreSQL’s in-place heap pages.

![Qdrant write and read paths · one shard](img/qdrant-storage-paths.png)

A write is durable once it is in the WAL and an appendable segment; indexing happens later, and every query searches all segments of the shard.

**Hierarchy:** collection → shards (one per node by default) → segments. Each segment holds its own:

- **Vector storage:** the raw vectors, in a memory-mapped file.
- **Payload storage:** the JSON payloads, in Gridstore, Qdrant’s own key-value store.
- **Vector index:** the segment’s HNSW graph, once it is big enough.
- **Payload indexes:** one per indexed field.
- **ID tracker:** maps external point IDs to internal offsets, and tracks each point’s version.

**Two kinds of segment:**

| Segment | Accepts | Vector index | Role |
| --- | --- | --- | --- |
| Appendable | Insert, update, delete, search | None (brute force) | Absorbs new writes quickly |
| Non-appendable | Search, delete (a tombstone flag) | HNSW | Serves most of the data efficiently |

An update to a point in a sealed segment is copy-on-write: the old copy is flagged deleted and the new version goes to an appendable segment.

**Write path:**

1. The request is appended to the **write-ahead log (WAL)** and gets a sequential version number.
2. It is applied to an appendable segment. With `wait=true` the client gets its answer only after this step.
3. Later, background optimizers reshape segments without blocking reads or writes.

On restart, Qdrant replays the WAL. Each point remembers the version that last changed it, so replayed operations older than that are ignored and recovery is idempotent.

**The optimizers:**

| Optimizer | Trigger | What it does |
| --- | --- | --- |
| Indexing | Segment above `indexing_threshold` (10,000 KB) | Builds HNSW and payload indexes; seals the segment |
| Vacuum | Share of deleted points above `deleted_threshold` (0.2 in the sample config) in a segment of at least `vacuum_min_vector_number` points | Rewrites the segment without tombstones |
| Merge | More segments than `default_segment_number` (derived from CPU count) | Merges the smallest segments, up to `max_segment_size` |
| Config mismatch | Segment built with old HNSW, quantization or storage settings | Rebuilds it with the current config |

During an optimization, the old segment stays readable behind a **proxy segment** that captures new writes; the finished segment is then swapped in atomically.

**Memory tiers (v1.20):** vectors always live in a memory-mapped file, kept either **cached** (default: preloaded into the OS page cache, needs enough RAM) or **cold** (read from disk on demand). Payloads use the same two tiers, with cold as default. The HNSW graph and quantized vectors can also be marked cold.

**Read path:** the query goes to every shard → every segment in parallel → each segment’s planner picks a strategy (section 5) → each returns its local top-k → Qdrant merges them, optionally rescores with full-precision vectors, then fetches payloads for the winners only.

**Consequences for benchmarking:**

- **Searches right after a bulk load are slow**, because new data sits in unindexed appendable segments. VectorDBBench therefore waits for the optimizers (its `optimize_duration`) before searching.
- **Deletes and updates leave tombstones** that slow searches until vacuum runs.
- **Total load time = insert time + indexing time**, and both should be reported.

## 7. Advanced features

Qdrant’s advanced features fall into two groups: **quantization**, which cuts memory and speeds up search, and **the Query API**, which combines several searches into one request.

### 7.1 Quantization

Quantization keeps a compressed copy of every vector in RAM, searches with it, and then rescores the best candidates with the original float32 vectors. Our 975K vectors take about 6 GB as float32; compression decides whether they fit in RAM.

| Method | Compression | Our 975K vectors | Since |
| --- | --- | --- | --- |
| None (float32) | 1× | ≈ 6 GB | — |
| Scalar (float32 → int8) | 4× | ≈ 1.5 GB | v1.1 |
| TurboQuant | 4× to 32× (default 4-bit = 8×) | ≈ 0.75 GB at 4-bit | v1.18 |
| Binary, 2-bit / 1.5-bit | 16× / ≈ 21× | ≈ 375 / 285 MB | v1.15 |
| Binary, 1-bit | 32× | ≈ 190 MB | v1.5 |
| Product (PQ) | up to 64× | ≈ 95 MB | v1.2 |

**Oversampling and rescoring** recover the lost accuracy. With `oversampling: 3` and `limit: 10`, Qdrant takes the 30 best candidates by compressed score, rescores them with the full vectors (which may be on disk) and returns the top 10. Qdrant’s docs suggest 3× with rescoring as a starting point.

**Asymmetric quantization:** only the stored vectors are compressed; the query stays in higher precision. This improves accuracy at no memory cost.

**When each fits:**

- **Scalar:** the safe default; Qdrant reports error usually below 1%.
- **Binary:** best for high-dimensional embeddings like our 1536-d OpenAI vectors. Qdrant reports up to 40× speed-up, and recall 0.9966 on 3072-d vectors with 3× oversampling.
- **Product:** maximum compression, but the lowest accuracy and slower to build.

### 7.2 Query API, hybrid search and multivectors

The Query API (since v1.10) lets one request run several **prefetch** searches and then combine or re-rank their results. That enables:

- **Hybrid search:** prefetch a dense search (meaning) and a sparse search (keywords, e.g. BM25), then merge with a **fusion** method: RRF (rank-based) or DBSF (score-normalised, since v1.11).
- **Sparse vectors** (since v1.7): stored in an exact inverted index, scored by dot product; an IDF modifier turns them into BM25-style scores.
- **Multivectors / late interaction:** a point holds many vectors (one per token, as in ColBERT). The score sums each query token’s best match (MaxSim). Typical use: fetch 100 candidates with a cheap dense vector, re-rank them with the multivector.
- **Formula rescoring** (since v1.14): blend the similarity score with payload values, e.g. boost recent or popular documents.
- **Recommendation and discovery:** search from positive and negative example points instead of a query vector.
- **Grouping:** return the best hits per group (e.g. one chunk per document).

pgvector covers only part of this: it has `sparsevec`, plus `halfvec` and `bit` types that can serve as manual quantization (since 0.7). Fusion, multivector re-ranking, recommendation and grouping must be written by hand in SQL, e.g. hybrid search as two queries fused in a CTE.

## 8. Distributed mode

Qdrant scales out by splitting a collection into **shards** spread over nodes and copying each shard to several **replicas**. Raft consensus keeps only the cluster *metadata* consistent; point writes go straight to the replicas, which keeps writes fast. Our benchmark runs a single node, so this section matters for the “full scale” argument rather than for our numbers.

**Main concepts:**

| Concept | Meaning | Default / rule |
| --- | --- | --- |
| Shard | Independent slice of a collection, with its own segments | `shard_number` = node count at creation; fixed afterwards (resharding only in Qdrant Cloud) |
| Replica | Copy of a shard on another node | `replication_factor` 1; use 2 or more to survive a node failure |
| Raft consensus | Agreement on topology and collection definitions | Over the peer-to-peer port 6335 |
| Custom sharding (v1.7) | Route points to shards by a `shard_key`, e.g. one key per tenant or region | `sharding_method: custom` |
| Shard transfer | Moving or re-creating a replica | `stream_records` (default), `snapshot`, `wal_delta` |

**How a query is served:** the receiving node fans the query out to one replica of every shard, each shard searches its segments, and the receiving node merges the partial top-k lists. Latency is set by the slowest shard.

**Consistency knobs:**

- **Writes:** `write_consistency_factor` sets how many replicas must confirm a write. The `ordering` parameter (`weak`, `medium`, `strong`) trades throughput for a guaranteed order of concurrent updates.
- **Reads:** the `consistency` parameter asks one replica, a majority, or all of them.

Qdrant recommends at least 2 shards per node, so shards can later be moved to new nodes without recreating the collection.

**Compared with pgvector:** PostgreSQL offers streaming replication for read scaling and failover, but no built-in sharding. Splitting a vector table across machines needs an extension such as Citus, or sharding in the application.

## 9. Where Qdrant performs well or badly

Qdrant should win clearly on filtered, multi-tenant, hybrid and larger-than-RAM workloads, and lose on anything relational. On plain top-k search over data that fits in RAM, both systems run the same HNSW algorithm, so expect a close race. These are predictions from the design; sections 11 and later benchmark results confirm or reject them.

| Workload | Qdrant verdict | Why |
| --- | --- | --- |
| Filtered search with selective filters | Strong | Filter checked inside the graph walk, extra links per payload value, planner switches to exact scoring when few points match; pgvector filters after the walk |
| Many tenants in one collection | Strong | `is_tenant` groups each tenant’s points and builds per-tenant links |
| Data larger than RAM | Strong | Quantized copy in RAM, originals on disk, rescoring of a few candidates; in pgvector a miss in the buffer pool means a random disk read |
| Hybrid dense + sparse, multivector re-ranking | Strong | Built into the Query API; in pgvector it is hand-written SQL |
| Scaling beyond one machine | Strong | Built-in sharding and replication; PostgreSQL needs Citus or app-level sharding |
| Plain top-k search, data fits in RAM | Mixed | Same HNSW in both; differences come from client protocol, per-segment merging and parallelism. Our 1K smoke test had pgvector ahead |
| Bulk load, then search | Mixed | Inserts are fast (append + WAL), but HNSW is built afterwards; search is slow until the optimizers finish |
| Continuous updates and deletes | Mixed | Copy-on-write and tombstones; vacuum and merge use CPU and can cause latency spikes (pgvector suffers too: HNSW deletes need `VACUUM`) |
| Very small collections (below about 1,700 vectors of 1536-d) | Mixed | Segment stays below `indexing_threshold`, so search is brute force; correct, but no index advantage |
| Filters combining several conditions or ranges | Mixed | Extra links cover single values; ACORN keeps recall but explores more nodes, so latency rises |
| Exact search (100% recall required) | Mixed | `exact: true` is a full scan, the same work as a sequential scan in pgvector |
| Filters on unindexed payload fields | Weak | Every candidate’s payload must be read; strict mode can forbid such queries |
| Joins, aggregates, reporting | Weak | No SQL; only count, scroll and group-by-field. Needs a second database |
| Transactions across several points or with business data | Weak | No multi-point ACID; keeping it in sync with an OLTP database is a dual-write problem |

The last three rows are pgvector’s strongest argument: vectors live next to the relational data, in the same transaction.

## 10. Tuning cheat sheet

Most Qdrant tuning is a trade between recall, latency, memory and build time; the table lists which knob moves which. Defaults are for v1.20.4.

| Knob | Where set | Default | Raise it to | Cost of raising it |
| --- | --- | --- | --- | --- |
| `m` | `hnsw_config` | 16 | Raise recall at a given `ef`; keep filtered graphs connected | More memory per point, slower build |
| `ef_construct` | `hnsw_config` | 100 | Build a better graph | Longer index build |
| `hnsw_ef` | Per query (`params`) | `ef_construct` | Raise recall | Higher latency, lower QPS |
| `payload_m` | `hnsw_config` | Same as `m` | Better filtered recall | More links, slower build |
| `full_scan_threshold` | `hnsw_config` | 10,000 KB | Use exact scoring for more filtered queries | Slower when many points match |
| `indexing_threshold` | `optimizers_config` | 10,000 KB | Delay HNSW build during bulk loads | Unindexed data is searched by brute force |
| `default_segment_number` | `optimizers_config` | From CPU count | More parallelism per query | More graphs to search and merge |
| `deleted_threshold` | `optimizers_config` | 0.2 in sample config | Vacuum less often | Tombstones slow search |
| Quantization type | `quantization_config` | None | Cut memory 4×–64×, speed up scoring | Lower accuracy before rescoring |
| `oversampling` | Per query (`quantization`) | — | Recover recall with quantization | More candidates rescored |
| `memory` (`cached` / `cold`) | Vectors, payload, HNSW | Vectors cached, payload cold | Fit data larger than RAM (cold) | Disk reads on every cold access |

**Bulk-load recipe:** set `indexing_threshold` to 0 (no indexing) while loading, then restore it so the graph is built once over the full data. Create payload indexes *before* loading, so the extra filter links are built.

## 11. Hypotheses for our benchmark

Each strong or weak case in section 9 becomes a hypothesis we can test on the DBpedia-OpenAI subsets (1K, 10K, 100K, 975K), with the same HNSW settings on both systems (`m=16`, `ef_construction=200`, `ef_search=128`) and 6 runs per case, the first discarded.

| # | Hypothesis | How we test it | Status |
| --- | --- | --- | --- |
| H1 | Query latency grows roughly logarithmically with size for both systems, while exact search grows linearly | Latency and QPS at 1K → 975K; our brute-force ground-truth timings as the linear baseline | Not tested |
| H2 | At 1K, Qdrant answers by brute force because the segment is below `indexing_threshold` | Check `indexed_vectors_count` via `GET /collections/{name}` after loading | Not tested |
| H3 | Qdrant inserts faster, but its total load time (insert + background indexing) is close to pgvector’s insert + `CREATE INDEX` | VectorDBBench `insert_duration` and `optimize_duration` per size | Not tested |
| H4 | Unfiltered search at equal recall is close; pgvector may lead at small sizes, Qdrant at 975K | QPS and p99 at recall@100 for each size, 1 to 20 concurrent clients | Not tested |
| H5 | With selective filters, Qdrant keeps recall and latency while pgvector loses one of them | VectorDBBench filter cases (int and label filters); our subsets have no payload yet | Not tested |
| H6 | When the vectors no longer fit in the memory limit, Qdrant with quantization degrades much less than pgvector | Rerun 975K with `DB_MEMORY=4g`; Qdrant with scalar or binary quantization | Not tested |
| H7 | Under continuous inserts, Qdrant’s search latency spikes during optimizer runs | VectorDBBench streaming case (search while inserting at a fixed rate) | Not tested |
| H8 | Binary quantization with 3× oversampling keeps recall ≥ 0.95 on 1536-d vectors at lower latency | Qdrant at 975K, quantization on vs off | Not tested |

**Open question for H5:** the Qdrant-packaged dataset has no payload. We can use VectorDBBench’s built-in filter cases (OpenAI 500K ships with filter labels), or rebuild our subsets from the Hugging Face copy, which carries each entity’s title and text.

## 12. Slide plan for the Qdrant part

The 45-minute talk has three parts of similar length, so part 2 is about 15 minutes for both tools: roughly 7–8 minutes and 8 slides for Qdrant, split between two presenters. Part 1 (vector databases in general) covers section 3 and the HNSW basics of section 4, so this part can start from what is specific to Qdrant.

| # | Slide | Presenter | Time | Source section |
| --- | --- | --- | --- | --- |
| 1 | Qdrant in one slide: dedicated vector DBMS, Rust, REST/gRPC; contrast with pgvector | A | 0:45 | 1 |
| 2 | Data model: collection, point, vectors, payload; how our DBpedia data maps onto it | A | 0:45 | 2 |
| 3 | Storage: segments, WAL, appendable vs sealed, optimizers (diagram) | A | 1:30 | 6 |
| 4 | HNSW per segment and the indexing threshold | A | 1:00 | 4 |
| 5 | Filtering inside the graph: percolation problem, extra links, query planner | B | 1:30 | 5 |
| 6 | Quantization and rescoring: 6 GB → 190 MB for our 975K vectors | B | 1:00 | 7.1 |
| 7 | Query API, hybrid search, distributed mode (one slide, brief) | B | 0:45 | 7.2, 8 |
| 8 | Expected strengths and weaknesses → bridge to part 3 (benchmark) | B | 0:45 | 9, 11 |

The benchmark numbers themselves belong to part 3, the common assessment; slide 8 only states what we expect to see.

## 13. Sources

Qdrant documentation, checked against v1.20.0 for this guide:

- [Indexing](https://qdrant.tech/documentation/concepts/indexing/): HNSW defaults, payload index types, tenant indexes, sparse index
- [Storage](https://qdrant.tech/documentation/concepts/storage/): segments, memory tiers, versioning and WAL
- [Optimizer](https://qdrant.tech/documentation/concepts/optimizer/): indexing, vacuum, merge and config-mismatch optimizers
- [Quantization](https://qdrant.tech/documentation/guides/quantization/): methods, compression ratios, oversampling and rescoring
- [Search](https://qdrant.tech/documentation/concepts/search/): search parameters, query planning, distance metrics
- [Hybrid queries](https://qdrant.tech/documentation/concepts/hybrid-queries/): prefetch, RRF and DBSF fusion, formula rescoring
- [Distributed deployment](https://qdrant.tech/documentation/guides/distributed_deployment/): shards, replication, Raft, custom sharding
- [Filtrable HNSW](https://qdrant.tech/articles/filtrable-hnsw/): the original filter-aware design and the percolation argument

pgvector, checked against 1.0.0:

- [pgvector changelog](https://github.com/pgvector/pgvector/blob/master/CHANGELOG.md): 1.0.0 (2026-12-08) enables iterative index scans by default and adds asynchronous I/O for indexes; defaults confirmed in our container (`hnsw.iterative_scan = strict_order`, `hnsw.max_scan_tuples = 20000`)

Background references, not re-checked for this guide:

- Malkov & Yashunin, [Efficient and robust approximate nearest neighbor search using HNSW graphs](https://arxiv.org/abs/1603.09320) (2016)
- [pgvector README](https://github.com/pgvector/pgvector): `halfvec`, `bit`, `sparsevec` types and iterative index scans
