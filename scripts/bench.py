"""Qdrant vs pgvector benchmark on the DBpedia-OpenAI subsets.

Follows VectorDBBench's performance-case flow (drop old -> load -> optimize ->
concurrent search -> serial search) and its client settings (insert batches of
100, Qdrant over REST with 4 insert threads, pgvector COPY BINARY on one
connection with STORAGE PLAIN and hnsw.iterative_scan = relaxed_order, recall
= hits / k). On top of VectorDBBench it measures:

- upload and index build separately (Qdrant indexing stays off during upload),
- payload (label) filters at 1/10/50/90% selectivity, with and without a
  payload index, and the payload index build time and size,
- avg/p50/p75/p95/p99 latency, every query set run --runs times (default 4, first dropped),
- quantization with oversampling + rescoring (Qdrant) / reranking (pgvector),
- DB container memory per phase (Docker API) and on-disk sizes.

Every case uses the same HNSW parameters (m, ef_construct, ef_search), the
same memory limit (DB_MEMORY, 4 GB) and the same storage model for vectors and
indexes: persisted on disk in a named Docker volume and held in RAM only as an
evictable cache. PostgreSQL does this for its heap and index files
(shared_buffers + OS page cache); in Qdrant this is the "cached" memory tier
(OS page cache), set explicitly on every component (original vectors, HNSW
graph, quantized vectors, payload index). Nothing is pinned in RAM.
(The "cold" tier reads through a slower path: 100K build 506 s vs 298 s and
6.5 -> 9.8 ms per query in our probe, so it is not the PostgreSQL equivalent.)

usage: python scripts/bench.py <qdrant|pgvector> <size: 1k|10k|100k|500k|1m|...>
           [--cases full,full_pidx,sq_pidx,bq_pidx] [--builds 1] [--runs 4]
           [--queries N] [--share-table]   (see --help)
"""
import argparse
import http.client
import json
import multiprocessing as mp
import os
import socket
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pyarrow.parquet as pq

from sizes import dataset_dir, parse

ROOT = Path(__file__).resolve().parent.parent
DIM = 1536
K = 100
M = int(os.environ.get("HNSW_M", 16))
EF_CONSTRUCTION = int(os.environ.get("HNSW_EF_CONSTRUCTION", 200))
EF_SEARCH = int(os.environ.get("HNSW_EF_SEARCH", 128))
OVERSAMPLING = float(os.environ.get("OVERSAMPLING", 3.0))  # Qdrant docs: 3x + rescoring as a starting point
BATCH = 100                 # VectorDBBench DEFAULT_INSERT_BATCH_SIZE
QDRANT_INSERT_THREADS = 4   # VectorDBBench: min(cpu_count, 4) for thread-safe clients
PERCENTS = (1, 10, 50, 90)
NAME = "bench"

# case -> (quantization, payload index)
CASES = {
    "full":      (None, False),
    "full_pidx": (None, True),
    "sq_pidx":   ("sq", True),   # Qdrant int8 scalar | pgvector halfvec index
    "bq_pidx":   ("bq", True),   # Qdrant binary      | pgvector bit index
}


# ---------------------------------------------------------------- progress

def log(msg):
    """Timestamped progress line (shows up live in the driver's console and log file)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def with_progress(batches, n, what):
    """Pass batches through, logging every 10% with elapsed time and a rough ETA
    (only from 10K vectors up; smaller uploads take a second)."""
    done, step, t0 = 0, (1 if n >= 10_000 else 11), time.perf_counter()
    for batch in batches:
        yield batch
        done += len(batch[0])
        if done * 10 >= step * n:
            el = time.perf_counter() - t0
            log(f"    {what}: {done * 100 // n:3d}%  ({done:,}/{n:,})  {el:6.0f}s elapsed, "
                f"~{el * (n - done) / done:.0f}s left")
            step = done * 10 // n + 1


# ---------------------------------------------------------------- data

def load_dataset(n, n_queries=None):
    """n_queries: use only the first N test queries (and their ground truth)."""
    d = ROOT / "datasets" / dataset_dir(n)
    test = pq.read_table(d / "test.parquet")
    queries = np.stack(test.column("emb").to_numpy(zero_copy_only=False)).astype(np.float32)[:n_queries]
    gt = {None: pq.read_table(d / "neighbors.parquet").column("neighbors_id").to_pylist()[:n_queries]}
    for p in PERCENTS:
        gt[p] = pq.read_table(d / f"neighbors_label_lt{p}.parquet").column("neighbors_id").to_pylist()[:n_queries]
    return d / "train.parquet", np.load(d / "labels.npy"), queries, gt


def iter_batches(train, labels):
    for b in pq.ParquetFile(train).iter_batches(batch_size=BATCH):
        ids = b.column("id").to_numpy()
        emb = b.column("emb").flatten().to_numpy().reshape(-1, DIM)
        yield ids, labels[ids], emb


# ---------------------------------------------------------------- docker: memory + restarts

class Docker:
    """Minimal Docker Engine API client over the mounted unix socket."""

    def __init__(self, project, service):
        flt = json.dumps({"label": [f"com.docker.compose.project={project}",
                                    f"com.docker.compose.service={service}"]})
        found = self.call("GET", f"/containers/json?filters={quote(flt)}")
        if not found:
            raise SystemExit(f"DB container {project}/{service} not running")
        self.cid = found[0]["Id"]

    @staticmethod
    def call(method, path):
        conn = http.client.HTTPConnection("docker")
        conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.sock.connect("/var/run/docker.sock")
        conn.request(method, path)
        body = conn.getresponse().read()
        return json.loads(body) if body else None

    def memory(self):
        s = self.call("GET", f"/containers/{self.cid}/stats?stream=false&one-shot=true")["memory_stats"]
        st = s.get("stats", {})
        inactive = st.get("inactive_file", st.get("total_inactive_file", 0))
        return {"used": s["usage"] - inactive,  # what `docker stats` shows
                "usage": s["usage"],              # incl. inactive page cache: pressure vs the limit
                "anon": st.get("anon", st.get("rss", 0)),
                "file": st.get("file", st.get("cache", 0)),
                "shmem": st.get("shmem", 0)}

    def restart(self, ready):
        self.call("POST", f"/containers/{self.cid}/restart?t=30")
        for _ in range(600):  # a large collection takes a while to load
            try:
                ready()
                return
            except Exception:
                time.sleep(1)
        raise SystemExit("DB did not come back after restart")


class MemorySampler(threading.Thread):
    def __init__(self, docker, interval=0.5):
        super().__init__(daemon=True)
        self.docker, self.interval = docker, interval
        self.phase, self.samples, self._done = "idle", {}, threading.Event()

    def run(self):
        while not self._done.is_set():
            self._sample()
            self._done.wait(self.interval)

    def set(self, phase):
        """Switch phase, sampling at the boundary so short phases are never empty."""
        self._sample()
        self.phase = phase
        self._sample()

    def _sample(self):
        try:
            self.samples.setdefault(self.phase, []).append(self.docker.memory())
        except Exception:
            pass

    def stop(self):
        self._done.set()
        self.join()
        self._sample()

    def summary(self):
        out = {}
        for phase, rows in self.samples.items():
            out[phase] = {f"{key}_{agg}_mb": round(f([r[key] for r in rows]) / 2**20, 1)
                          for key in ("used", "usage", "anon", "file", "shmem")
                          for agg, f in (("peak", max), ("last", lambda v: v[-1]))}
        return out


# ---------------------------------------------------------------- metrics

def recall(gt, got, k):
    gt = gt[:k]
    return len(set(gt) & set(got[:k])) / min(k, len(gt)) if gt else 1.0


def latency_stats(lat_s):
    lat = np.asarray(lat_s) * 1000
    return {"avg_ms": float(lat.mean()), "p50_ms": float(np.percentile(lat, 50)),
            "p75_ms": float(np.percentile(lat, 75)), "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99))}


def disk_usage(path):
    """Bytes actually allocated on disk (mmap files are often sparse)."""
    return sum(f.stat().st_blocks * 512 for f in Path(path).rglob("*") if f.is_file())


# ---------------------------------------------------------------- engines

class QdrantEngine:
    def __init__(self, quant):
        from qdrant_client import QdrantClient, models
        self.m, self.quant = models, quant
        self.url = os.environ["QDRANT_URL"]
        self.client = QdrantClient(url=self.url, timeout=600, check_compatibility=False)

    def connect(self):
        from qdrant_client import QdrantClient
        return QdrantClient(url=self.url, timeout=600, check_compatibility=False)

    def ready(self):
        self.client.get_collections()

    def create(self):
        m = self.m
        if self.client.collection_exists(NAME):
            self.client.delete_collection(NAME)
        quant = {
            None: None,
            "sq": m.ScalarQuantization(scalar=m.ScalarQuantizationConfig(
                type=m.ScalarType.INT8, quantile=0.99, memory=m.Memory.CACHED)),
            "bq": m.BinaryQuantization(binary=m.BinaryQuantizationConfig(memory=m.Memory.CACHED)),
        }[self.quant]
        self.client.create_collection(
            NAME,
            vectors_config=m.VectorParams(size=DIM, distance=m.Distance.COSINE, memory=m.Memory.CACHED),
            hnsw_config=m.HnswConfigDiff(m=M, ef_construct=EF_CONSTRUCTION, memory=m.Memory.CACHED),
            quantization_config=quant,
            # 0 = no indexing while uploading (VectorDBBench does the same).
            optimizers_config=m.OptimizersConfigDiff(indexing_threshold=0),
        )

    def upload(self, batches):
        def put(batch):
            ids, labels, emb = batch
            self.client.upsert(NAME, wait=True, points=self.m.Batch(
                ids=ids.tolist(), vectors=emb.tolist(), payloads=[{"label": int(x)} for x in labels]))
        # Bounded: Executor.map would read the whole dataset into memory up front
        # (6 GB at 1M); keep at most 2 batches per thread in flight instead.
        with ThreadPoolExecutor(QDRANT_INSERT_THREADS) as pool:
            pending = set()
            for batch in batches:
                if len(pending) >= 2 * QDRANT_INSERT_THREADS:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                pending.add(pool.submit(put, batch))
            for f in pending:
                f.result()

    def payload_index(self):
        m = self.m
        self.client.create_payload_index(NAME, "label", wait=True, field_schema=m.IntegerIndexParams(
            type=m.IntegerIndexType.INTEGER, lookup=True, range=True, memory=m.Memory.CACHED))

    def build_index(self, n):
        # Same threshold VectorDBBench sets after loading (KB per segment).
        self.client.update_collection(NAME, optimizers_config=self.m.OptimizersConfigDiff(indexing_threshold=100))
        # Wait until every point sits in an HNSW-indexed segment and the optimizers
        # are idle, confirmed on 3 consecutive polls. Searching earlier would hit
        # unindexed appendable segments (brute force) and look artificially slow.
        # The build time stops at the first poll of that streak (not after the confirmations).
        t0, deadline, ok, first = time.perf_counter(), time.time() + 12 * 3600, 0, None
        next_log = t0 + 30
        while time.time() < deadline:
            if time.perf_counter() >= next_log:  # progress every 30 s
                info = self.client.get_collection(NAME)
                log(f"    index build: {info.indexed_vectors_count or 0:,}/{n:,} vectors indexed, "
                    f"{info.segments_count} segments, status {info.status}, {time.perf_counter() - t0:.0f}s")
                next_log += 30
            if self._indexed(n):
                ok, first = ok + 1, first or time.perf_counter()
            else:
                ok, first = 0, None
            if ok == 3:
                return self.ready_state(n) | {"elapsed_s": first - t0}
            time.sleep(0.5)
        raise RuntimeError(f"index not complete after 12 h: {self.ready_state(n)}")

    def _indexed(self, n):
        info = self.client.get_collection(NAME)
        return (info.status == self.m.CollectionStatus.GREEN and info.optimizer_status == "ok"
                and info.points_count == n and (info.indexed_vectors_count or 0) >= n)

    def ready_state(self, n):
        info = self.client.get_collection(NAME)
        return {"points": info.points_count, "indexed_vectors": info.indexed_vectors_count,
                "segments": info.segments_count, "status": str(info.status), "fully_indexed": self._indexed(n)}

    def settle(self):
        """After the optimizer reports done, Qdrant still deletes the replaced segments in
        the background. Wait until the collection's files stop changing (5 s), so the
        cleanup cannot overlap the searches or the disk-size measurement."""
        base, last, same = Path("/qdrant_storage/collections") / NAME, None, 0
        deadline = time.time() + 3600
        while same < 5 and time.time() < deadline:
            cur = (disk_usage(base), self.client.get_collection(NAME).segments_count)
            same = same + 1 if cur == last else 0
            last = cur
            time.sleep(1)

    def drop(self):
        self.client.delete_collection(NAME)

    def sizes(self):
        base = Path("/qdrant_storage/collections") / NAME
        parts = {"vector_index": 0, "payload_index": 0, "quantized": 0, "vectors": 0,
                 "payload": 0, "wal": 0, "other": 0}
        for f in base.rglob("*"):
            if not f.is_file():
                continue
            b, s = f.stat().st_blocks * 512, str(f.relative_to(base))
            key = ("payload_index" if "payload_index" in s else "quantized" if "quantized" in s
                   else "vector_index" if "vector_index" in s else "vectors" if "vector_storage" in s
                   else "payload" if "payload_storage" in s else "wal" if s.startswith("0/wal") else "other")
            parts[key] += b
        total = disk_usage(base)
        # total_mb excludes the WAL, as pg_total_relation_size does for PostgreSQL.
        return {f"{k}_mb": round(v / 2**20, 2) for k, v in parts.items()} | \
               {"total_mb": round((total - parts["wal"]) / 2**20, 2), "total_with_wal_mb": round(total / 2**20, 2)}

    def searcher(self):
        """Returns search(query, percent|None) -> ids, using its own client (safe per process)."""
        m, client = self.m, self.connect()
        params = m.SearchParams(hnsw_ef=EF_SEARCH, exact=False, quantization=(
            m.QuantizationSearchParams(rescore=True, oversampling=OVERSAMPLING) if self.quant else None))
        filters = {None: None} | {p: m.Filter(must=[m.FieldCondition(key="label", range=m.Range(lt=p))])
                                  for p in PERCENTS}

        def search(q, p):
            res = client.query_points(NAME, query=q.tolist(), limit=K, search_params=params,
                                      query_filter=filters[p], with_payload=False, with_vectors=False)
            return [pt.id for pt in res.points]
        return search

    def plan(self, q, p):
        return None


class PgvectorEngine:
    # (index expression + opclass, ORDER BY expression)
    QUANT = {
        None: ("embedding vector_cosine_ops", "embedding <=> %(q)s"),
        "sq": (f"(embedding::halfvec({DIM})) halfvec_cosine_ops",
               f"embedding::halfvec({DIM}) <=> %(q)s::halfvec({DIM})"),
        "bq": (f"(binary_quantize(embedding)::bit({DIM})) bit_hamming_ops",
               f"binary_quantize(embedding)::bit({DIM}) <~> binary_quantize(%(q)s)::bit({DIM})"),
    }

    def __init__(self, quant):
        self.quant = quant
        self.dsn = (f"host={os.environ['PG_HOST']} user={os.environ['PG_USER']} "
                    f"password={os.environ['PG_PASSWORD']} dbname={os.environ['PG_DB']}")
        self.conn = None

    def connect(self):
        import psycopg
        from pgvector.psycopg import register_vector
        conn = psycopg.connect(self.dsn, autocommit=True)
        register_vector(conn)
        conn.execute(f"SET hnsw.ef_search = {EF_SEARCH}")
        conn.execute("SET hnsw.iterative_scan = relaxed_order")  # VectorDBBench default
        return conn

    def ready(self):
        self.conn = self.connect()

    def create(self):
        c = self.conn
        c.execute("DROP TABLE IF EXISTS items")
        c.execute(f"CREATE TABLE items (id bigint, label int, embedding vector({DIM}))")
        # Keep vectors inline in the heap instead of TOAST (as VectorDBBench does).
        c.execute("ALTER TABLE items ALTER COLUMN embedding SET STORAGE PLAIN")
        c.execute("CHECKPOINT")

    def upload(self, batches):
        c = self.conn
        for ids, labels, emb in batches:
            with c.transaction(), c.cursor() as cur, \
                    cur.copy("COPY items (id, label, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["int8", "int4", "vector"])
                for row in zip(ids.tolist(), labels.tolist(), emb):
                    copy.write_row(row)

    def payload_index(self):
        self.conn.execute("CREATE INDEX items_label_idx ON items (label)")

    def build_index(self, n):
        expr, _ = self.QUANT[self.quant]
        done = threading.Event()

        def progress():  # long builds (1M) print a line per minute
            conn = self.connect()
            while not done.wait(60):
                row = conn.execute("SELECT phase, tuples_done, tuples_total, blocks_done, blocks_total "
                                   "FROM pg_stat_progress_create_index").fetchone()
                if row:
                    log(f"    build progress: {row[0]} tuples {row[1]}/{row[2]} blocks {row[3]}/{row[4]}")
            conn.close()

        threading.Thread(target=progress, daemon=True).start()
        try:
            self.conn.execute(f"CREATE INDEX items_hnsw_idx ON items USING hnsw ({expr}) "
                              f"WITH (m = {M}, ef_construction = {EF_CONSTRUCTION})")
        finally:
            done.set()
        return {}

    def settle(self):
        """Finish the post-load housekeeping before searching: vacuum (visibility map,
        hint bits), fresh planner statistics and a checkpoint, then keep autovacuum
        off this table so it cannot start in the middle of the query runs."""
        self.conn.execute("VACUUM (ANALYZE) items")
        self.conn.execute("CHECKPOINT")
        self.conn.execute("ALTER TABLE items SET (autovacuum_enabled = false)")

    def drop(self):
        self.conn.execute("DROP TABLE IF EXISTS items")

    # --reuse (pgvector only): the upload is identical in every case and a pgvector
    # HNSW index does not depend on the btree, so cases can share one loaded table.
    def table_rows(self):
        if not self.conn.execute("SELECT to_regclass('items')").fetchone()[0]:
            return 0
        return self.conn.execute("SELECT count(*) FROM items").fetchone()[0]

    def hnsw_matches(self):
        """True if items_hnsw_idx exists, is valid and indexes this case's expression."""
        row = self.conn.execute(
            "SELECT pg_get_indexdef(i.indexrelid), i.indisvalid FROM pg_index i "
            "WHERE i.indexrelid = to_regclass('items_hnsw_idx')").fetchone()
        if not row or not row[1]:
            return False
        kind = "binary_quantize" if self.quant == "bq" else "halfvec" if self.quant == "sq" else "vector_cosine_ops"
        return kind in row[0] and (self.quant is not None or "halfvec" not in row[0])

    def drop_indexes(self, hnsw, btree):
        if hnsw:
            self.conn.execute("DROP INDEX IF EXISTS items_hnsw_idx")
        if btree:
            self.conn.execute("DROP INDEX IF EXISTS items_label_idx")

    def ready_state(self, n):
        rows, valid = self.conn.execute(
            "SELECT (SELECT count(*) FROM items), "
            "(SELECT indisvalid AND indisready FROM pg_index WHERE indexrelid = 'items_hnsw_idx'::regclass)"
        ).fetchone()
        busy = self.conn.execute("SELECT count(*) FROM pg_stat_activity "
                                 "WHERE backend_type = 'autovacuum worker' AND query LIKE '%items%'").fetchone()[0]
        return {"points": rows, "index_valid": valid, "autovacuum_workers": busy,
                "fully_indexed": rows == n and valid and busy == 0}

    def sizes(self):
        q = """SELECT pg_relation_size('items'), pg_total_relation_size('items'),
                      pg_relation_size('items_hnsw_idx'),
                      COALESCE(pg_relation_size(to_regclass('items_label_idx')), 0)"""
        heap, total, hnsw, label = self.conn.execute(q).fetchone()
        mb = lambda b: round(b / 2**20, 2)
        return {"vectors_mb": mb(heap), "vector_index_mb": mb(hnsw),
                "payload_index_mb": mb(label), "total_mb": mb(total)}

    def _sql(self, p, explain=False):
        _, order = self.QUANT[self.quant]
        where = "" if p is None else f"WHERE label < {p}"
        if self.quant is None:
            sql = f"SELECT id FROM items {where} ORDER BY {order} LIMIT {K}"
        else:  # oversample on the quantized index, rerank with full-precision cosine
            fetch = int(K * OVERSAMPLING)
            sql = (f"SELECT id FROM (SELECT id, embedding <=> %(q)s AS d FROM items {where} "
                   f"ORDER BY {order} LIMIT {fetch}) i ORDER BY i.d LIMIT {K}")
        return ("EXPLAIN " if explain else "") + sql

    def searcher(self):
        conn = self.connect()
        sqls = {p: self._sql(p) for p in (None, *PERCENTS)}

        def search(q, p):
            return [r[0] for r in conn.execute(sqls[p], {"q": q}, prepare=True, binary=True).fetchall()]
        return search

    def plan(self, q, p):
        conn = self.connect()
        lines = [r[0] for r in conn.execute(self._sql(p, explain=True), {"q": q}).fetchall()]
        conn.close()
        text = "\n".join(lines)
        # The planner may skip the HNSW index (exact Seq Scan + Sort) on small tables.
        access = [name for name, hit in (("hnsw", "items_hnsw_idx" in text),
                                         ("btree", "items_label_idx" in text),
                                         ("seqscan", "Seq Scan" in text)) if hit]
        return {"access": "+".join(access), "plan": lines}


ENGINES = {"qdrant": QdrantEngine, "pgvector": PgvectorEngine}


# ---------------------------------------------------------------- search stages

def _conc_worker(engine_name, quant, queries, duration, barrier, out):
    search = ENGINES[engine_name](quant).searcher()
    rng = np.random.default_rng(os.getpid())
    idx, count, lat = int(rng.integers(len(queries))), 0, []
    barrier.wait()
    start = time.perf_counter()
    while time.perf_counter() < start + duration:
        s = time.perf_counter()
        search(queries[idx], None)
        lat.append(time.perf_counter() - s)
        count += 1
        idx = (idx + 1) % len(queries)
    out.put((count, time.perf_counter() - start, lat))
    out.close()
    out.join_thread()
    os._exit(0)  # skip cleanup of connections inherited from the parent via fork


def concurrent_search(engine_name, quant, queries, levels, duration):
    """VectorDBBench concurrent stage: N processes loop over the queries for `duration` s."""
    ctx = mp.get_context("fork")
    results = []
    for n in levels:
        barrier, out = ctx.Barrier(n), ctx.Queue()
        procs = [ctx.Process(target=_conc_worker, args=(engine_name, quant, queries, duration, barrier, out))
                 for _ in range(n)]
        for p in procs:
            p.start()
        got = [out.get() for _ in procs]
        for p in procs:
            p.join()
        lat = [x for _, _, l in got for x in l]
        qps = sum(c for c, _, _ in got) / max(d for _, d, _ in got)
        results.append({"concurrency": n, "qps": qps} | latency_stats(lat))
        log(f"    conc {n:>3} clients: {qps:9.1f} qps  avg {results[-1]['avg_ms']:.2f}  p99 {results[-1]['p99_ms']:.2f} ms")
    return results


def serial_search(search, queries, gt, p, runs, key=""):
    """Every query once per run, one client; run 0 is the warm-up and dropped later."""
    out = []
    for i in range(runs):
        lat, r10, r100 = [], [], []
        t0 = time.perf_counter()
        for q, g in zip(queries, gt):
            s = time.perf_counter()
            got = search(q, p)
            lat.append(time.perf_counter() - s)
            r10.append(recall(g, got, 10))
            r100.append(recall(g, got, K))
        out.append({"qps": len(queries) / (time.perf_counter() - t0),
                    "recall_at_10": float(np.mean(r10)), "recall_at_100": float(np.mean(r100))}
                   | latency_stats(lat))
        r = out[-1]
        log(f"    {key:>12} run {i + 1}/{runs}{' (warm-up, dropped)' if i == 0 else ''}: "
            f"recall@100 {r['recall_at_100']:.4f}  avg {r['avg_ms']:.2f}  p95 {r['p95_ms']:.2f}  "
            f"p99 {r['p99_ms']:.2f} ms  {r['qps']:.0f} qps")
    return out


# ---------------------------------------------------------------- driver

def run_build(engine_name, size, case, build, runs, levels, duration, data, docker, reuse=None):
    quant, pidx = CASES[case]
    train, labels, queries, gt = data
    size, n = parse(size)
    eng = ENGINES[engine_name](quant)

    # Fresh DB process per build: empty caches, comparable memory numbers.
    log("  restarting the database (empty caches)")
    docker.restart(eng.ready)
    sampler = MemorySampler(docker)
    sampler.start()
    res = {"engine": engine_name, "size": size, "n": n, "case": case, "build": build,
           "quantization": quant, "payload_index": pidx,
           "params": {"m": M, "ef_construct": EF_CONSTRUCTION, "ef_search": EF_SEARCH, "k": K,
                      "oversampling": OVERSAMPLING if quant else None, "insert_batch": BATCH,
                      "storage": "on disk, cached in RAM by the OS page cache (Qdrant memory=cached on all components)"},
           "queries": len(queries), "runs": runs}
    # reuse = {"upload_s", "index_build_s"} of the build that loaded the table; {} = keep the
    # table after this build so later cases can reuse it (pgvector --share-table).
    reused = bool(reuse) and eng.table_rows() == n
    try:
        if reused:
            # Same table as the reference build; its upload (and, if the HNSW index is
            # kept, its build) time comes from that build's log line.
            res["reused"] = reuse
            res["upload_s"] = reuse["upload_s"]
            log(f"  reusing the loaded table ({n:,} rows); upload time taken from that build")
            eng.drop_indexes(hnsw=not eng.hnsw_matches(), btree=True)
        else:
            eng.create()

            log(f"  upload: {n:,} vectors in batches of {BATCH}")
            sampler.set("upload")
            t = time.perf_counter()
            eng.upload(with_progress(iter_batches(train, labels), n, "upload"))
            res["upload_s"] = time.perf_counter() - t
            log(f"  upload done in {res['upload_s']:.1f}s")

        if pidx:
            log("  payload index on `label`")
            sampler.set("payload_index")
            t = time.perf_counter()
            eng.payload_index()
            res["payload_index_s"] = time.perf_counter() - t
            log(f"  payload index done in {res['payload_index_s']:.2f}s")

        if reused and eng.hnsw_matches():
            res["index_info"], res["index_build_s"] = {"reused": True}, reuse["index_build_s"]
            log("  HNSW index reused from the build that loaded the table")
        else:
            log(f"  HNSW build (m={M}, ef_construct={EF_CONSTRUCTION}"
                f"{', quantization ' + quant if quant else ''})")
            sampler.set("index_build")
            t = time.perf_counter()
            res["index_info"] = eng.build_index(n)
            res["index_build_s"] = res["index_info"].pop("elapsed_s", time.perf_counter() - t)
            log(f"  HNSW build done in {res['index_build_s']:.1f}s")

        log("  settle + readiness check")
        sampler.set("settle")
        t = time.perf_counter()
        eng.settle()
        res["settle_s"] = time.perf_counter() - t
        res["ready"] = eng.ready_state(n)
        if not res["ready"]["fully_indexed"]:
            raise RuntimeError(f"not fully indexed before search: {res['ready']}")
        res["load_s"] = res["upload_s"] + res.get("payload_index_s", 0) + res["index_build_s"]
        res["disk"] = eng.sizes()
        print(f"  [{case} b{build}] upload {res['upload_s']:.1f}s  pidx {res.get('payload_index_s', 0):.2f}s  "
              f"index {res['index_build_s']:.1f}s  disk {res['disk']}", flush=True)

        log(f"  concurrent search: {levels} clients x {duration}s, unfiltered")
        sampler.set("query_concurrent")
        res["concurrent"] = concurrent_search(engine_name, quant, queries, levels, duration)

        search = eng.searcher()
        res["ready_after_concurrent"] = eng.ready_state(n)
        res["serial"], res["plans"] = {}, {}
        log(f"  serial search: {len(queries)} queries x {runs} runs per query set")
        for p in (None, *PERCENTS):
            key = "unfiltered" if p is None else f"label_lt{p}"
            sampler.set(f"query_{key}")
            res["serial"][key] = serial_search(search, queries, gt[p], p, runs, key)
            res["plans"][key] = eng.plan(queries[0], p)
            last = res["serial"][key][-1]
            print(f"    {key:>12}: recall@100 {last['recall_at_100']:.4f}  avg {last['avg_ms']:.2f}  "
                  f"p99 {last['p99_ms']:.2f} ms", flush=True)
        res["disk_final"] = eng.sizes()  # cross-check: must equal res["disk"]
    finally:
        sampler.stop()
        res["memory"] = sampler.summary()
        try:  # leave nothing behind for the next restart to reload (reuse/share-table keeps the table)
            if reuse is None:
                eng.drop()
        except Exception as e:
            print(f"  cleanup failed: {e}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=ENGINES)
    ap.add_argument("size", help="e.g. 1k, 10k, 100k, 500k, 1m (1m = all 975K vectors)")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--builds", type=int, default=1)
    ap.add_argument("--first-build", type=int, default=0)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--concurrency", default=os.environ.get("NUM_CONCURRENCY", "1,5,10,20"))
    ap.add_argument("--conc-duration", type=int, default=30)  # VectorDBBench CONCURRENCY_DURATION
    ap.add_argument("--queries", type=int, default=None, help="use only the first N test queries")
    ap.add_argument("--reuse", nargs=2, type=float, metavar=("UPLOAD_S", "INDEX_BUILD_S"),
                    help="pgvector: reuse an already loaded table; times of the build that loaded it")
    ap.add_argument("--share-table", action="store_true",
                    help="pgvector: load the table once in the first case and reuse it for the others "
                         "(valid because a pgvector HNSW index does not depend on the btree)")
    a = ap.parse_args()
    try:
        size, n = parse(a.size)
    except ValueError as e:
        ap.error(str(e))
    reuse = {"upload_s": a.reuse[0], "index_build_s": a.reuse[1]} if a.reuse else None
    if (reuse or a.share_table) and a.engine != "pgvector":
        ap.error("--reuse/--share-table are only valid for pgvector (Qdrant's HNSW depends on the case)")

    log(f"loading dataset {dataset_dir(n)} ({n:,} vectors)")
    data = load_dataset(n, a.queries)
    docker = Docker(os.environ["DB_COMPOSE_PROJECT"], os.environ["DB_SERVICE"])
    levels = [int(x) for x in a.concurrency.split(",") if x]
    out_dir = ROOT / "results" / "bench" / a.engine / size
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = a.cases.split(",")
    for ci, case in enumerate(cases, 1):
        for b in range(a.first_build, a.first_build + a.builds):
            out = out_dir / f"{case}_b{b}.json"
            if out.exists():  # resume an interrupted run
                log(f"{a.engine} {size} {case} build {b}: already done, skipping")
                continue
            case_reuse = reuse
            if a.share_table and not reuse:
                ref = out_dir / f"{cases[0]}_b{b}.json"
                case_reuse = ({k: json.loads(ref.read_text())[k] for k in ("upload_s", "index_build_s")}
                              if case != cases[0] and ref.exists() else {})
            log(f"===== {a.engine} {size} case {ci}/{len(cases)}: {case} (build {b}) =====")
            t = time.perf_counter()
            res = run_build(a.engine, size, case, b, a.runs, levels, a.conc_duration, data, docker, case_reuse)
            out.write_text(json.dumps(res, indent=1))
            log(f"===== {a.engine} {size} {case} done in {(time.perf_counter() - t) / 60:.1f} min -> "
                f"{out.relative_to(ROOT)} =====")


if __name__ == "__main__":
    main()
